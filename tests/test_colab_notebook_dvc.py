"""The Colab DVC notebook generator writes the files `dvc repro` needs."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_GENERATED = ("data/", "models/", "reports/")
_ORCHESTRATION = (
    "dvc.yaml",
    "dvc.lock",
    "pyproject.toml",
    "uv.lock",
    ".dvc/config",
    ".dvc/.gitignore",
    ".dvcignore",
)
_SECRETS = (
    "DERMA_MODEL",
    "DERMA_REV",
    "DERMA_CACHE",
    "DERMA_REPO",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "WANDB_API_KEY",
)


def _script():
    return runpy.run_path(str(ROOT / "scripts" / "generate_colab_notebook_dvc.py"))


def _source_deps() -> set[str]:
    document = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    found: set[str] = set()
    for stage in document["stages"].values():
        for dep in stage.get("deps") or []:
            posix = Path(dep).as_posix()
            if posix.startswith(_GENERATED):
                continue
            path = ROOT / posix
            if path.is_dir():
                for child in path.rglob("*"):
                    if not child.is_file():
                        continue
                    if "__pycache__" in child.parts or child.suffix == ".pyc":
                        continue
                    found.add(child.relative_to(ROOT).as_posix())
                continue
            found.add(posix)
    return found


def _cell_source(cell: dict) -> str:
    source = cell["source"]
    if isinstance(source, list):
        return "".join(source)
    return str(source)


_FREEZE = """\
attrs==26.1.0
matplotlib==3.10.0
numpy==2.4.6
opencv-python==5.1.0.95
pandas==2.2.3
plotly==5.24.1
pyarrow==23.0.1
python-dotenv==1.2.4
PyYAML==6.0.3
scikit-learn==1.6.1
torch @ https://download.pytorch.org/whl/cpu/torch-2.14.1%2Bcpu.whl
torchvision @ https://download.pytorch.org/whl/cpu/torchvision-0.29.1%2Bcpu.whl
wandb==0.28.1
"""


def test_notebook_writes_pipeline_files_and_repros(tmp_path: Path) -> None:
    out = tmp_path / "colab_notebook_dvc.ipynb"
    _script()["run"](out, ROOT, _FREEZE)
    notebook = json.loads(out.read_text(encoding="utf-8"))
    code = [_cell_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    targets: dict[str, str] = {}
    for source in code:
        if not source.startswith("%%writefile "):
            continue
        header, _, body = source.partition("\n")
        targets[header.removeprefix("%%writefile ").strip()] = body

    assert _source_deps() <= set(targets)
    for rel in _ORCHESTRATION:
        assert rel in targets
        on_disk = (ROOT / rel).read_bytes().decode("utf-8")
        on_disk = on_disk.replace("\r\n", "\n").replace("\r", "\n")
        assert targets[rel] == on_disk
    assert "src/derma_mnist/__init__.py" in targets
    assert all(not rel.startswith(_GENERATED) for rel in targets)
    assert ".env" not in targets

    secrets = next(source for source in code if "userdata" in source)
    for name in _SECRETS:
        assert name in secrets
    assert "os.environ[name] = text" in secrets

    install = next(source for source in code if "pip" in source and "packages" in source)
    assert '[sys.executable, "-m", "pip", "install", "-q", *packages]' in install
    for pin in (
        "dvc[s3]==3.67.1",
        "grad-cam==1.5.7",
        "optuna==5.1.0",
        "pandera==0.36.0",
        "plotly==7.1.0",
        "tensordict==0.15.6",
        "wandb==0.31.2",
    ):
        assert pin in install
    native = ("numpy", "torch", "matplotlib", "pandas", "opencv-python", "attrs")
    for name in native:
        assert name not in install
    assert "uv" not in install

    assert "uv run python" in code[-1]
    assert code[-1].rstrip().endswith(
        "!python -m dvc repro --force\n!python -m derma_mnist.tracking"
    )
    assert "PYTHONPATH" in code[-1]
    assert not code[-1].startswith("%%writefile ")
