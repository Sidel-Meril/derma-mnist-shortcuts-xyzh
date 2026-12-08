"""Pull DVC-tracked reports for every branch listed in the experiment-card
spreadsheet (tested hypotheses only) into dashboard/data/<slug>/.

Equivalent to checking out each branch and running ``make dvc-pull``, but
done with ``dvc get --rev`` so the current working tree and branch are left
untouched.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DATA = ROOT / "dashboard" / "data"

# slug -> branch holding the dvc.lock for that experiment
BRANCHES = {
    "baseline": "chore/repro-baseline-most-frequent",
    "cnn_da_ce": "chore/repro-cnn-da-ce-loss-128",
    "resnet18_da_ce": "chore/repro-resnet-18-da-ce-loss-128",
    "resnet18_da_focal": "chore/repro-resnet-18-da-focal-loss-128",
    "resnet50_da_focal": "chore/repro-resnet-50-da-focal-loss-128",
    "resnet18_wrs_ce": "chore/repro-resnet-18-wrs-ce-loss-128",
    "baseline_c": "chore/repro-baseline-most-frequent-c",
    "resnet18_wrs_ce_c": "chore/repro-resnet-18-wrs-ce-loss-128-c",
    "resnet18_da_focal_c": "chore/repro-resnet-18-da-focal-loss-128-c",
    "convnext_tiny_ft": "origin/chore/convnext-tiny-wrs-ce-loss-128-c",
}


def main() -> None:
    DASHBOARD_DATA.mkdir(parents=True, exist_ok=True)
    for slug, branch in BRANCHES.items():
        out = DASHBOARD_DATA / slug
        if out.exists():
            print(f"skip {slug}: already pulled from {branch}")
            continue
        print(f"pulling {slug} <- {branch}")
        subprocess.run(
            [
                "uv",
                "run",
                "--env-file",
                ".env",
                "dvc",
                "get",
                ".",
                "reports",
                "--rev",
                branch,
                "-o",
                str(out),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    sys.exit(main())
