"""Consolidate the experiment-card spreadsheet and the dvc-pulled reports
(dashboard/data/<slug>/...) into one dashboard/data/experiments.json the
dashboard's index.html reads at runtime."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DATA = ROOT / "dashboard" / "data"
XLSX = ROOT / "derma_mnist_experiments_dvc_tracking.xlsx"

# Number (from the "Exp" sheet) -> slug used under dashboard/data/<slug>
NUMBER_TO_SLUG = {
    0: "baseline",
    2: "cnn_da_ce",
    3: "resnet18_da_ce",
    4: "resnet18_da_focal",
    5: "resnet50_da_focal",
    6: "resnet18_wrs_ce",
    7: "baseline_c",
    8: "resnet18_wrs_ce_c",
    9: "resnet18_da_focal_c",
    10: "convnext_tiny_ft",
}

SPLITS = ("train", "val", "test")

PLOT_KINDS = [
    ("loss", "Loss curve", False),
    ("accuracy", "Accuracy curve", False),
    ("f1", "F1 curve", False),
    ("grad_cam_correct", "Grad-CAM, correct predictions", False),
    ("grad_cam_incorrect", "Grad-CAM, incorrect predictions", False),
]
PER_SPLIT_PLOT_KINDS = [
    ("confusion_matrix_{split}", "Confusion matrix"),
    ("confusion_matrix_pred_norm_{split}", "Confusion matrix (row-normalized)"),
    ("roc_curve_{split}", "ROC curve"),
    ("precision_recall_{split}", "Precision-recall curve"),
    ("typical_errors_{split}", "Typical errors"),
]
BENCHMARK_PLOT_KINDS = [
    ("benchmark_typical_errors_{split}", "Benchmark typical errors (flip test)")
]


def load_cards() -> list[dict]:
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb["Exp"]
    rows = list(ws.iter_rows(min_row=1, values_only=True))
    header = [h for h in rows[0] if h is not None]
    cards = []
    for row in rows[1:]:
        if row[0] is None:
            continue
        rec = dict(zip(header, row[: len(header)]))
        number = int(rec["Number"])
        if number not in NUMBER_TO_SLUG:
            continue
        rec["slug"] = NUMBER_TO_SLUG[number]
        rec["Number"] = number
        cards.append(rec)
    cards.sort(key=lambda r: r["Number"])
    return cards


def load_metrics(slug: str) -> dict:
    folder = DASHBOARD_DATA / slug
    metrics: dict[str, dict] = {}
    for split in SPLITS:
        eval_path = folder / f"evaluation_{split}.json"
        per_class_path = folder / f"per_class_metrics_{split}.json"
        split_metrics: dict = {}
        if eval_path.is_file():
            split_metrics["summary"] = json.loads(eval_path.read_text())
        if per_class_path.is_file():
            split_metrics["per_class"] = json.loads(per_class_path.read_text())
        if split_metrics:
            metrics[split] = split_metrics
    return metrics


def load_benchmark(slug: str) -> dict | None:
    path = DASHBOARD_DATA / slug / "benchmark" / "flips_report.json"
    if path.is_file():
        return json.loads(path.read_text())
    return None


def collect_plots(slug: str) -> list[dict]:
    folder = DASHBOARD_DATA / slug / "plots"
    plots = []
    for name, label, _ in PLOT_KINDS:
        p = folder / f"{name}.png"
        if p.is_file():
            plots.append({"key": name, "label": label, "path": f"data/{slug}/plots/{name}.png"})
    for template, label in PER_SPLIT_PLOT_KINDS:
        for split in SPLITS:
            name = template.format(split=split)
            p = folder / f"{name}.png"
            if p.is_file():
                plots.append(
                    {
                        "key": name,
                        "label": f"{label} ({split})",
                        "path": f"data/{slug}/plots/{name}.png",
                    }
                )
    for template, label in BENCHMARK_PLOT_KINDS:
        for split in ("train", "test"):
            name = template.format(split=split)
            p = folder / f"{name}.png"
            if p.is_file():
                plots.append(
                    {
                        "key": name,
                        "label": f"{label} ({split})",
                        "path": f"data/{slug}/plots/{name}.png",
                    }
                )
    return plots


def main() -> None:
    cards = load_cards()
    experiments = []
    for card in cards:
        slug = card["slug"]
        experiments.append(
            {
                "number": card["Number"],
                "slug": slug,
                "stage": card.get("Stage"),
                "branch": card.get("Branch"),
                "commit": card.get("Commit"),
                "name": card.get("Name") or card.get("Model"),
                "model": card.get("Model"),
                "loss": card.get("Loss"),
                "dataset": card.get("Dataset"),
                "tuning_metric": card.get("Tuning Metric"),
                "objective": card.get("Objective"),
                "research_hypothesis": card.get("Research Hypotesis"),
                "hypothesis": card.get("Hypotesis"),
                "card_accuracy": card.get("Accuracy"),
                "card_balanced_accuracy": card.get("Balanced Accuracy"),
                "status": card.get("Status"),
                "notes": card.get("Notes"),
                "wandb_links": [
                    link for link in (card.get("w&b link"), card.get("w&b link2")) if link
                ],
                "wandb_runs": [
                    run for run in (card.get("w&b run"), card.get("w&b run2")) if run
                ],
                "metrics": load_metrics(slug),
                "benchmark": load_benchmark(slug),
                "plots": collect_plots(slug),
            }
        )

    metric_keys: list[str] = []
    seen = set()
    for exp in experiments:
        summary = exp["metrics"].get("test", {}).get("summary", {})
        for k in summary:
            if k not in seen:
                seen.add(k)
                metric_keys.append(k)

    out = {"experiments": experiments, "metric_keys": metric_keys}
    out_path = DASHBOARD_DATA / "experiments.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {out_path} with {len(experiments)} experiments")


if __name__ == "__main__":
    main()
