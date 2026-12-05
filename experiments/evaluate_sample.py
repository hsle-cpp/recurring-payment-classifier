"""Evaluate the independent 21-row sample at merchant level."""

import csv
import json
from pathlib import Path

from recurring.analyze import analyze, key

ROOT = Path(__file__).resolve().parents[1]
sample = ROOT / "prototype/sample_statement.csv"
labels_path = ROOT / "prototype/sample_labels.csv"
with labels_path.open(newline="", encoding="utf-8-sig") as source:
    labels = {
        key(row["merchant"]): row["recurring"] == "1" for row in csv.DictReader(source)
    }
predicted = {item["merchant"] for item in analyze(sample)["recurring_payments"]}
tp = sum(merchant in predicted and actual for merchant, actual in labels.items())
fp = sum(merchant in predicted and not actual for merchant, actual in labels.items())
fn = sum(merchant not in predicted and actual for merchant, actual in labels.items())
tn = sum(
    merchant not in predicted and not actual for merchant, actual in labels.items()
)
print(
    json.dumps(
        {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "predicted": sorted(predicted),
        },
        indent=2,
    )
)
