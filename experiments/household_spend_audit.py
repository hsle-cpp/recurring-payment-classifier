"""Audit the frozen analyzer on ReethuVennam household-spend-intelligence data."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from experiments.calibration_metrics import candidate_calibration
from recurring.analyze import analyze
from recurring.features import key

SOURCE_COMMIT = "5d479d334edfa341c4825574ddff535ece610c7c"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def audit(dataset):
    source = dataset / "data/transaction.csv"
    rows = read(source)
    labels = {
        row["transaction_id"]: row
        for row in read(dataset / "ground_truth/transaction_labels.csv")
    }
    if len(rows) != len(labels):
        raise ValueError("Transaction and ground-truth row counts differ")
    with tempfile.TemporaryDirectory() as folder:
        statement = Path(folder) / "statement.csv"
        with statement.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("account_id", "date", "description", "amount"))
            writer.writerows(
                (
                    row["account_id"],
                    row["transaction_date"],
                    row["descriptor"],
                    row["amount_usd"],
                )
                for row in rows
            )
        output = analyze(statement, expense_sign="negative", include_candidates=True)
    predicted = {
        (row["account"], row["merchant"]) for row in output["recurring_payments"]
    }
    months = defaultdict(set)
    latest = {}
    for row in rows:
        account, day = row["account_id"], date.fromisoformat(row["transaction_date"])
        months[account].add((day.year, day.month))
        latest[account] = max(latest.get(account, day), day)
    counts = Counter()
    by_category = defaultdict(Counter)
    mixed_groups = defaultdict(set)
    group_labels = defaultdict(list)
    for row in rows:
        account, day = row["account_id"], date.fromisoformat(row["transaction_date"])
        if (
            len(months[account]) < 3
            or day < latest[account] - timedelta(days=119)
            or float(row["amount_usd"]) >= 0
        ):
            continue
        truth = labels[row["transaction_id"]]["is_recurring"] == "True"
        group = (account, key(row["descriptor"]))
        mixed_groups[group].add(truth)
        group_labels[group].append(truth)
        outcome = (
            ("TP" if truth else "FP")
            if group in predicted
            else ("FN" if truth else "TN")
        )
        counts[outcome] += 1
        by_category[labels[row["transaction_id"]]["true_category_code"]][outcome] += 1

    def metrics(values):
        tp, fp, fn = (values[name] for name in ("TP", "FP", "FN"))
        return {
            "counts": dict(sorted(values.items())),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        }

    return {
        "source": "ReethuVennam/household-spend-intelligence",
        "source_commit": SOURCE_COMMIT,
        "transactions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(
            (dataset / "ground_truth/transaction_labels.csv").read_bytes()
        ).hexdigest(),
        "total_source_rows": len(rows),
        "eligible_accounts": len(months) - len(output["insufficient_accounts"]),
        "mixed_truth_groups": sum(len(values) > 1 for values in mixed_groups.values()),
        "predicted_groups": len(predicted),
        "overall": metrics(counts),
        "candidate_calibration": candidate_calibration(
            output["candidate_scores"], group_labels
        ),
        "by_category": {
            category: metrics(values)
            for category, values in sorted(by_category.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset), indent=2))


if __name__ == "__main__":
    main()
