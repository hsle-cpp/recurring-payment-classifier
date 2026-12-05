"""One-shot audit on mbazouz/synthetic-bank-dataset transaction exports."""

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

SOURCE_COMMIT = "7418fa18ebc261c81a0133ead633d63e84a03cf9"
RECURRING_SUBCATEGORIES = {
    "rent",
    "loyer",
    "auto_loan",
    "mortgage",
    "credit_immobilier",
    "credit_auto",
    "consumer_loan",
}


def audit(source):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with tempfile.TemporaryDirectory() as folder:
        statement = Path(folder) / "statement.csv"
        with statement.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("account_id", "date", "description", "amount"))
            writer.writerows(
                (row["account_id"], row["timestamp"][:10], row["label"], row["amount"])
                for row in rows
            )
        output = analyze(statement, expense_sign="negative", include_candidates=True)
    predicted = {
        (item["account"], item["merchant"]) for item in output["recurring_payments"]
    }
    months = defaultdict(set)
    latest = {}
    for row in rows:
        account = row["account_id"]
        day = date.fromisoformat(row["timestamp"][:10])
        months[account].add((day.year, day.month))
        latest[account] = max(latest.get(account, day), day)
    confusion = Counter()
    by_country = defaultdict(Counter)
    errors = defaultdict(Counter)
    group_sizes = Counter()
    group_truth = defaultdict(set)
    group_labels = defaultdict(list)
    eligible = []
    for row in rows:
        account = row["account_id"]
        day = date.fromisoformat(row["timestamp"][:10])
        if (
            len(months[account]) < 3
            or day < latest[account] - timedelta(days=119)
            or float(row["amount"]) >= 0
        ):
            continue
        group = (account, key(row["label"]))
        group_sizes[group] += 1
        eligible.append((row, group))
    for row, group in eligible:
        truth = (
            row["is_subscription"] == "True"
            or row["subcategory"] in RECURRING_SUBCATEGORIES
        )
        group_truth[group].add(truth)
        group_labels[group].append(truth)
        outcome = (
            ("TP" if truth else "FP")
            if group in predicted
            else ("FN" if truth else "TN")
        )
        confusion[outcome] += 1
        by_country[row["country"]][outcome] += 1
        if outcome in {"FP", "FN"}:
            errors[outcome][f"{row['category']}/{row['subcategory']}"] += 1

    def metrics(counts):
        tp, fp, fn = (counts[name] for name in ("TP", "FP", "FN"))
        return {
            "counts": dict(sorted(counts.items())),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        }

    return {
        "source": "mbazouz/synthetic-bank-dataset",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "truth_definition": "is_subscription or recurring rent/loan subcategory; debit transactions only",
        "total_source_rows": len(rows),
        "eligible_accounts": len(months) - len(output["insufficient_accounts"]),
        "mixed_truth_groups": sum(len(values) > 1 for values in group_truth.values()),
        "positive_rows_in_singletons": sum(
            row["is_subscription"] == "True"
            or row["subcategory"] in RECURRING_SUBCATEGORIES
            for row, group in eligible
            if group_sizes[group] < 2
        ),
        "false_negatives_by_group_size": dict(
            sorted(
                Counter(
                    min(group_sizes[group], 5)
                    for row, group in eligible
                    if (
                        row["is_subscription"] == "True"
                        or row["subcategory"] in RECURRING_SUBCATEGORIES
                    )
                    and group not in predicted
                ).items()
            )
        ),
        "predicted_groups": len(predicted),
        "overall": metrics(confusion),
        "candidate_calibration": candidate_calibration(
            output["candidate_scores"], group_labels
        ),
        "largest_error_categories": {
            kind: dict(counts.most_common(10)) for kind, counts in errors.items()
        },
        "by_country": {
            country: metrics(counts) for country, counts in sorted(by_country.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transactions", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.transactions), indent=2))


if __name__ == "__main__":
    main()
