"""Compare raw and noise-token-cleaned description grouping against merchant IDs."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from experiments.train_recurrence import key

ROOT = Path(__file__).resolve().parents[1]


def baseline(text):
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def strip_reference_codes(text):
    return key(text)


def cleaned(text):
    chunks = baseline(text).split()
    kept = [
        chunk
        for chunk in chunks
        if chunk not in {"com", "membership", "usa", "sg", "inc", "llc", "web", "id"}
    ]
    return " ".join(kept or chunks)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def evaluate(source, records):
    result = {}
    for name, normalizer in (
        ("baseline", baseline),
        ("cleaned", cleaned),
        ("reference_codes_removed", strip_reference_codes),
    ):
        groups = defaultdict(set)
        series = defaultdict(set)
        for account, description, merchant, stream in records:
            normalized = normalizer(description)
            if merchant:
                groups[account, normalized].add(merchant)
            if stream:
                series[account, stream].add(normalized)
        result[name] = {
            "groups": len(groups),
            "merchant_collision_groups": sum(
                len(merchants) > 1 for merchants in groups.values()
            ),
            "labeled_series": len(series),
            "series_fragmented": sum(len(names) > 1 for names in series.values()),
        }
    return source, result


def main():
    base = ROOT / "data/raw/household_budget_tiny"
    labels = {
        row["txn_id"]: row for row in read(base / "ground_truth/transaction_labels.csv")
    }
    household = [
        (
            row["account_id"],
            row["descriptor"],
            labels[row["txn_id"]]["true_merchant_id"],
            labels[row["txn_id"]]["rec_id"],
        )
        for row in read(base / "data/transactions.csv")
    ]
    base = ROOT / "data/raw/misata_preview/us-bank-transactions-preview"
    misata = [
        (row["account_id"], row["description"], row["merchant_id"], row["stream_id"])
        for row in read(base / "transactions.csv")
    ]
    print(
        json.dumps(
            dict([evaluate("household", household), evaluate("misata", misata)]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
