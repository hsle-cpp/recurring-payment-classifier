"""Evaluate a strict annual-pair rule against labeled Misata preview streams."""

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import median

from recurring.features import key, payment_description

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/raw/misata_preview/us-bank-transactions-preview"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def looks_annual(items):
    if not 2 <= len(items) <= 3:
        return False
    ordered = sorted(items, key=lambda item: item[0])
    gaps = [(right[0] - left[0]).days for left, right in itertools.pairwise(ordered)]
    amounts = [item[1] for item in ordered]
    return all(330 <= gap <= 400 for gap in gaps) and max(amounts) - min(
        amounts
    ) <= 0.15 * median(amounts)


def main():
    frequencies = {
        row["stream_id"]: row["frequency"]
        for row in read(BASE / "recurring_streams.csv")
    }
    rows = list(read(BASE / "transactions.csv"))
    latest = {}
    for row in rows:
        account, day = row["account_id"], date.fromisoformat(row["posted_date"])
        latest[account] = max(latest.get(account, day), day)
    groups = defaultdict(list)
    for row in rows:
        account, day = row["account_id"], date.fromisoformat(row["posted_date"])
        amount = float(row["amount"])
        if (
            amount < 0
            and payment_description(row["description"])
            and (latest[account] - day).days <= 800
        ):
            groups[(account, key(row["description"]))].append(
                (day, -amount, row["stream_id"], row["customer_id"])
            )
    counts = defaultdict(Counter)
    positive_groups = defaultdict(int)
    for items in groups.values():
        if not items or not items[0][3]:
            continue
        identity = items[0][3]
        rank = (
            int(hashlib.sha256(("misata:" + identity).encode()).hexdigest(), 16) % 100
        )
        partition = "train" if rank < 70 else "validation" if rank < 85 else "test"
        annual = [item for item in items if frequencies.get(item[2]) == "annual"]
        if len(annual) >= 2:
            positive_groups[partition] += 1
        predicted = looks_annual(items)
        if predicted:
            counts[partition]["tp" if len(annual) == len(items) else "fp"] += 1
        elif len(annual) >= 2:
            counts[partition]["fn"] += 1
    report = {
        "source": "Misata preview",
        "window_days": 800,
        "rule": "2-3 charges, all gaps 330-400 days, amount range <=15% of median",
        "partitions": {
            name: {"positive_groups": positive_groups[name], **counts[name]}
            for name in ("train", "validation", "test")
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
