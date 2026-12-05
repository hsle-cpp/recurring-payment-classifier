"""Exploratory, reproducible rule sweep on the pinned Household Budget tiny data."""

import argparse
import csv
import itertools
import json
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/raw/household_budget_tiny"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def normalized(text):
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def detect(rows, minimum, gap_tolerance, amount_tolerance):
    if len(rows) < minimum:
        return False
    ordered = sorted(rows, key=lambda row: row[0])
    gaps = [(b[0] - a[0]).days for a, b in itertools.pairwise(ordered)]
    typical_gap = median(gaps)
    amounts = [amount for _, amount, _ in ordered]
    typical_amount = median(amounts)
    return (
        typical_gap > 0
        and all(abs(gap - typical_gap) <= gap_tolerance for gap in gaps)
        and (max(amounts) - min(amounts)) / typical_amount <= amount_tolerance
    )


def score(groups, minimum, gap_tolerance, amount_tolerance):
    tp = fp = fn = tn = 0
    for rows in groups.values():
        predicted = detect(rows, minimum, gap_tolerance, amount_tolerance)
        actual = any(rec_id for _, _, rec_id in rows)
        if predicted and actual:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    return {
        "groups": len(groups),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else 0,
    }


def missed_positive_breakdown(groups):
    reasons = {"fewer_than_three": 0, "gap_rule": 0, "amount_rule": 0}
    mixed = 0
    for rows in groups.values():
        if not any(rec_id for _, _, rec_id in rows):
            continue
        if any(not rec_id for _, _, rec_id in rows):
            mixed += 1
        if len(rows) < 3:
            reasons["fewer_than_three"] += 1
            continue
        ordered = sorted(rows, key=lambda row: row[0])
        gaps = [(b[0] - a[0]).days for a, b in itertools.pairwise(ordered)]
        typical_gap = median(gaps)
        amounts = [amount for _, amount, _ in ordered]
        if typical_gap <= 0 or any(abs(gap - typical_gap) > 3 for gap in gaps):
            reasons["gap_rule"] += 1
        elif (max(amounts) - min(amounts)) / median(amounts) > Decimal("0.30"):
            reasons["amount_rule"] += 1
    return {
        "missed_positive_reasons": reasons,
        "positive_groups_mixed_with_nonrecurring": mixed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 6, 30))
    args = parser.parse_args()
    labels = {
        row["txn_id"]: row for row in read(BASE / "ground_truth/transaction_labels.csv")
    }
    groups = {
        mode: defaultdict(list)
        for mode in ("oracle_merchant", "exact_descriptor", "normalized_descriptor")
    }
    included = 0
    for row in read(BASE / "data/transactions.csv"):
        day = date.fromisoformat(row["posted_date"])
        amount = Decimal(row["amount"])
        if not (args.start <= day <= args.end and amount < 0):
            continue
        label = labels[row["txn_id"]]
        included += 1
        keys = {
            "oracle_merchant": label["true_merchant_id"],
            "exact_descriptor": row["descriptor"],
            "normalized_descriptor": normalized(row["descriptor"]),
        }
        for mode, key in keys.items():
            groups[mode][(row["account_id"], key)].append(
                (day, -amount, label["rec_id"])
            )
    report = {
        "dataset": "household_budget_tiny",
        "window": f"{args.start}..{args.end}",
        "unit": "account and merchant/descriptor group; positive if any labeled recurring transaction",
        "included_debits": included,
        "results": {},
    }
    for mode, grouped in groups.items():
        report["results"][mode] = {
            "current_rule": score(grouped, 3, 3, Decimal("0.30")),
            "two_payments": score(grouped, 2, 3, Decimal("0.30")),
            "gap_7_days": score(grouped, 3, 7, Decimal("0.30")),
            "no_amount_limit": score(grouped, 3, 3, Decimal(1000000)),
            "diagnostics": missed_positive_breakdown(grouped),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
