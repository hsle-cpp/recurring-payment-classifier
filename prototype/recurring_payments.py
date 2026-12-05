"""Import an expense CSV and detect recurring payments with a rule-based baseline."""

import argparse
import csv
import itertools
import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median

# Canonical names and categories for the supported merchants.
MERCHANTS = {
    "city water": ("City Water", "Utilities"),
    "stream box": ("Stream Box", "Subscription"),
    "metro market": ("Metro Market", "Groceries"),
    "office supply": ("Office Supply", "Shopping"),
    "bright insurance": ("Bright Insurance", "Insurance"),
    "bike shop": ("Bike Shop", "Shopping"),
    "mobile net": ("Mobile Net", "Phone"),
    "daily cafe": ("Daily Cafe", "Dining"),
}


def normalize(description):
    name = " ".join(re.findall(r"[a-z]+", description.casefold()))
    return MERCHANTS.get(name, (name.title() or description, "Other"))


def load_statement(path):
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as statement:
        reader = csv.DictReader(statement)
        if not {"date", "description", "amount"} <= set(reader.fieldnames or []):
            raise ValueError("CSV must contain date, description, and amount columns.")
        for row in reader:
            payment_date = date.fromisoformat(row["date"])
            amount = Decimal(row["amount"])
            if not amount.is_finite() or amount <= 0:
                raise ValueError("The expense CSV requires finite, positive amounts.")
            merchant, category = normalize(row["description"])
            groups[merchant, category].append((payment_date, amount))
    return groups


def detect(payments):
    if len(payments) < 3:
        return None
    dates, amounts = zip(*sorted(payments))
    gaps = [(second - first).days for first, second in itertools.pairwise(dates)]
    interval = median(gaps)
    if interval <= 0 or any(abs(gap - interval) > 3 for gap in gaps):
        return None
    if (max(amounts) - min(amounts)) / median(amounts) > Decimal("0.30"):
        return None
    return interval, dates[-1] + timedelta(days=round(interval))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statement", type=Path)
    parser.add_argument(
        "--labels", type=Path, help="Optional merchant-level ground truth."
    )
    args = parser.parse_args()
    try:
        groups = load_statement(args.statement)
        labels = {}
        if args.labels:
            with args.labels.open(newline="", encoding="utf-8-sig") as source:
                labels = {
                    row["merchant"]: {"0": False, "1": True}[row["recurring"]]
                    for row in csv.DictReader(source)
                }
            if labels.keys() != {merchant for merchant, _ in groups}:
                raise ValueError(
                    "Labels must cover every imported merchant exactly once."
                )
    except (OSError, ValueError, KeyError, ArithmeticError) as error:
        parser.error(str(error))

    print(
        f"Imported {sum(map(len, groups.values()))} payments across {len(groups)} merchants."
    )
    print("Merchant | Category | Interval (days) | Next expected payment")
    outcomes = []
    for (merchant, category), payments in sorted(groups.items()):
        prediction = detect(payments)
        if prediction:
            interval, next_date = prediction
            print(f"{merchant} | {category} | {interval:g} | {next_date}")
        if labels:
            outcomes.append((bool(prediction), labels[merchant]))
    if outcomes:
        tp = outcomes.count((True, True))
        fp = outcomes.count((True, False))
        fn = outcomes.count((False, True))
        tn = outcomes.count((False, False))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
