"""Probe a strict annual-pair rule on the public Ghostsubs synthetic generator."""

import argparse
import hashlib
import itertools
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

from recurring.analyze import load_csv
from recurring.features import key, payment_description

ANNUAL_KEYS = {
    "adobe creative cloud ca",
    "amazon prime",
    "costco annual renewal",
    "planet fit annual fee",
}


def candidates(path):
    rows = load_csv(path, None)
    latest = max(row[1] for row in rows)
    groups = defaultdict(list)
    for _, day, description, amount in rows:
        if (
            amount < 0
            and payment_description(description)
            and (latest - day).days <= 800
        ):
            groups[key(description)].append((day, -amount))
    found = set()
    for merchant, items in groups.items():
        if not 2 <= len(items) <= 3:
            continue
        ordered = sorted(items)
        gaps = [
            (right[0] - left[0]).days for left, right in itertools.pairwise(ordered)
        ]
        amounts = [amount for _, amount in ordered]
        if all(330 <= gap <= 400 for gap in gaps) and max(amounts) - min(
            amounts
        ) <= 0.15 * median(amounts):
            found.add(merchant)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--start", type=int, default=9000)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    sys.path.insert(0, str(args.generator.resolve()))
    from scripts.make_examples import main as generate

    found_count = true_positive = false_positive = 0
    false_keys = defaultdict(int)
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)
        for seed in range(args.start, args.start + args.count):
            generate(output, seed)
            predicted = candidates(output / "card-b.csv")
            true_positive += len(predicted & ANNUAL_KEYS)
            false_positive += len(predicted - ANNUAL_KEYS)
            for merchant in predicted - ANNUAL_KEYS:
                false_keys[merchant] += 1
            found_count += len(predicted)
    print(
        json.dumps(
            {
                "source": "vinimabreu/ghostsubs",
                "source_commit": "96f16489ac38a4272574ac657f2ba33f7486e1a5",
                "generator_sha256": hashlib.sha256(
                    (args.generator / "scripts/make_examples.py").read_bytes()
                ).hexdigest(),
                "seed_start": args.start,
                "seed_count": args.count,
                "planted_annual_groups": 4 * args.count,
                "predicted_groups": found_count,
                "true_positive_groups": true_positive,
                "false_positive_groups": false_positive,
                "false_positive_keys": dict(sorted(false_keys.items())),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
