"""Compare a timestamped synthetic CSV with its source project's own parser."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from recurring.analyze import load_csv

SOURCE_COMMIT = "5cd7c8200dabaafa1d4956e90c20e9306b48efa5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_checkout", type=Path)
    args = parser.parse_args()
    checkout = args.source_checkout.resolve()
    path = checkout / "data/sample/bank_c_user_001.csv"
    actual = load_csv(path, None)
    sys.path.insert(0, str(checkout))
    from data.ingestion import ingest_csv

    expected = ingest_csv(str(path))
    matches = sum(
        row[1] == label.date
        and row[2] == label.description
        and abs(row[3] - (label.credit - label.debit)) < 0.001
        for row, label in zip(actual, expected)
    )
    report = {
        "source": "abhiminav/personal-finance-intelligence",
        "source_commit": SOURCE_COMMIT,
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_parser_rows": len(expected),
        "our_parser_rows": len(actual),
        "exact_matches": matches,
    }
    print(json.dumps(report, indent=2))
    if len(actual) != len(expected) or matches != len(expected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
