"""Compare a synthetic debit/credit PDF with its source CSV transaction by transaction."""

import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from recurring.analyze import load_csv, load_pdf

SOURCE_COMMIT = "5cd7c8200dabaafa1d4956e90c20e9306b48efa5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path)
    args = parser.parse_args()
    pdf = args.sample_dir / "synthetic_12_month_statement.pdf"
    csv_path = args.sample_dir / "synthetic_12_month_statement.csv"
    actual = load_pdf(pdf, None)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        expected = list(csv.DictReader(stream))
    matches = sum(
        row[1] == date.fromisoformat(label["Date"])
        and row[2] == label["Description"]
        and abs(
            row[3]
            - (float(label["Credit"]) if label["Credit"] else -float(label["Debit"]))
        )
        < 0.001
        for row, label in zip(actual, expected)
    )
    report = {
        "source": "abhiminav/personal-finance-intelligence",
        "source_commit": SOURCE_COMMIT,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "expected_rows": len(expected),
        "parsed_rows": len(actual),
        "exact_matches": matches,
    }
    bank_a = args.sample_dir / "bank_a_user_001.csv"
    bank_b = args.sample_dir / "bank_b_user_001.csv"
    rows_a, rows_b = load_csv(bank_a, None), load_csv(bank_b, None)
    report["csv_pair"] = {
        "bank_a_sha256": hashlib.sha256(bank_a.read_bytes()).hexdigest(),
        "bank_b_sha256": hashlib.sha256(bank_b.read_bytes()).hexdigest(),
        "bank_a_rows": len(rows_a),
        "bank_b_rows": len(rows_b),
        "exact_matches": sum(a == b for a, b in zip(rows_a, rows_b)),
    }
    print(json.dumps(report, indent=2))
    if (
        len(expected) != len(actual)
        or matches != len(expected)
        or len(rows_a) != len(rows_b)
        or report["csv_pair"]["exact_matches"] != len(rows_a)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
