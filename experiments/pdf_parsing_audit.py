"""Compare public synthetic PDF table extraction with its published CSV snapshots."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from recurring.analyze import load_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples", type=Path, help="Path to AyonPal/bank-statement-pdf-parser/samples"
    )
    args = parser.parse_args()
    report = {
        "source": "AyonPal/bank-statement-pdf-parser",
        "source_commit": "c781b5fd41126dedc124dd9e5bc80016038bea5b",
        "files": {},
    }
    pdfs = sorted((args.samples / "pdfs").glob("*.pdf"))
    if not pdfs:
        parser.error("No PDF fixtures found")
    for pdf in pdfs:
        with (args.samples / "parsed" / (pdf.stem + ".csv")).open(
            newline="", encoding="utf-8-sig"
        ) as source:
            expected = list(csv.DictReader(source))
        actual = load_pdf(pdf, None)
        matches = 0
        for row, label in zip(actual, expected):
            expected_amount = (
                float(label["deposit"])
                if label["deposit"]
                else -float(label["withdrawal"])
            )
            matches += (
                row[1] == datetime.strptime(label["date"], "%d-%m-%Y").date()
                and row[2] == " ".join(label["description"].split())
                and abs(row[3] - expected_amount) < 0.001
            )
        report["files"][pdf.name] = {
            "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
            "expected_rows": len(expected),
            "parsed_rows": len(actual),
            "exact_matches": matches,
        }
    print(json.dumps(report, indent=2))
    if any(
        file["expected_rows"] != file["parsed_rows"]
        or file["exact_matches"] != file["expected_rows"]
        for file in report["files"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
