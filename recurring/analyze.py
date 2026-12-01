"""Analyze a CSV or text PDF statement for recurring expenses."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

import joblib

from recurring.embeddings import encoder
from recurring.features import features, key

ROOT = Path(__file__).resolve().parents[1]
DATE_FIELDS = ("date", "posted_date", "transaction_date", "posting date")
DESCRIPTION_FIELDS = ("description", "descriptor", "merchant", "transaction description")
AMOUNT_FIELDS = ("amount", "transaction amount")
DEBIT_FIELDS = ("debit", "withdrawal", "money out")
ACCOUNT_FIELDS = ("account_id", "account", "account number")
PDF_ROW = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\s+(.+?)\s+(-?\$?[\d,]+\.\d{2})\s*$")


def field(names, options, required=True):
    found = next((names[option.replace("_", " ")] for option in options
                  if option.replace("_", " ") in names), None)
    if required and found is None:
        raise ValueError(f"Missing required column; expected one of: {', '.join(options)}")
    return found


def parse_date(value, date_format):
    if date_format:
        return datetime.strptime(value.strip(), date_format).date()
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value)
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", value):
        first, second, _ = map(int, value.split("/"))
        if first <= 12 and second <= 12:
            raise ValueError("Ambiguous slash date; pass --date-format %m/%d/%Y or %d/%m/%Y")
        return datetime.strptime(value, "%m/%d/%Y" if first <= 12 else "%d/%m/%Y").date()
    raise ValueError(f"Unsupported date: {value}")


def parse_amount(value):
    cleaned = value.strip().replace(",", "").replace("$", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    amount = float(cleaned)
    if not math.isfinite(amount):
        raise ValueError("Amounts must be finite")
    return amount


def load_csv(path, date_format):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        names = {re.sub(r"[\s_]+", " ", name.strip().casefold()): name
                 for name in reader.fieldnames or []}
        date_col = field(names, DATE_FIELDS)
        text_col = field(names, DESCRIPTION_FIELDS)
        amount_col = field(names, AMOUNT_FIELDS, False)
        debit_col = field(names, DEBIT_FIELDS, False)
        if not amount_col and not debit_col:
            raise ValueError("Expected an amount or debit column")
        account_col = field(names, ACCOUNT_FIELDS, False)
        rows = []
        for row in reader:
            if amount_col:
                amount = parse_amount(row[amount_col])
            else:
                debit = parse_amount(row[debit_col]) if row[debit_col].strip() else 0
                amount = -abs(debit) if debit else 0
            rows.append((row[account_col] if account_col else "statement",
                         parse_date(row[date_col], date_format), row[text_col], amount))
        return rows


def load_pdf(path, date_format):
    import pymupdf

    document = pymupdf.open(path)
    rows = []
    for page in document:
        for line in page.get_text().splitlines():
            match = PDF_ROW.match(line)
            if match:
                day, description, amount = match.groups()
                rows.append(("statement", parse_date(day, date_format), description, parse_amount(amount)))
    if not rows:
        raise ValueError("No date-description-amount rows found in text PDF; scanned or unsupported layout")
    return rows


def cadence(gap):
    if 6 <= gap <= 8:
        return "weekly"
    if 12 <= gap <= 17:
        return "biweekly"
    if 25 <= gap <= 35:
        return "monthly"
    if 80 <= gap <= 100:
        return "quarterly"
    return f"about {round(gap)} days"


def analyze(path, date_format=None, expense_sign="auto"):
    if path.suffix.casefold() == ".csv":
        rows = load_csv(path, date_format)
    elif path.suffix.casefold() == ".pdf":
        rows = load_pdf(path, date_format)
    else:
        raise ValueError("Expected .csv or text-based .pdf")
    if not rows:
        raise ValueError("Statement contains no transactions")
    months = {(day.year, day.month) for _, day, _, _ in rows}
    if len(months) < 3:
        raise ValueError("At least three calendar months of transactions are required")
    signs = {amount > 0 for _, _, _, amount in rows if amount}
    if expense_sign == "auto":
        if len(signs) > 1:
            raise ValueError("Mixed-sign amounts; pass --expense-sign negative or positive")
        expense_sign = "positive" if True in signs else "negative"
    latest = {account: max(day for other, day, _, _ in rows if other == account)
              for account, _, _, _ in rows}
    expenses = [(account, day, description, abs(amount), "") for account, day, description, amount in rows
                if day >= latest[account] - timedelta(days=119)
                if amount and (amount < 0 if expense_sign == "negative" else amount > 0)]
    groups = defaultdict(list)
    for item in expenses:
        groups[(item[0], key(item[2]))].append(item)
    bundle = joblib.load(ROOT / "experiments/recurrence_model.joblib")
    results = []
    candidates = [((account, merchant), items) for (account, merchant), items in groups.items()
                  if merchant and len(items) >= 2]
    if candidates:
        numeric = bundle["model"].predict_proba([features(items) for _, items in candidates])[:, 1]
        embeddings = encoder().encode([merchant for (_, merchant), _ in candidates],
                                      batch_size=256, normalize_embeddings=True)
        text = bundle["text_model"].predict_proba(embeddings)[:, 1]
        probabilities = bundle["calibration"].predict((numeric + text) / 2)
    else:
        probabilities = []
    for ((account, merchant), items), probability in zip(candidates, probabilities):
        probability = float(probability)
        if probability < bundle["threshold"]:
            continue
        dates = sorted(item[1] for item in items)
        gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
        typical_gap = median(gaps)
        results.append({"account": account, "merchant": merchant, "count": len(items),
                        "cadence": cadence(typical_gap), "next_expected_date": str(dates[-1] + timedelta(days=round(typical_gap))),
                        "confidence": round(probability, 3)})
    return {"input": str(path), "months": len(months), "analysis_window_days": 120,
            "expense_count": len(expenses),
            "recurring_payments": sorted(results, key=lambda result: (-result["confidence"], result["merchant"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statement", type=Path)
    parser.add_argument("--date-format", help="strptime format for non-ISO dates, e.g. %%m/%%d/%%Y")
    parser.add_argument("--expense-sign", choices=("auto", "negative", "positive"), default="auto")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.statement, args.date_format, args.expense_sign), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
