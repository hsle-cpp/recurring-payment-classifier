"""Analyze CSV or selectable-text PDF statements for recurring expenses."""

import argparse
import csv
import itertools
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

import joblib

from recurring.embeddings import encoder
from recurring.features import key, payment_description
from recurring.pdf_tables import extract_page
from recurring.scoring import (
    combine_probabilities,
    eligible_candidate,
    numeric_probabilities,
)

ROOT = Path(__file__).resolve().parents[1]
DATE_FIELDS = (
    "date",
    "posted_date",
    "transaction_date",
    "posting date",
    "txn date",
    "value date",
    "data",
    "data lancamento",
)
DESCRIPTION_FIELDS = (
    "description",
    "descriptor",
    "merchant",
    "transaction description",
    "narration",
    "particulars",
    "memo",
    "payee",
    "historico",
    "descricao",
)
AMOUNT_FIELDS = ("amount", "transaction amount", "valor")
DEBIT_FIELDS = ("debit", "withdrawal", "money out", "debito")
ACCOUNT_FIELDS = ("account_id", "account", "account number")
DIRECTION_FIELDS = ("dr cr", "debit credit")
PDF_ROW = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\s+(.+?)\s+(-?\$?[\d,]+\.\d{2})\s*$"
)


def field(names, options, required=True):
    found = next(
        (
            original
            for option in options
            for normalized, original in names.items()
            if normalized == option.replace("_", " ")
            or normalized.startswith(option.replace("_", " ") + " ")
        ),
        None,
    )
    if required and found is None:
        raise ValueError(
            f"Missing required column; expected one of: {', '.join(options)}"
        )
    return found


def normalize_header(value):
    plain = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", plain))


def infer_date_format(values):
    first_late = second_late = False
    separator = None
    for value in values:
        value = (value or "").strip().split()[0] if value and value.strip() else ""
        match = re.fullmatch(r"\s*(\d{1,2})([/\-])(\d{1,2})\2\d{4}\s*", value or "")
        if match:
            first, second = int(match.group(1)), int(match.group(3))
            separator = match.group(2)
            first_late |= first > 12
            second_late |= second > 12
    if first_late and second_late:
        raise ValueError("Conflicting slash-date order; pass --date-format")
    if first_late:
        return f"%d{separator}%m{separator}%Y"
    if second_late:
        return f"%m{separator}%d{separator}%Y"
    return None


def parse_date(value, date_format):
    value = value.strip().split()[0]
    if date_format:
        return datetime.strptime(value, date_format).date()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value)
    match = re.fullmatch(r"(\d{1,2})([/\-])(\d{1,2})\2(\d{4})", value)
    if match:
        first, second = int(match.group(1)), int(match.group(3))
        separator = match.group(2)
        if first <= 12 and second <= 12:
            raise ValueError("Ambiguous day/month date; pass --date-format")
        return datetime.strptime(
            value,
            f"%m{separator}%d{separator}%Y"
            if first <= 12
            else f"%d{separator}%m{separator}%Y",
        ).date()
    raise ValueError(f"Unsupported date: {value}")


def parse_amount(value):
    cleaned = (
        value.strip()
        .replace("R$", "")
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .strip()
    )
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    if cleaned.endswith("-"):
        cleaned = "-" + cleaned[:-1]
    if cleaned.endswith((" D", " C")):
        suffix = cleaned[-1]
        cleaned = cleaned[:-2]
        if suffix == "D":
            cleaned = "-" + cleaned.lstrip("-")
    if "," in cleaned and "." in cleaned:
        cleaned = (
            cleaned.replace(".", "").replace(",", ".")
            if cleaned.rfind(",") > cleaned.rfind(".")
            else cleaned.replace(",", "")
        )
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    cleaned = cleaned.replace(" ", "")
    amount = float(cleaned)
    if not math.isfinite(amount):
        raise ValueError("Amounts must be finite")
    return amount


def find_csv_header(lines):
    for index, line in enumerate(lines[:30]):
        for delimiter in (",", ";", "\t", "|"):
            header = next(csv.reader([line], delimiter=delimiter))
            names = {}
            for name in header:
                names.setdefault(normalize_header(name), name)
            if (
                field(names, DATE_FIELDS, False)
                and field(names, DESCRIPTION_FIELDS, False)
                and (
                    field(names, AMOUNT_FIELDS, False)
                    or field(names, DEBIT_FIELDS, False)
                )
            ):
                break
        else:
            continue
        break
    else:
        raise ValueError(
            "No supported date, description, and amount/debit header found in first 30 lines"
        )
    return index, delimiter, header, names


def preamble_account_id(lines, delimiter):
    account = "statement"
    for line in lines:
        cells = next(csv.reader([line], delimiter=delimiter))
        for position, cell in enumerate(cells):
            if normalize_header(cell) in {"account no", "account number", "account id"}:
                account = next(
                    (value.strip() for value in cells[position + 1 :] if value.strip()),
                    account,
                )
    return account


def csv_date_format(rows, date_col, preamble):
    date_format = infer_date_format([row[date_col] for row in rows])
    if date_format:
        return date_format

    # A dated statement period can settle an otherwise ambiguous day/month order.
    period_dates = re.findall(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{4}\b", "\n".join(preamble))
    period_format = infer_date_format(period_dates)
    if not period_format:
        return None
    sample_date = next(
        (
            row[date_col].strip().split()[0]
            for row in rows
            if row.get(date_col, "").strip()
        ),
        "",
    )
    separator_match = re.search(r"\d{1,2}([/\-])\d{1,2}", sample_date)
    if not separator_match:
        return None
    separator = separator_match.group(1)
    if period_format.startswith("%d"):
        return f"%d{separator}%m{separator}%Y"
    return f"%m{separator}%d{separator}%Y"


def load_csv(path, date_format, *, with_direction=False):
    content = path.read_bytes()
    try:
        lines = content.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError:
        lines = content.decode("cp1252").splitlines()
    index, delimiter, header, names = find_csv_header(lines)
    seen = defaultdict(int)
    unique_header = []
    for name in header:
        seen[name] += 1
        unique_header.append(
            name if seen[name] == 1 else f"{name} [duplicate {seen[name]}]"
        )
    reader = csv.DictReader(
        lines[index + 1 :], delimiter=delimiter, fieldnames=unique_header
    )
    with_rows = list(reader)
    preamble_account = preamble_account_id(lines[:index], delimiter)
    date_col = field(names, DATE_FIELDS)
    if date_format is None:
        date_format = csv_date_format(with_rows, date_col, lines[:index])
    text_col = field(names, DESCRIPTION_FIELDS)
    amount_col = field(names, AMOUNT_FIELDS, False)
    debit_col = field(names, DEBIT_FIELDS, False)
    account_col = field(names, ACCOUNT_FIELDS, False)
    direction_col = field(names, DIRECTION_FIELDS, False)
    rows = []
    for row in with_rows:
        if not row.get(date_col, "").strip() or row.get(
            text_col, ""
        ).strip().casefold().startswith(("total", "saldo")):
            continue
        if amount_col:
            amount = parse_amount(row[amount_col])
            if direction_col:
                direction = row[direction_col].strip().casefold()
                if direction in {"dr", "debit"}:
                    amount = -abs(amount)
                elif direction in {"cr", "credit"}:
                    amount = abs(amount)
                elif direction:
                    raise ValueError(
                        f"Unsupported debit/credit direction: {row[direction_col]}"
                    )
        else:
            debit = parse_amount(row[debit_col]) if row[debit_col].strip() else 0
            amount = -abs(debit) if debit else 0
        rows.append(
            (
                row[account_col].strip() if account_col else preamble_account,
                parse_date(row[date_col], date_format),
                row[text_col],
                amount,
            )
        )
    directional = bool(direction_col or (debit_col and not amount_col))
    return (rows, directional) if with_direction else rows


def load_pdf(path, date_format, *, with_direction=False):
    import pymupdf

    document = pymupdf.open(path)
    cover = document[0].get_text() if len(document) else ""
    account_match = re.search(
        r"ACCOUNT NUMBER\s*\n\s*([A-Za-z0-9*Xx-]+)", cover, re.IGNORECASE
    )
    account = account_match.group(1) if account_match else "statement"
    if date_format is None:
        slash_dates = [
            value
            for page in document
            for value in re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", page.get_text())
        ]
        date_format = infer_date_format(slash_dates)
    rows = []
    directional_table_only = True
    for page_number, page in enumerate(document, start=1):
        table_rows = extract_page(page, date_format)
        if table_rows:
            rows.extend(
                (account, day, description, amount)
                for _, day, description, amount in table_rows
            )
            continue
        fallback_count = 0
        for line in page.get_text().splitlines():
            match = PDF_ROW.match(line)
            if match:
                directional_table_only = False
                day, description, amount = match.groups()
                rows.append(
                    (
                        account,
                        parse_date(day, date_format),
                        description,
                        parse_amount(amount),
                    )
                )
                fallback_count += 1
        if not fallback_count:
            words = [word[4] for word in page.get_text("words")]
            dates = sum(
                bool(
                    re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}", word)
                )
                for word in words
            )
            money = sum(
                bool(re.fullmatch(r"-?\$?[\d,]+\.\d{2}", word)) for word in words
            )
            if dates >= 2 and money >= 2:
                raise ValueError(
                    f"Unsupported transaction layout on PDF page {page_number}"
                )
    if not rows:
        raise ValueError(
            "No date-description-amount rows found in text PDF; scanned or unsupported layout"
        )
    return (rows, directional_table_only) if with_direction else rows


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


def load_statements(paths, date_format):
    """Merge overlapping exports while keeping genuine duplicate charges."""
    rows = []
    retained_counts = Counter()
    directional_files = []
    for current in paths:
        if current.suffix.casefold() == ".csv":
            file_rows, directional = load_csv(current, date_format, with_direction=True)
        elif current.suffix.casefold() == ".pdf":
            file_rows, directional = load_pdf(current, date_format, with_direction=True)
        else:
            raise ValueError("Expected .csv or text-based .pdf")
        directional_files.append(directional)
        file_counts = Counter()
        for row in file_rows:
            file_counts[row] += 1
            if file_counts[row] > retained_counts[row]:
                rows.append(row)
        for row, count in file_counts.items():
            retained_counts[row] = max(retained_counts[row], count)
    if not rows:
        raise ValueError("Statement contains no transactions")
    return rows, directional_files


def account_coverage(rows):
    months_by_account = defaultdict(set)
    earliest = {}
    latest = {}
    for account, day, _, _ in rows:
        months_by_account[account].add((day.year, day.month))
        earliest[account] = min(earliest.get(account, day), day)
        latest[account] = max(latest.get(account, day), day)
    eligible_accounts = {
        account for account, months in months_by_account.items() if len(months) >= 3
    }
    if not eligible_accounts:
        raise ValueError("At least three calendar months per account are required")
    return months_by_account, earliest, latest, eligible_accounts


def resolve_expense_sign(rows, eligible_accounts, directional_files, expense_sign):
    if expense_sign != "auto":
        return expense_sign
    signs = {
        amount > 0
        for account, _, _, amount in rows
        if account in eligible_accounts and amount
    }
    if len(signs) > 1:
        if not all(directional_files):
            raise ValueError(
                "Mixed-sign amounts; pass --expense-sign negative or positive"
            )
        return "negative"
    return "positive" if True in signs else "negative"


def select_expenses(rows, eligible_accounts, latest, expense_sign):
    expenses = []
    older_expenses = Counter()
    for account, day, description, amount in rows:
        if account not in eligible_accounts or not amount:
            continue
        if (
            amount < 0 if expense_sign == "negative" else amount > 0
        ) and payment_description(description):
            if day >= latest[account] - timedelta(days=119):
                expenses.append((account, day, description, abs(amount), ""))
            else:
                older_expenses[account] += 1
    return expenses, older_expenses


def score_candidates(groups):
    candidates = [
        ((account, merchant), items)
        for (account, merchant), items in groups.items()
        if merchant and eligible_candidate(items)
    ]
    bundle = joblib.load(ROOT / "experiments/recurrence_model.joblib")
    if not candidates:
        return candidates, [], bundle["threshold"]

    item_groups = [items for _, items in candidates]
    numeric = numeric_probabilities(bundle["model"], item_groups)
    embeddings = encoder().encode(
        [merchant for (_, merchant), _ in candidates],
        batch_size=256,
        normalize_embeddings=True,
    )
    text = bundle["text_model"].predict_proba(embeddings)[:, 1]
    probabilities = bundle["calibration"].predict(
        combine_probabilities(numeric, text, item_groups)
    )
    return candidates, probabilities, bundle["threshold"]


def payment_result(account, merchant, items, probability):
    dates = sorted(item[1] for item in items)
    gaps = [(later - earlier).days for earlier, later in itertools.pairwise(dates)]
    typical_gap = median(gaps)
    return {
        "account": account,
        "merchant": merchant,
        "count": len(items),
        "cadence": cadence(typical_gap),
        "next_expected_date": str(dates[-1] + timedelta(days=round(typical_gap))),
        "confidence": round(float(probability), 3),
    }


def analyze(path, date_format=None, expense_sign="auto", *, include_candidates=False):
    paths = [path] if isinstance(path, Path) else list(path)
    if not paths:
        raise ValueError("Provide at least one statement")
    rows, directional_files = load_statements(paths, date_format)
    months_by_account, earliest, latest, eligible_accounts = account_coverage(rows)
    expense_sign = resolve_expense_sign(
        rows, eligible_accounts, directional_files, expense_sign
    )
    expenses, older_expenses = select_expenses(
        rows, eligible_accounts, latest, expense_sign
    )
    groups = defaultdict(list)
    for item in expenses:
        groups[(item[0], key(item[2]))].append(item)
    candidates, probabilities, threshold = score_candidates(groups)
    results = [
        payment_result(account, merchant, items, probability)
        for ((account, merchant), items), probability in zip(candidates, probabilities)
        if probability >= threshold
    ]
    output = {
        "input": [str(current) for current in paths],
        "months": len(
            {
                month
                for account in eligible_accounts
                for month in months_by_account[account]
            }
        ),
        "months_by_account": {
            account: len(months) for account, months in months_by_account.items()
        },
        "history_span_days_by_account": {
            account: (latest[account] - earliest[account]).days + 1
            for account in months_by_account
        },
        "insufficient_accounts": sorted(set(months_by_account) - eligible_accounts),
        "analysis_window_days": 120,
        "older_expenses_outside_window_by_account": {
            account: older_expenses[account] for account in sorted(eligible_accounts)
        },
        "expense_count": len(expenses),
        "insufficient_evidence": {
            "single_observation_groups": sum(
                len(items) == 1 for items in groups.values()
            ),
            "irregular_two_observation_groups": sum(
                len(items) == 2 and not eligible_candidate(items)
                for items in groups.values()
            ),
            "note": "One charge or two charges at an unrecognized interval cannot establish recurrence; annual and other long cadences need more history.",
        },
        "recurring_payments": sorted(
            results, key=lambda result: (-result["confidence"], result["merchant"])
        ),
    }
    if include_candidates:
        output["candidate_scores"] = [
            {
                "account": account,
                "merchant": merchant,
                "count": len(items),
                "confidence": float(probability),
            }
            for ((account, merchant), items), probability in zip(
                candidates, probabilities
            )
        ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statement", type=Path, nargs="+")
    parser.add_argument(
        "--date-format", help="strptime format for non-ISO dates, e.g. %%m/%%d/%%Y"
    )
    parser.add_argument(
        "--expense-sign", choices=("auto", "negative", "positive"), default="auto"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                analyze(args.statement, args.date_format, args.expense_sign), indent=2
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
