"""Basic structural checks of the downloaded research datasets; no training."""

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def structure(rows, key, date_key, date_format, account_key, description_key):
    dates = []
    accounts = defaultdict(list)
    invalid_dates = invalid_amounts = 0
    for row in rows:
        try:
            day = datetime.strptime(row[date_key], date_format).date()
            dates.append(day)
            accounts[row[account_key]].append(day)
        except ValueError:
            invalid_dates += 1
        try:
            invalid_amounts += not Decimal(row["amount"]).is_finite()
        except InvalidOperation:
            invalid_amounts += 1
    return {
        "rows": len(rows),
        "accounts": len(accounts),
        "duplicate_ids": len(rows) - len({r[key] for r in rows}),
        "duplicate_full_rows": len(rows) - len({tuple(r.items()) for r in rows}),
        "date_min": str(min(dates)),
        "date_max": str(max(dates)),
        "invalid_dates": invalid_dates,
        "invalid_amounts": invalid_amounts,
        "missing_descriptions": sum(not r[description_key].strip() for r in rows),
        "accounts_spanning_180_days": sum(
            (max(ds) - min(ds)).days >= 180 for ds in accounts.values()
        ),
        "coverage_note": "A 180-day observed span does not prove complete statement coverage.",
    }


def main():
    report = {}
    base = ROOT / "raw/misata_preview/us-bank-transactions-preview"
    tx = read(base / "transactions.csv")
    series = read(base / "recurring_streams.csv")
    streams = {r["stream_id"]: r for r in series}
    accounts = {r["account_id"] for r in read(base / "accounts.csv")}
    audit = structure(
        tx, "transaction_id", "posted_date", "%Y-%m-%d", "account_id", "description"
    )
    audit.update(
        {
            "customers": len({r["customer_id"] for r in tx}),
            "series": len(series),
            "cadences": dict(Counter(r["frequency"] for r in series)),
            "outflow_series": sum(r["direction"] == "outflow" for r in series),
            "outflow_cadences": dict(
                Counter(r["frequency"] for r in series if r["direction"] == "outflow")
            ),
            "recurring_transactions": sum(bool(r["stream_id"]) for r in tx),
            "unknown_stream_references": sum(
                bool(r["stream_id"]) and r["stream_id"] not in streams for r in tx
            ),
            "stream_account_mismatches": sum(
                r["stream_id"] in streams
                and r["account_id"] != streams[r["stream_id"]]["account_id"]
                for r in tx
            ),
            "stream_customer_mismatches": sum(
                r["stream_id"] in streams
                and r["customer_id"] != streams[r["stream_id"]]["customer_id"]
                for r in tx
            ),
            "stream_account_note": "Same-customer cross-account references include internal transfer counterpart entries and debit-card charges; review stream semantics before account-level labeling.",
            "unknown_account_references": sum(
                r["account_id"] not in accounts for r in tx
            ),
        }
    )
    report["misata_preview"] = audit

    base = ROOT / "raw/household_budget_tiny"
    tx = read(base / "data/transactions.csv")
    labels = read(base / "ground_truth/transaction_labels.csv")
    series = read(base / "ground_truth/recurring_series.csv")
    ids = {r["txn_id"] for r in tx}
    label_ids = {r["txn_id"] for r in labels}
    stream_ids = {r["rec_id"] for r in series}
    audit = structure(
        tx, "txn_id", "posted_date", "%Y-%m-%d", "account_id", "descriptor"
    )
    audit.update(
        {
            "users": len({r["user_id"] for r in tx}),
            "series": len(series),
            "cadences": dict(Counter(r["cadence"] for r in series)),
            "debit_series": sum(r["direction"] == "DEBIT" for r in series),
            "debit_cadences": dict(
                Counter(r["cadence"] for r in series if r["direction"] == "DEBIT")
            ),
            "recurring_transactions": sum(bool(r["rec_id"]) for r in labels),
            "unknown_series_references": sum(
                bool(r["rec_id"]) and r["rec_id"] not in stream_ids for r in labels
            ),
            "labels_without_transaction": len(label_ids - ids),
            "transactions_without_label": len(ids - label_ids),
            "duplicate_label_ids": len(labels) - len(label_ids),
        }
    )
    report["household_budget_tiny"] = audit

    rows = read(ROOT / "raw/moneyvis/data.csv")
    dates = [datetime.strptime(r["Transaction Date"], "%d/%m/%Y").date() for r in rows]
    report["moneyvis"] = {
        "rows": len(rows),
        "date_min": str(min(dates)),
        "date_max": str(max(dates)),
        "accounts": len({r["Account Number"] for r in rows}),
        "duplicate_full_rows": len(rows) - len({tuple(r.items()) for r in rows}),
        "missing_descriptions": sum(
            not r["Transaction Description"].strip() for r in rows
        ),
        "transaction_types": dict(Counter(r["Transaction Type"] for r in rows)),
        "recurrence_labels_available": False,
        "notes": [
            "Exclude account number and sort code columns from model inputs.",
            "Identical rows may represent genuine separate transactions; review before deduplication.",
        ],
    }
    (ROOT / "quality_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
