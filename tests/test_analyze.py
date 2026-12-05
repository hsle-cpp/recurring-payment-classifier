import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pymupdf

from recurring.analyze import analyze, load_csv


class AnalyzeTests(unittest.TestCase):
    def test_identical_same_day_charges_survive_overlapping_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("first.csv", "overlap.csv"):
                path = Path(folder) / name
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerows(
                        [
                            ["date", "description", "amount"],
                            ["2026-01-05", "Stream Box", "-14.99"],
                            ["2026-02-05", "Stream Box", "-14.99"],
                            ["2026-03-05", "Stream Box", "-14.99"],
                            ["2026-03-06", "Coffee Shop", "-5.00"],
                            ["2026-03-06", "Coffee Shop", "-5.00"],
                        ]
                    )
                paths.append(path)
            single = analyze(paths[0])
            combined = analyze(paths)
            self.assertEqual(single["expense_count"], 5)
            self.assertEqual(combined["expense_count"], 5)
            self.assertEqual(
                single["recurring_payments"], combined["recurring_payments"]
            )

    def test_longer_history_reports_expenses_outside_scored_window(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "five-months.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["date", "description", "amount"])
                for month in (1, 2, 3, 4, 5):
                    writer.writerow([f"2026-{month:02d}-05", "Stream Box", "-14.99"])
            result = analyze(path)
            self.assertEqual(result["months_by_account"], {"statement": 5})
            self.assertEqual(result["history_span_days_by_account"], {"statement": 121})
            self.assertEqual(
                result["older_expenses_outside_window_by_account"], {"statement": 1}
            )

    def test_multiple_monthly_files_for_one_account(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for month in (1, 2, 3):
                path = Path(folder) / f"month-{month}.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerows(
                        [
                            ["date", "description", "amount", "account_id"],
                            [
                                f"2026-{month:02d}-05",
                                "Stream Box",
                                "-14.99",
                                "checking",
                            ],
                        ]
                    )
                paths.append(path)
            result = analyze(paths)
            self.assertEqual(result["months_by_account"], {"checking": 3})
            self.assertEqual(result["expense_count"], 3)
            self.assertEqual(result["recurring_payments"][0]["merchant"], "stream box")

    def test_months_from_different_accounts_do_not_combine(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "accounts.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount", "account_id"],
                        ["2026-01-05", "Stream Box", "-14.99", "checking"],
                        ["2026-02-05", "Stream Box", "-14.99", "savings"],
                        ["2026-03-05", "Stream Box", "-14.99", "credit"],
                    ]
                )
            with self.assertRaisesRegex(ValueError, "per account"):
                analyze(path)

    def test_nonpayment_debits_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fees.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["date", "description", "amount"])
                for month in (1, 2, 3):
                    writer.writerow([f"2026-{month:02d}-05", "OVERDRAFT FEE", "-35.00"])
                    writer.writerow([f"2026-{month:02d}-06", "Stream Box", "-14.99"])
            result = analyze(path)
            self.assertEqual(result["expense_count"], 3)
            self.assertEqual(
                {item["merchant"] for item in result["recurring_payments"]},
                {"stream box"},
            )

    def test_single_annual_charge_is_marked_insufficient(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sparse.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-01-05", "Annual Cover", "-120"],
                        ["2026-02-05", "Groceries", "-80"],
                        ["2026-03-05", "Bus Ticket", "-12"],
                    ]
                )
            result = analyze(path)
            self.assertEqual(result["recurring_payments"], [])
            self.assertEqual(
                result["insufficient_evidence"]["single_observation_groups"], 3
            )

    def test_dash_day_first_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank-b.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["Txn Date", "Narration", "Withdrawal Amt", "Deposit Amt"],
                        ["14-01-2026", "Stream Box", "14.99", ""],
                        ["14-02-2026", "Stream Box", "14.99", ""],
                        ["14-03-2026", "Stream Box", "14.99", ""],
                    ]
                )
            result = analyze(path)
            self.assertEqual(result["months"], 3)
            self.assertIn(
                "stream box",
                {item["merchant"] for item in result["recurring_payments"]},
            )

    def test_two_irregular_charges_need_more_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "irregular.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-01-05", "Payroll Service", "-120"],
                        ["2026-02-28", "Payroll Service", "-120"],
                        ["2026-03-05", "Groceries", "-80"],
                    ]
                )
            result = analyze(path)
            self.assertEqual(result["recurring_payments"], [])
            self.assertEqual(
                result["insufficient_evidence"]["irregular_two_observation_groups"], 1
            )

    def test_timestamped_preamble_csv_with_duplicate_direction_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank-c.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["", "Account No.", "TEST-ACCOUNT-001"])
                writer.writerow(["", "Period", "From 01/01/2026 To 29/03/2026"])
                writer.writerow([])
                writer.writerow(
                    [
                        "Transaction Date",
                        "Description",
                        "Amount",
                        "Dr / Cr",
                        "Balance",
                        "Dr / Cr",
                    ]
                )
                for day, month in ((5, 1), (6, 2), (7, 3)):
                    writer.writerow(
                        [
                            f"{day:02d}-{month:02d}-2026 09:05:40",
                            "Stream Box",
                            "14.99",
                            "DR",
                            "100.00",
                            "CR",
                        ]
                    )
                writer.writerow(
                    ["08-03-2026 10:00:00", "Salary", "500.00", "CR", "600.00", "DR"]
                )
            self.assertEqual(load_csv(path, None)[0][1], date(2026, 1, 5))
            result = analyze(path)
            self.assertEqual(result["months_by_account"], {"TEST-ACCOUNT-001": 3})
            self.assertEqual(result["expense_count"], 3)
            self.assertEqual(result["recurring_payments"][0]["merchant"], "stream box")

    def test_three_month_csv_returns_recurring_payments(self):
        result = analyze(Path("prototype/sample_statement.csv"))
        self.assertEqual(result["months"], 3)
        self.assertIn(
            "stream box", {item["merchant"] for item in result["recurring_payments"]}
        )
        self.assertTrue(
            all(0 <= item["confidence"] <= 1 for item in result["recurring_payments"])
        )
        self.assertNotIn("candidate_scores", result)
        diagnostic = analyze(
            Path("prototype/sample_statement.csv"), include_candidates=True
        )
        scores = {
            (item["account"], item["merchant"]): item["confidence"]
            for item in diagnostic["candidate_scores"]
        }
        for item in diagnostic["recurring_payments"]:
            self.assertEqual(
                item["confidence"], round(scores[item["account"], item["merchant"]], 3)
            )

    def test_text_pdf_rows_are_analyzed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "statement.pdf"
            document = pymupdf.open()
            page = document.new_page()
            text = "2026-01-05 Stream Box 14.99\n2026-02-05 Stream Box 14.99\n2026-03-05 Stream Box 14.99"
            page.insert_text((72, 72), text)
            document.save(path)
            document.close()
            result = analyze(path)
            self.assertEqual(result["months"], 3)
            self.assertEqual(result["expense_count"], 3)
            self.assertIn(
                "stream box",
                {item["merchant"] for item in result["recurring_payments"]},
            )

    def test_short_statement_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "short.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-01-05", "Rent", "100"],
                        ["2026-02-05", "Rent", "100"],
                    ]
                )
            with self.assertRaisesRegex(ValueError, "three calendar months"):
                analyze(path)

    def test_mixed_sign_requires_direction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-01-05", "Rent", "-100"],
                        ["2026-02-05", "Salary", "500"],
                        ["2026-03-05", "Rent", "-100"],
                    ]
                )
            with self.assertRaisesRegex(ValueError, "Mixed-sign"):
                analyze(path)
            self.assertEqual(analyze(path, expense_sign="negative")["expense_count"], 2)

    def test_debit_credit_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["Posted Date", "Transaction Description", "Debit", "Credit"],
                        ["2026-01-05", "Stream Box", "14.99", ""],
                        ["2026-02-05", "Stream Box", "14.99", ""],
                        ["2026-03-05", "Stream Box", "14.99", ""],
                        ["2026-03-06", "Payroll", "", "1000"],
                    ]
                )
            result = analyze(path)
            self.assertEqual(result["expense_count"], 3)
            self.assertIn(
                "stream box",
                {item["merchant"] for item in result["recurring_payments"]},
            )

    def test_descriptor_suffix_alias_keeps_monthly_cadence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aliases.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-03-05", "NETFLIX.COM", "15.99"],
                        ["2026-04-03", "NETFLIX *MEMBERSHIP", "15.99"],
                        ["2026-05-07", "NETFLIX.COM", "15.99"],
                        ["2026-06-06", "Netflix.com", "15.99"],
                    ]
                )
            result = analyze(path)
            match = next(
                item
                for item in result["recurring_payments"]
                if item["merchant"] == "netflix"
            )
            self.assertEqual(match["count"], 4)
            self.assertEqual(match["cadence"], "monthly")

    def test_nonfinite_amount_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-01-05", "Rent", "100"],
                        ["2026-02-05", "Rent", "nan"],
                        ["2026-03-05", "Rent", "100"],
                    ]
                )
            with self.assertRaisesRegex(ValueError, "finite"):
                analyze(path)

    def test_introductory_price_followed_by_monthly_charges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ["date", "description", "amount"],
                        ["2026-06-28", "Audible*VWLSOMLR8", "0.99"],
                        ["2026-07-28", "Audible*I0IKL3C9B", "14.95"],
                        ["2026-08-28", "Audible*W88LF7VT0", "14.95"],
                        ["2026-09-28", "Audible*B68CMP9IF", "14.95"],
                    ]
                )
            result = analyze(path)
            match = next(
                item
                for item in result["recurring_payments"]
                if item["merchant"] == "audible"
            )
            self.assertEqual(match["count"], 4)
            self.assertEqual(match["cadence"], "monthly")


if __name__ == "__main__":
    unittest.main()
