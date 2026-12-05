import tempfile
import unittest
from datetime import date
from pathlib import Path

import pymupdf

from recurring.analyze import analyze, load_pdf


class PdfTableTests(unittest.TestCase):
    def test_unsupported_transaction_page_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed-layout.pdf"
            document = pymupdf.open()
            page = document.new_page()
            for x, label in (
                (50, "DATE"),
                (130, "DESCRIPTION"),
                (350, "DEBIT"),
                (430, "CREDIT"),
                (520, "BALANCE"),
            ):
                page.insert_text((x, 80), label)
            page.insert_text((50, 110), "14/01/2026")
            page.insert_text((130, 110), "STREAM BOX")
            page.insert_text((350, 110), "14.99")
            page.insert_text((520, 110), "1000.00")
            page = document.new_page()
            page.insert_text((50, 80), "14/02/2026")
            page.insert_text((130, 80), "OTHER LAYOUT")
            page.insert_text((350, 80), "14.99")
            page.insert_text((50, 120), "14/03/2026")
            page.insert_text((130, 120), "OTHER LAYOUT")
            page.insert_text((350, 120), "14.99")
            document.save(path)
            document.close()
            with self.assertRaisesRegex(ValueError, "PDF page 2"):
                load_pdf(path, "%d/%m/%Y")

    def test_debit_credit_table_with_slash_dates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "debit-credit.pdf"
            document = pymupdf.open()
            page = document.new_page()
            for x, label in (
                (50, "DATE"),
                (130, "DESCRIPTION"),
                (350, "DEBIT"),
                (430, "CREDIT"),
                (520, "BALANCE"),
            ):
                page.insert_text((x, 80), label)
            for y, day, description, debit in (
                (110, "14/01/2026", "STREAM BOX", True),
                (150, "14/02/2026", "STREAM BOX", True),
                (190, "14/03/2026", "STREAM BOX", True),
                (230, "15/03/2026", "SALARY", False),
            ):
                page.insert_text((50, y), day)
                page.insert_text((130, y), description)
                page.insert_text(
                    (350 if debit else 430, y), "14.99" if debit else "500.00"
                )
                page.insert_text((520, y), "1000.00")
            document.save(path)
            document.close()
            rows = load_pdf(path, None)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0][1:], (date(2026, 1, 14), "STREAM BOX", -14.99))
            self.assertEqual(rows[-1][3], 500.0)
            result = analyze(path)
            self.assertEqual(result["months"], 3)
            self.assertIn(
                "stream box",
                {item["merchant"] for item in result["recurring_payments"]},
            )

    def test_separate_deposit_and_withdrawal_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.pdf"
            document = pymupdf.open()
            page = document.new_page()
            for x, label in (
                (50, "DATE"),
                (130, "DESCRIPTION"),
                (350, "DEPOSIT"),
                (430, "WITHDRAWAL"),
                (520, "BALANCE"),
            ):
                page.insert_text((x, 80), label)
            transactions = [
                (110, "03-01-2026", "STREAM BOX", 14.99, False),
                (150, "03-02-2026", "STREAM BOX", 14.99, False),
                (190, "03-03-2026", "STREAM BOX", 14.99, False),
                (230, "04-03-2026", "SALARY", 500.00, True),
            ]
            for y, day, description, amount, deposit in transactions:
                page.insert_text((50, y), day)
                page.insert_text((130, y), description)
                page.insert_text((350 if deposit else 430, y), f"{amount:.2f}")
                page.insert_text((520, y), "1000.00")
            document.save(path)
            document.close()
            rows = load_pdf(path, None)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0][1:], (date(2026, 1, 3), "STREAM BOX", -14.99))
            self.assertEqual(rows[-1][1:], (date(2026, 3, 4), "SALARY", 500.0))
            result = analyze(path)
            self.assertEqual(result["months"], 3)
            self.assertIn(
                "stream box",
                {item["merchant"] for item in result["recurring_payments"]},
            )


if __name__ == "__main__":
    unittest.main()
