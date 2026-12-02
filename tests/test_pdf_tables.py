import tempfile
import unittest
from datetime import date
from pathlib import Path

import pymupdf

from recurring.analyze import analyze, load_pdf


class PdfTableTests(unittest.TestCase):
    def test_separate_deposit_and_withdrawal_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.pdf"
            document = pymupdf.open()
            page = document.new_page()
            for x, label in ((50, "DATE"), (130, "DESCRIPTION"), (350, "DEPOSIT"),
                             (430, "WITHDRAWAL"), (520, "BALANCE")):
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
            result = analyze(path, expense_sign="negative")
            self.assertEqual(result["months"], 3)
            self.assertIn("stream box", {item["merchant"] for item in result["recurring_payments"]})


if __name__ == "__main__":
    unittest.main()
