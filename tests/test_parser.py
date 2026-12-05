import tempfile
import unittest
from datetime import date
from pathlib import Path

from recurring.analyze import load_csv


class StatementParserTests(unittest.TestCase):
    def test_semicolon_portuguese_headers_and_comma_decimal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.csv"
            path.write_text(
                "Data;Histórico;Valor (R$)\n01/09/2026;SALDO ANTERIOR;3.215,40\n"
                "14/09/2026;VIVO FIBRA;-119,99\n15/10/2026;VIVO FIBRA;-119,99\n",
                encoding="utf-8",
            )
            rows = load_csv(path, None)
            self.assertEqual(rows[0][1:], (date(2026, 9, 14), "VIVO FIBRA", -119.99))
            self.assertEqual(len(rows), 2)

    def test_cp1252_tab_export_with_preamble(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.csv"
            path.write_bytes(
                (
                    "Extrato do cartão\nTitular: EXEMPLO\n\n"
                    "data lançamento\tdescrição\tvalor\n"
                    "04/10/2026\tDeezer Premium\tR$ 22,90\n"
                    "19/11/2026\tDeezer Premium\tR$ 22,90\n"
                ).encode("cp1252")
            )
            rows = load_csv(path, None)
            self.assertEqual(rows[0][1:], (date(2026, 10, 4), "Deezer Premium", 22.90))
            self.assertEqual(rows[1][1], date(2026, 11, 19))


if __name__ == "__main__":
    unittest.main()
