"""Regression tests for numeric decimals, fractions, units, and Roman months."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from akkadian_mbr import OldAssyrianPostprocessor, OptimizedPreprocessor


class TestNumericContext(unittest.TestCase):
    def setUp(self) -> None:
        self.post = OldAssyrianPostprocessor().postprocess_one

    def test_whole_decimals(self) -> None:
        for fn in (OptimizedPreprocessor().preprocess_one, self.post):
            for raw, expected in [
                ("10.5 shekels", "10.5 shekels"),
                ("0.5000", "½"),
                ("0.555", "0.555"),
                ("0.3333", "⅓"),
                ("0.33333", "0.33333"),
                ("0.5 mina.", "½ mina."),
                ("Pay 0.25.", "Pay ¼."),
                ("1.0.5", "1.0.5"),
                ("0.5.1", "0.5.1"),
            ]:
                with self.subTest(fn=fn.__name__, raw=raw):
                    self.assertEqual(fn(raw), expected)

    def test_preserve_unknown_fractions_and_units(self) -> None:
        for raw in (
            "11/12 shekel",
            "2 11/12 shekels",
            "0 1/12 shekels",
            "15/12 shekels",
            "1/120 shekel",
            "1/12 mina",
            "1/12",
            "17/12 shekels",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.post(raw), raw)

    def test_explicit_and_mixed_shekels(self) -> None:
        cases = [
            ("1/12 shekels", "15 grains"),
            ("1 / 12 (shekel)", "15 grains"),
            ("1/12 shekel", "15 grains"),
            ("1/12 (shekels)", "15 grains"),
            ("1 1/12 shekels", "1 shekel 15 grains"),
            ("1 1/12 shekel", "1 shekel 15 grains"),
            ("2 1/12 shekels", "2 shekels 15 grains"),
            ("10 1/12 shekels", "10 shekels 15 grains"),
            ("2 5/12 shekels", "2 ⅓ shekels 15 grains"),
            ("2 7/12 shekels", "2 ½ shekels 15 grains"),
            ("5 11/12 shekels", "6 shekels less 15 grains"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(self.post(raw), expected)

    def test_roman_months_and_gap(self) -> None:
        for i, month in enumerate("I II III IV V VI VII VIII IX X XI XII".split(), 1):
            with self.subTest(month=month):
                self.assertEqual(self.post(f"Month {month}"), f"Month {i}")
        self.assertEqual(self.post("Month X and x"), "Month 10 and <gap>")


if __name__ == "__main__":
    unittest.main()
