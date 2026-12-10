"""Unit tests for Deep Past Akkadian preprocessing, FIX-1~7 post-processing,
and Geometric-Mean MBR consensus selection.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from akkadian_mbr import (
    GeometricMBRSelector,
    OldAssyrianPostprocessor,
    OptimizedPreprocessor,
)


class TestOptimizedPreprocessor(unittest.TestCase):
    def setUp(self) -> None:
        self.pre = OptimizedPreprocessor()

    def test_diacritics_determinatives_and_kubabbar(self) -> None:
        raw = "szu-ma (d)Asz-szur (ki) 0.5 ma-na KÙ.B. [x] ..."
        got = self.pre.preprocess_one(raw)
        self.assertIn("šu-ma", got)
        self.assertIn("{d}Aš-šur", got)
        self.assertIn("{ki}", got)
        self.assertIn("½ ma-na KÙ.BABBAR", got)
        self.assertIn("<gap>", got)


class TestOldAssyrianPostprocessor(unittest.TestCase):
    def setUp(self) -> None:
        self.post = OldAssyrianPostprocessor(ngram_dedup_max=4)

    def test_fix1_commodity_lookbehind(self) -> None:
        out = self.post.postprocess_one(
            "He paid 10 minas -gold, 2 shekels -tax, and 5 -textiles, not high-gold."
        )
        self.assertIn("10 minas pašallum gold", out)
        self.assertIn("2 shekels šadduātum tax", out)
        self.assertIn("5 kutānum textiles", out)
        # Normal hyphenated word must remain intact
        self.assertIn("high-gold", out)

    def test_fix2_shekel_metrology_arithmetic(self) -> None:
        self.assertEqual(
            self.post.postprocess_one("5/12 shekel of silver"),
            "⅓ shekel 15 grains of silver",
        )
        self.assertEqual(
            self.post.postprocess_one("7/12 shekels of tin"),
            "½ shekel 15 grains of tin",
        )
        self.assertEqual(
            self.post.postprocess_one("5 11/12 shekels"),
            "6 shekels less 15 grains",
        )

    def test_fix3_curly_quotes_normalized_not_deleted(self) -> None:
        out = self.post.postprocess_one("“Thus speaks ‘Puzur-Assur’:”")
        self.assertEqual(out, '"Thus speaks \'Puzur-Assur\':"')

    def test_fix4_slash_alt_preserves_numeric_fractions(self) -> None:
        out = self.post.postprocess_one("Pay silver / payment of 1/2 mina and 3/4 shekel.")
        self.assertNotIn("/ payment", out)
        self.assertIn("1/2 mina", out)
        self.assertIn("3/4 shekel", out)

    def test_fix5_gap_sentinel_dedup_and_parentheses_preserved(self) -> None:
        out = self.post.postprocess_one("⌈From⌉ [PN] <gap> <big_gap> <<stray>> (Kanesh) ...")
        self.assertIn("<gap>", out)
        self.assertNotIn("<gap> <gap>", out)
        self.assertNotIn("⌈", out)
        self.assertNotIn("<<", out)
        self.assertIn("(Kanesh)", out)

    def test_fix6_hacek_unification(self) -> None:
        out = self.post.postprocess_one("Ḫurāṣum and ḫubullum")
        self.assertEqual(out, "Hurāṣum and hubullum")

    def test_fix7_ngram_repetition_collapse_and_roman_months(self) -> None:
        out = self.post.postprocess_one(
            "Send to the city to the city in Month IV in Month IV ."
        )
        self.assertEqual(out, "Send to the city in Month 4.")


class TestGeometricMBRSelector(unittest.TestCase):
    def test_length_filter_drops_extreme_outliers(self) -> None:
        sel = GeometricMBRSelector(length_ratio_filter=3.0)
        pool = [
            "Thus speaks Kanesh to the colony.",
            "Thus speaks Kanesh to the colony of Assur.",
            "Thus speaks Kanesh to our colony.",
            " ".join(["word"] * 45),  # > 3x median word count
        ]
        filtered = sel.length_filter(pool)
        self.assertEqual(len(filtered), 3)

    def test_geometric_mbr_picks_consensus_candidate(self) -> None:
        sel = GeometricMBRSelector()
        pool = [
            "Thus says the colony of Kanesh to our messenger.",
            "Thus says the colony of Kanesh to the messenger.",
            "Thus says the colony of Kanesh to our messenger!",
            "Completely unrelated hallucinated sentence about iron mines.",
        ]
        picked = sel.pick(pool)
        self.assertIn("colony of Kanesh", picked)
        self.assertNotIn("unrelated hallucinated", picked)


if __name__ == "__main__":
    unittest.main()
