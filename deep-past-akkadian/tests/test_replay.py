"""Tests for GeometricMBRSelector zero_policy, quote/gap boundaries, replay CLI, and CSV I/O."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from akkadian_mbr import GeometricMBRSelector, OldAssyrianPostprocessor  # noqa: E402
from inference import plan, translate  # noqa: E402

HAS_METRICS = find_spec("sacrebleu") is not None
if HAS_METRICS:
    from replay import read_pools, replay


class TestSelector(unittest.TestCase):
    def test_zero_policy(self) -> None:
        metrics = dict(bleu_fn=lambda a, b: 0, chrf_fn=lambda a, b: 40)
        self.assertEqual(GeometricMBRSelector(**metrics).pairwise_utility("a", "b"), 20)
        self.assertEqual(
            GeometricMBRSelector(**metrics, zero_policy="strict").pairwise_utility(
                "a", "b"
            ),
            0,
        )

    def test_directed_scores_and_ties(self) -> None:
        sel = GeometricMBRSelector(
            bleu_fn=lambda a, b: 100 if a == "b" else 25, chrf_fn=lambda a, b: 100
        )
        report = sel.select(["a", "b", None, " b ", ""])
        self.assertEqual(report.scores, (50, 100))
        self.assertEqual(report.winner, "b")
        self.assertEqual(sel.pick(["c", "d"]), "c")
        self.assertEqual(sel.pick([]), "")
        self.assertEqual(sel.pick(["a", "a"]), "a")

    def test_limits(self) -> None:
        for args in (
            dict(bleu_fn=lambda a, b: 1),
            dict(zero_policy="typo"),
            dict(length_ratio_filter=0),
            dict(length_ratio_filter=True),
            dict(pool_cap=-1),
            dict(chrf_tiebreaker_w=2),
            dict(chrf_tiebreaker_w=True),
        ):
            with self.assertRaises(ValueError):
                GeometricMBRSelector(**args)

    def test_gap_and_quote_boundaries(self) -> None:
        post = OldAssyrianPostprocessor()
        cases = [
            ("“Thus speaks PN”", '"Thus speaks <gap>"'),
            ("“PN speaks”", '"<gap> speaks"'),
            ('He said PN "hello"', 'He said <gap> "hello"'),
            ('He said PN PN "hello"', 'He said <gap> "hello"'),
            ('He said [PN] [PN] "hello"', 'He said <gap> "hello"'),
            ('He said [PN][PN] "hello"', 'He said <gap> "hello"'),
            ("“Thus speaks PN PN”", '"Thus speaks <gap>"'),
            ("“PN PN speaks”", '"<gap> speaks"'),
            ('He said "hello" PN', 'He said "hello" <gap>'),
            ("word[PN]word", "word <gap> word"),
            ("word[PN][PN]word", "word <gap> word"),
            ("([PN])", "(<gap>)"),
            ("[PN][PN]", "<gap>"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(post.postprocess_one(raw), expected)
        self.assertEqual(OldAssyrianPostprocessor(0).postprocess_one("he he"), "he he")

    def test_candidate_plan(self) -> None:
        self.assertEqual(len(plan()), 6)
        self.assertEqual(sum(n for _, n in plan()), 14)
        self.assertEqual(sum(n for _, n in plan(5)), 15)


@unittest.skipUnless(HAS_METRICS, "requires SacreBLEU")
class TestReplay(unittest.TestCase):
    def test_documented_result(self) -> None:
        summary, rows = replay(read_pools(ROOT / "examples" / "pools.jsonl"))
        self.assertEqual(summary["changed"], 1)
        self.assertEqual(
            rows[0]["winners"], {"strict": "five shekels", "v6.3": "five minas"}
        )
        self.assertAlmostEqual(rows[0]["scores"]["strict"][0], 16.0618, places=3)
        self.assertAlmostEqual(rows[0]["scores"]["v6.3"][0], 24.2126, places=3)
        self.assertNotIn("corpus", summary)

    def test_corpus_and_beam_filter(self) -> None:
        text = "Our silver is due now."
        row = dict(
            id="0",
            candidates=[text, "alt"],
            reference=text,
            sources=[dict(kind="beam", index=1), dict(kind="beam", index=5)],
        )
        result, rows = replay([row], beam_limit=4)
        self.assertAlmostEqual(result["corpus"]["strict"]["geometric_mean"], 100)
        self.assertEqual(rows[0]["kept"], [text])

    def test_invalid_pools(self) -> None:
        with self.assertRaises(ValueError):
            replay([])
        with self.assertRaises(ValueError):
            replay([dict(id="0", candidates=["  "])])
        with self.assertRaises(ValueError):
            replay(
                [
                    dict(id="0", candidates=["a"]),
                    dict(id="1", candidates=["b"], reference="b"),
                ]
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repeat.jsonl"
            path.write_text(
                (json.dumps(dict(id=1, candidates=["a"])) + "\n") * 2, encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                list(read_pools(path))

    def test_csv_and_cache_roundtrip(self) -> None:
        def fake(path, rows, **kwargs):
            for r in reversed(rows):
                yield dict(
                    id=r["id"],
                    candidates=[r["transliteration"]],
                    sources=[dict(kind="beam", index=1)],
                )

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.csv"
            src.write_text(
                "id,transliteration\n02,Month X\n1,10.5 shekels\n", encoding="utf-8"
            )
            out = translate(src, ["A", "B"], tmp, generator=fake, save_pools=True)
            with out.open(encoding="utf-8") as stream:
                self.assertEqual(
                    list(csv.reader(stream)),
                    [["id", "translation"], ["02", "Month 10"], ["1", "10.5 shekels"]],
                )
            _, rows = replay(read_pools(Path(tmp) / "candidates.jsonl"))
            self.assertEqual(
                [r["winners"]["v6.3"] for r in rows], ["Month 10", "10.5 shekels"]
            )
            with self.assertRaises(ValueError):
                translate(src, ["bad"], tmp, generator=lambda *a, **kw: [])


if __name__ == "__main__":
    unittest.main()
