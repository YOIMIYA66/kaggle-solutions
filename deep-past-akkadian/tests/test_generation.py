"""Check per-sample candidate slicing with a deterministic model stand-in."""

from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import generate_batches  # noqa: E402


class TestGeneration(unittest.TestCase):
    def batch(self, count: int, truncate: bool = False):
        encoder = MagicMock()
        model = MagicMock()
        encoded = encoder.return_value.to.return_value
        encoded.attention_mask.sum.return_value.float.return_value.median.return_value.item.return_value = 50
        encoder.batch_decode.side_effect = lambda outputs, **kw: outputs
        calls = []

        def generate(**kw):
            calls.append(kw)
            items = [
                f"{name}-{idx}"
                for name in ("short", "long")
                for idx in range(kw["num_return_sequences"])
            ]
            return items[:-1] if truncate else items

        model.generate.side_effect = generate
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = encoder
        transformers.AutoModelForSeq2SeqLM.from_pretrained.return_value.to.return_value.eval.return_value = model
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_bf16_supported=lambda: False),
            bfloat16=None,
            autocast=lambda *a, **kw: nullcontext(),
            inference_mode=nullcontext,
        )
        rows = [
            dict(id="long", transliteration="a long text"),
            dict(id="short", transliteration="a"),
        ]
        with patch.dict(sys.modules, transformers=transformers, torch=torch):
            records = list(generate_batches("fixture", rows, beam_count=count))
        return records, calls

    def test_short_beams_and_sampling(self) -> None:
        for n, width in ((4, 4), (5, 8)):
            rows, calls = self.batch(n)
            self.assertEqual(len(calls), 6)
            self.assertEqual(calls[0]["num_beams"], width)
            self.assertEqual(
                [c["temperature"] for c in calls[1:]], [0.5, 0.65, 0.8, 1.0, 1.2]
            )
            self.assertEqual([r["id"] for r in rows], ["short", "long"])
            for r in rows:
                self.assertEqual(len(r["sources"]), n + 10)
                self.assertEqual(len(r["candidates"]), n + 10)
                self.assertTrue(all(x.startswith(r["id"]) for x in r["candidates"]))
                self.assertEqual(r["sources"][n - 1]["index"], n)
                self.assertEqual(r["sources"][n]["kind"], "sample")

    def test_fail_partial_generation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "number of sequences"):
            self.batch(4, truncate=True)


if __name__ == "__main__":
    unittest.main()
