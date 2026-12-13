"""Regression and boundary tests for safetensors PEFT preflight and compression."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_svd_rank_compress import (  # noqa: E402
    compress_lora_sum_qr_svd,
    pack_and_verify_adapter,
    validate_peft_adapter_config,
    validate_submission_zip,
)


def weights(a: int = 2, b: int = 2, prefix: str = "model.layers.0.in_proj"):
    return {
        f"{prefix}.lora_A.weight": np.ones((a, 64), np.float32),
        f"{prefix}.lora_B.weight": np.ones((64, b), np.float32),
    }


class TestPreflight(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "submission.zip"
        self.config = {"peft_type": "LORA", "r": 2, "target_modules": ["in_proj"]}

    def check(self, body: bytes, config=None):
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(
                "adapter_config.json",
                json.dumps(self.config if config is None else config),
            )
            archive.writestr("adapter_model.safetensors", body)
        return validate_submission_zip(self.archive)

    def test_malformed_files(self) -> None:
        self.assertFalse(validate_submission_zip(self.archive)[0])
        self.archive.write_bytes(b"invalid zip")
        self.assertFalse(validate_submission_zip(self.archive)[0])
        self.assertFalse(self.check(b"mock-weights")[0])
        self.assertFalse(self.check(save(weights()), [])[0])
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("adapter_config.json", "{")
            z.writestr("adapter_model.safetensors", save(weights()))
        self.assertFalse(validate_submission_zip(self.archive)[0])

    def test_rank_pattern_and_null_pattern(self) -> None:
        ok, errors, meta = self.check(
            save(weights(4, 4)), dict(self.config, rank_pattern={"in_proj": 4})
        )
        self.assertTrue(ok, errors)
        self.assertEqual(meta["ranks"], [4])
        self.assertEqual(meta["pair_count"], 1)

        ok_null, errors_null, _ = self.check(
            save(weights(2, 2)), dict(self.config, rank_pattern=None)
        )
        self.assertTrue(ok_null, errors_null)

    def test_regex_target_modules_with_base_model_prefix(self) -> None:
        prefixed = weights(2, 2, prefix="base_model.model.backbone.layers.0.mixer.in_proj")
        cfg = {
            "peft_type": "LORA",
            "r": 2,
            "target_modules": r"backbone\.layers\.\d+\.mixer\.in_proj",
        }
        ok, errors, _ = self.check(save(prefixed), cfg)
        self.assertTrue(ok, errors)

        starter_cfg = {
            "peft_type": "LORA",
            "r": 2,
            "target_modules": r".*\.(in_proj|out_proj|up_proj|down_proj)$",
        }
        ok2, errors2, _ = self.check(save(prefixed), starter_cfg)
        self.assertTrue(ok2, errors2)

    def test_bad_fields(self) -> None:
        for change in (
            dict(r=True),
            dict(rank_pattern=[]),
            dict(rank_pattern={"in_proj": 0}),
            dict(target_modules=[""]),
            dict(target_modules="("),
        ):
            with self.subTest(change=change):
                self.assertTrue(
                    validate_peft_adapter_config(dict(self.config, **change))
                )

    def test_mismatched_and_excessive_rank(self) -> None:
        for a, b in [(2, 3), (3, 3), (64, 64)]:
            with self.subTest(a=a, b=b):
                self.assertFalse(self.check(save(weights(a, b)))[0])

    def test_missing_partner_and_wrong_target(self) -> None:
        w = weights()
        w.popitem()
        self.assertFalse(self.check(save(w))[0])
        self.assertFalse(
            self.check(save(weights()), dict(self.config, target_modules=["out_proj"]))[
                0
            ]
        )
        self.assertFalse(self.check(save({"unrelated": np.ones((2, 3))}))[0])

    def test_shapes(self) -> None:
        for shape in [(2,), (2, 2, 3), (2, 0)]:
            data = weights()
            data[next(iter(data))] = np.ones(shape, np.float32)
            self.assertFalse(self.check(save(data))[0])

    def test_pack_creates_parent_and_preserves_previous_file_on_failure(self) -> None:
        (self.root / "adapter_config.json").write_text(
            json.dumps(self.config), encoding="utf-8"
        )
        (self.root / "notes.txt").write_text("local notes", encoding="utf-8")
        model = self.root / "adapter_model.safetensors"
        model.write_bytes(save(weights()))
        nested_out = self.root / "nested" / "submission.zip"
        meta = pack_and_verify_adapter(self.root, nested_out)
        self.assertEqual(
            sorted(meta["files"]), ["adapter_config.json", "adapter_model.safetensors"]
        )
        before = nested_out.read_bytes()
        model.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            pack_and_verify_adapter(self.root, nested_out)
        self.assertEqual(nested_out.read_bytes(), before)

    def test_empty_and_invalid_factors(self) -> None:
        for bad in [
            np.empty((0, 1)),
            np.array([[np.nan]]),
            np.array([1]),
            np.array([[1j]]),
        ]:
            with self.assertRaises(ValueError):
                compress_lora_sum_qr_svd([(bad, np.ones((1, 2)))])
        with self.assertRaises(ValueError):
            compress_lora_sum_qr_svd([(np.eye(2), np.eye(2))], target_rank=True)

    def test_zero_and_rank_deficient(self) -> None:
        report = compress_lora_sum_qr_svd([(np.zeros((2, 3)), np.ones((3, 4)))])
        self.assertEqual(report.relative_frobenius_error, 0)
        self.assertEqual(report.energy_retained_l2, 1)
        self.assertEqual(report.target_rank, 2)


if __name__ == "__main__":
    unittest.main()
