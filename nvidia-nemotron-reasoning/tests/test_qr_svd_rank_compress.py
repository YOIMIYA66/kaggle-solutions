"""Unit tests for Thin-QR + SVD Rank-32 LoRA compression and submission.zip validation."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from safetensors.numpy import save

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from qr_svd_rank_compress import (
    compress_fused_in_proj_qr_svd,
    compress_lora_sum_qr_svd,
    validate_peft_adapter_config,
    validate_submission_zip,
)


class TestQRSVDRankCompress(unittest.TestCase):
    def test_exact_eckart_young_optimality_vs_dense_svd(self) -> None:
        rng = np.random.default_rng(42)
        d_out, d_in, r_branch = 192, 128, 32
        b1 = rng.standard_normal((d_out, r_branch))
        a1 = rng.standard_normal((r_branch, d_in))
        b2 = rng.standard_normal((d_out, r_branch))
        a2 = rng.standard_normal((r_branch, d_in))

        report = compress_lora_sum_qr_svd([(b1, a1), (b2, a2)], target_rank=32)
        self.assertEqual(report.lora_b.shape, (d_out, 32))
        self.assertEqual(report.lora_a.shape, (32, d_in))
        self.assertEqual(report.input_rank, 64)
        self.assertEqual(report.target_rank, 32)

        # Compare against dense reference SVD (ground truth Eckart-Young optimum)
        dense = b1 @ a1 + b2 @ a2
        u, s, vt = np.linalg.svd(dense, full_matrices=False)
        dense_opt = (u[:, :32] * s[:32]) @ vt[:32, :]
        approx = report.lora_b.astype(np.float64) @ report.lora_a.astype(np.float64)

        self.assertLess(
            np.linalg.norm(approx - dense_opt, "fro") / np.linalg.norm(dense, "fro"),
            1e-5,
        )
        self.assertGreater(report.energy_retained_l1, 0.5)
        self.assertLessEqual(report.energy_retained_l1, 1.0)

    def test_fused_mamba_in_proj_matches_block_stacked_matrix(self) -> None:
        rng = np.random.default_rng(7)
        d_gate, d_x, d_in, r = 96, 80, 64, 32
        # Give decaying spectrum typical of real trained LoRA weights
        decay = np.geomspace(1.0, 0.05, r)
        b_gate = rng.standard_normal((d_gate, r)) * decay
        a_gate = rng.standard_normal((r, d_in))
        b_x = rng.standard_normal((d_x, r)) * decay
        a_x = rng.standard_normal((r, d_in))

        report = compress_fused_in_proj_qr_svd(b_gate, a_gate, b_x, a_x, target_rank=32)
        self.assertEqual(report.lora_b.shape, (d_gate + d_x, 32))
        self.assertEqual(report.lora_a.shape, (32, d_in))
        # Decaying spectrum should retain > 80% singular value mass
        self.assertGreater(report.energy_retained_l1, 0.80)

        dense_stacked = np.vstack([b_gate @ a_gate, b_x @ a_x])
        approx = report.lora_b.astype(np.float64) @ report.lora_a.astype(np.float64)
        rel_err = np.linalg.norm(dense_stacked - approx, "fro") / np.linalg.norm(
            dense_stacked, "fro"
        )
        self.assertAlmostEqual(rel_err, report.relative_frobenius_error, places=4)

    def test_lossless_when_combined_rank_within_budget(self) -> None:
        rng = np.random.default_rng(123)
        b1 = rng.standard_normal((64, 16))
        a1 = rng.standard_normal((16, 48))
        b2 = rng.standard_normal((64, 16))
        a2 = rng.standard_normal((16, 48))
        report = compress_lora_sum_qr_svd([(b1, a1), (b2, a2)], target_rank=32)
        self.assertAlmostEqual(report.energy_retained_l1, 1.0, places=6)
        self.assertLess(report.relative_frobenius_error, 1e-6)


class TestSubmissionValidator(unittest.TestCase):
    def test_valid_and_invalid_peft_configs(self) -> None:
        good_cfg = {
            "peft_type": "LORA",
            "r": 32,
            "lora_alpha": 32,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj",
                "out_proj",
                "up_proj",
                "down_proj",
                "lm_head",
            ],
            "rank_pattern": {"in_proj": 32},
        }
        self.assertEqual(validate_peft_adapter_config(good_cfg, max_rank=32), [])

        bad_cfg = dict(good_cfg, rank_pattern={"in_proj": 64})
        errs = validate_peft_adapter_config(bad_cfg, max_rank=32)
        self.assertTrue(any("in_proj" in e for e in errs))

    def test_validate_submission_zip_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zpath = pathlib.Path(tmp) / "submission.zip"
            cfg = {
                "peft_type": "LORA",
                "r": 32,
                "lora_alpha": 32,
                "target_modules": ["in_proj", "out_proj", "up_proj", "down_proj"],
                "rank_pattern": {"in_proj": 32},
            }
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("adapter_config.json", json.dumps(cfg))
                zf.writestr(
                    "adapter_model.safetensors",
                    save(
                        {
                            "base_model.model.in_proj.lora_A.weight": np.ones(
                                (32, 48), np.float32
                            ),
                            "base_model.model.in_proj.lora_B.weight": np.ones(
                                (64, 32), np.float32
                            ),
                        }
                    ),
                )

            ok, errs, summary = validate_submission_zip(zpath, max_rank=32)
            self.assertTrue(ok)
            self.assertEqual(errs, [])
            self.assertIn("adapter_config.json", summary["files"])


if __name__ == "__main__":
    unittest.main()
