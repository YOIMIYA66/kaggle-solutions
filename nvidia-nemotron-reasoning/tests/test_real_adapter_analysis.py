"""Unit tests for streaming real-adapter safetensors spectral analysis."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from analyze_real_adapter import (  # noqa: E402
    analyze_adapter,
    classify_layer,
    format_report,
    spectral_metrics,
)
from qr_svd_rank_compress import validate_adapter_dir  # noqa: E402


def _write_bf16_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Serialize float32 arrays as IEEE-754 BF16 safetensors without PyTorch."""
    header: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16 = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(bf16)],
        }
        blobs.append(bf16)
        offset += len(bf16)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(blobs)
    )


class TestRealAdapterAnalysis(unittest.TestCase):
    def test_classify_layer_separates_shared_and_routed_moe(self) -> None:
        self.assertEqual(
            classify_layer("base_model.model.backbone.layers.0.mixer.in_proj"),
            ("in_proj", "Mamba-2 SSM"),
        )
        self.assertEqual(
            classify_layer("base_model.model.backbone.layers.2.mixer.experts.7.up_proj"),
            ("up_proj", "MoE MLP"),
        )
        self.assertEqual(
            classify_layer(
                "base_model.model.backbone.layers.2.mixer.shared_experts.up_proj"
            ),
            ("shared.up_proj", "MoE Shared Expert"),
        )
        self.assertEqual(
            classify_layer("base_model.model.lm_head"),
            ("lm_head", "LM Head"),
        )

    def test_bf16_safetensors_matches_dense_svd_and_preflight(self) -> None:
        rng = np.random.default_rng(2026)
        decay_sharp = np.geomspace(1.0, 0.01, 16).astype(np.float32)
        decay_flat = np.geomspace(1.0, 0.5, 16).astype(np.float32)

        a_in = rng.standard_normal((16, 48)).astype(np.float32)
        b_in = (rng.standard_normal((64, 16)) * decay_sharp).astype(np.float32)
        a_up = rng.standard_normal((16, 48)).astype(np.float32)
        b_up = (rng.standard_normal((64, 16)) * decay_flat).astype(np.float32)

        tensors = {
            "base_model.model.backbone.layers.0.mixer.in_proj.lora_A.weight": a_in,
            "base_model.model.backbone.layers.0.mixer.in_proj.lora_B.weight": b_in,
            "base_model.model.backbone.layers.1.mixer.experts.0.up_proj.lora_A.weight": a_up,
            "base_model.model.backbone.layers.1.mixer.experts.0.up_proj.lora_B.weight": b_up,
        }
        cfg = {
            "peft_type": "LORA",
            "r": 16,
            "target_modules": ["in_proj", "up_proj"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_bf16_safetensors(root / "adapter_model.safetensors", tensors)

            ok, errs, meta = validate_adapter_dir(root, max_rank=32)
            self.assertTrue(ok, errs)
            self.assertEqual(meta["pair_count"], 2)
            self.assertEqual(meta["ranks"], [16])

            summary = analyze_adapter(
                root, eval_ranks=(4, 8), label="synthetic-bf16", max_rank=32
            )
            self.assertEqual(summary["adapter_label"], "synthetic-bf16")
            self.assertEqual(summary["pair_count"], 2)
            self.assertEqual(summary["dtype_counts"], {"BF16": 4})
            self.assertTrue(summary["preflight"]["ok"])

            # Verify exact agreement with dense SVD on BF16-quantized weights
            def bf16_roundtrip(x: np.ndarray) -> np.ndarray:
                w = (x.view(np.uint32) >> 16).astype(np.uint32) << 16
                return w.view(np.float32).astype(np.float64)

            dense_in = bf16_roundtrip(b_in) @ bf16_roundtrip(a_in)
            s_ref = np.linalg.svd(dense_in, compute_uv=False)[:16]
            ref_err_8 = float(np.linalg.norm(s_ref[8:]) / np.linalg.norm(s_ref))
            got_err_8 = summary["by_module"]["in_proj"]["by_rank"]["8"]["mean_rel_error"]
            self.assertAlmostEqual(got_err_8, ref_err_8, places=5)

            # Sharp-decay in_proj should have lower effective rank than flat-decay up_proj
            self.assertLess(
                summary["by_module"]["in_proj"]["mean_effective_rank"],
                summary["by_module"]["up_proj"]["mean_effective_rank"],
            )
            rendered = format_report(summary)
            self.assertIn("synthetic-bf16", rendered)
            self.assertIn("in_proj", rendered)

    def test_validate_adapter_dir_rejects_missing_and_zero_spectrum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok, errs, _ = validate_adapter_dir(root)
            self.assertFalse(ok)
            self.assertEqual(len(errs), 2)

            # Zero weights should produce finite zero-error metrics
            cfg = {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"]}
            (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "adapter_model.safetensors").write_bytes(
                save(
                    {
                        "base_model.model.q_proj.lora_A.weight": np.zeros(
                            (4, 16), np.float32
                        ),
                        "base_model.model.q_proj.lora_B.weight": np.zeros(
                            (16, 4), np.float32
                        ),
                    }
                )
            )
            summary = analyze_adapter(root, eval_ranks=(2, 4))
            self.assertEqual(summary["zero_pairs"], 1)
            self.assertEqual(summary["overall"]["mean_effective_rank"], 0.0)
            self.assertEqual(
                spectral_metrics(np.zeros(4), (2,))["by_rank"]["2"]["rel_error"], 0.0
            )


if __name__ == "__main__":
    unittest.main()
