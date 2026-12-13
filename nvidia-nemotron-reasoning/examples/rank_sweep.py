"""Run a fixed, synthetic fused-projection benchmark across ranks 8, 16, and 32.

No pretrained weights or GPU required. Validates every rank against exact dense SVD.
"""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_svd_rank_compress import compress_fused_in_proj_qr_svd  # noqa: E402


def fixture(seed: int = 2026):
    rng = np.random.default_rng(seed)
    decay = np.geomspace(1.0, 0.08, 32)
    return (
        rng.standard_normal((256, 32)) * decay,
        rng.standard_normal((32, 128)),
        rng.standard_normal((256, 32)) * decay,
        rng.standard_normal((32, 128)),
    )


def sweep(repeats: int = 5):
    bg, ag, bx, ax = fixture()
    # Materialize the small dense reference solely to verify Eckart-Young optimality.
    dense = np.vstack((bg @ ag, bx @ ax))
    sigma = np.linalg.svd(dense, compute_uv=False)
    for k in (8, 16, 32):
        times = []
        for i in range(repeats + 1):
            start = perf_counter()
            report = compress_fused_in_proj_qr_svd(bg, ag, bx, ax, k)
            if i:
                times.append((perf_counter() - start) * 1e3)
        recovered = report.lora_b.astype(float) @ report.lora_a.astype(float)
        err = np.linalg.norm(dense - recovered) / np.linalg.norm(dense)
        optimum = np.linalg.norm(sigma[k:]) / np.linalg.norm(sigma)
        np.testing.assert_allclose(err, optimum, atol=1e-6, rtol=1e-6)
        yield dict(
            rank=k,
            l1=report.energy_retained_l1,
            l2=report.energy_retained_l2,
            error=float(err),
            kib=(report.lora_a.nbytes + report.lora_b.nbytes) // 1024,
            ms=median(times),
        )


if __name__ == "__main__":
    print("rank | sum(s) | sum(s²) | rel.error | FP32 KiB | median ms")
    for row in sweep():
        print(
            "{rank:4} | {l1:6.2%} | {l2:7.2%} | {error:.6f}  | {kib:8} | {ms:.3f}".format(
                **row
            )
        )
