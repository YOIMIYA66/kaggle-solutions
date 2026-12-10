"""Thin-QR + SVD rank-r LoRA compression and Kaggle submission.zip validator
for NVIDIA Nemotron Model Reasoning Challenge (strict rank <= 32).

Given a sum or vertical block-stack of LoRA adapters (e.g., fused Mamba-2
``in_proj = [gate_proj; x_proj]`` where each branch has rank 32, yielding
combined rank 64), computes the exact Eckart-Young-Mirsky optimal Frobenius
rank-r approximation in O((d_out + d_in) * r^2) time without ever materializing
the dense (d_out x d_in) matrix.
"""

from __future__ import annotations

import json
import pathlib
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CompressionReport:
    """Result of rank-r Thin-QR + SVD LoRA compression."""

    lora_b: np.ndarray  # shape: (d_out, r_out)
    lora_a: np.ndarray  # shape: (r_out, d_in)
    input_rank: int
    target_rank: int
    singular_values: np.ndarray
    energy_retained_l1: float  # sum(s[:r]) / sum(s)
    energy_retained_l2: float  # sum(s[:r]^2) / sum(s^2)
    relative_frobenius_error: float


def compress_lora_sum_qr_svd(
    factors: Sequence[Tuple[np.ndarray, np.ndarray]],
    target_rank: int = 32,
) -> CompressionReport:
    """Compress sum_k (B_k @ A_k) into a single (B', A') pair with rank <= target_rank.

    Args:
        factors: Sequence of ``(B_k, A_k)`` arrays where ``B_k`` has shape
            ``(d_out, r_k)`` and ``A_k`` has shape ``(r_k, d_in)``.
        target_rank: Maximum allowed LoRA rank (32 for Kaggle Nemotron).

    Returns:
        ``CompressionReport`` containing balanced factors ``(B', A')`` and exact
        singular-value energy retention statistics.
    """
    if not factors:
        raise ValueError("factors must contain at least one (B, A) pair")
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    d_out = factors[0][0].shape[0]
    d_in = factors[0][1].shape[1]
    b_list: List[np.ndarray] = []
    a_list: List[np.ndarray] = []

    for idx, (b, a) in enumerate(factors):
        b64 = np.asarray(b, dtype=np.float64)
        a64 = np.asarray(a, dtype=np.float64)
        if b64.ndim != 2 or a64.ndim != 2:
            raise ValueError(f"factor {idx} must be 2D matrices")
        if b64.shape[0] != d_out or a64.shape[1] != d_in or b64.shape[1] != a64.shape[0]:
            raise ValueError(
                f"factor {idx} shape mismatch: B={b64.shape}, A={a64.shape}, "
                f"expected ({d_out}, r) and (r, {d_in})"
            )
        b_list.append(b64)
        a_list.append(a64)

    # Concatenate into B_cat (d_out, R_total) and A_cat (R_total, d_in)
    b_cat = np.concatenate(b_list, axis=1)
    a_cat = np.concatenate(a_list, axis=0)
    r_total = b_cat.shape[1]

    # Step 1: Thin QR on B_cat and A_cat^T (avoids dense d_out x d_in matrix)
    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")

    # Step 2: Tiny SVD on core matrix M = R_B @ R_A^T
    core = r_b @ r_a.T
    u, s, vt = np.linalg.svd(core, full_matrices=False)

    k = min(target_rank, len(s))
    s_keep = s[:k]
    s_drop = s[k:]
    sqrt_s = np.sqrt(np.maximum(s_keep, 0.0))

    # Balanced factorization: B' = Q_B @ U[:, :k] @ diag(sqrt(s)), A' = diag(sqrt(s)) @ Vt[:k, :] @ Q_A^T
    b_new = (q_b @ u[:, :k]) * sqrt_s[np.newaxis, :]
    a_new = sqrt_s[:, np.newaxis] * (vt[:k, :] @ q_a.T)

    l1_total = float(np.sum(s))
    l2_total = float(np.sum(s * s))
    l1_keep = float(np.sum(s_keep))
    l2_keep = float(np.sum(s_keep * s_keep))
    l2_drop = float(np.sum(s_drop * s_drop))

    energy_l1 = (l1_keep / l1_total) if l1_total > 0.0 else 1.0
    energy_l2 = (l2_keep / l2_total) if l2_total > 0.0 else 1.0
    rel_frob = (float(np.sqrt(l2_drop)) / float(np.sqrt(l2_total))) if l2_total > 0.0 else 0.0

    return CompressionReport(
        lora_b=b_new.astype(np.float32),
        lora_a=a_new.astype(np.float32),
        input_rank=r_total,
        target_rank=k,
        singular_values=s,
        energy_retained_l1=energy_l1,
        energy_retained_l2=energy_l2,
        relative_frobenius_error=rel_frob,
    )


def compress_fused_in_proj_qr_svd(
    b_gate: np.ndarray,
    a_gate: np.ndarray,
    b_x: np.ndarray,
    a_x: np.ndarray,
    target_rank: int = 32,
) -> CompressionReport:
    """Compress vertically stacked Mamba-2 ``in_proj = [gate_proj; x_proj]`` LoRA.

    Constructs the exact block-padded ``B`` factors along output rows so that
    ``ΔW_in_proj = [B_gate @ A_gate ; B_x @ A_x]`` and compresses its rank from
    ``r_gate + r_x`` (typically 64) down to ``target_rank`` (32).
    """
    bg = np.asarray(b_gate, dtype=np.float64)
    ag = np.asarray(a_gate, dtype=np.float64)
    bx = np.asarray(b_x, dtype=np.float64)
    ax = np.asarray(a_x, dtype=np.float64)

    if ag.shape[1] != ax.shape[1]:
        raise ValueError(f"input dim mismatch: gate d_in={ag.shape[1]} vs x d_in={ax.shape[1]}")

    d_gate, r_gate = bg.shape
    d_x, r_x = bx.shape

    b_gate_padded = np.vstack([bg, np.zeros((d_x, r_gate), dtype=np.float64)])
    b_x_padded = np.vstack([np.zeros((d_gate, r_x), dtype=np.float64), bx])

    return compress_lora_sum_qr_svd(
        [(b_gate_padded, ag), (b_x_padded, ax)],
        target_rank=target_rank,
    )


def validate_peft_adapter_config(
    config: Mapping[str, object],
    max_rank: int = 32,
) -> List[str]:
    """Validate Hugging Face PEFT LoRA adapter_config.json against Kaggle rules.

    Returns a list of error strings (empty list means valid).
    """
    errors: List[str] = []
    if config.get("peft_type") != "LORA":
        errors.append(f"Expected peft_type='LORA', got {config.get('peft_type')!r}")

    r = config.get("r")
    if not isinstance(r, int) or r < 1 or r > max_rank:
        errors.append(f"Top-level rank r={r!r} violates 1 <= r <= {max_rank}")

    target_modules = config.get("target_modules")
    if not target_modules or not isinstance(target_modules, (list, str)):
        errors.append("target_modules must be a non-empty list or regex string")

    rank_pattern = config.get("rank_pattern") or {}
    if isinstance(rank_pattern, Mapping):
        for mod_name, mod_r in rank_pattern.items():
            if not isinstance(mod_r, int) or mod_r < 1 or mod_r > max_rank:
                errors.append(
                    f"rank_pattern[{mod_name!r}]={mod_r!r} violates 1 <= rank <= {max_rank}"
                )
    elif rank_pattern is not None:
        errors.append("rank_pattern must be a mapping when provided")

    return errors


def validate_submission_zip(
    zip_path: str | pathlib.Path,
    max_rank: int = 32,
) -> Tuple[bool, List[str], Dict[str, object]]:
    """Inspect a Kaggle Nemotron ``submission.zip`` for PEFT structure and rank<=32."""
    path = pathlib.Path(zip_path)
    errors: List[str] = []
    summary: Dict[str, object] = {}

    if not path.is_file():
        return False, [f"Archive not found: {path}"], summary

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        summary["files"] = names

        cfg_candidates = [n for n in names if n.endswith("adapter_config.json")]
        weight_candidates = [
            n
            for n in names
            if n.endswith("adapter_model.safetensors") or n.endswith("adapter_model.bin")
        ]

        if not cfg_candidates:
            errors.append("Missing adapter_config.json inside submission.zip")
        if not weight_candidates:
            errors.append("Missing adapter_model.safetensors (or .bin) inside submission.zip")

        if cfg_candidates:
            cfg = json.loads(zf.read(cfg_candidates[0]).decode("utf-8"))
            summary["adapter_config"] = cfg
            errors.extend(validate_peft_adapter_config(cfg, max_rank=max_rank))

    return (len(errors) == 0), errors, summary
