"""Thin-QR + SVD rank-r LoRA compression and Kaggle submission.zip preflight validator
for NVIDIA Nemotron Model Reasoning Challenge (strict rank <= 32).

Given a sum or vertical block-stack of LoRA adapters (e.g., fused Mamba-2
``in_proj = [gate_proj; x_proj]`` where each branch has rank 32, yielding
combined factor width 64), computes the exact Eckart-Young-Mirsky optimal Frobenius
rank-r approximation in O((d_out + d_in) * R^2 + R^3) time without ever materializing
the dense (d_out x d_in) matrix.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
    factors: Sequence[tuple[np.ndarray, np.ndarray]],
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
    if (
        isinstance(target_rank, bool)
        or not isinstance(target_rank, (int, np.integer))
        or target_rank < 1
    ):
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    first_b, first_a = (np.asarray(x) for x in factors[0])
    if first_b.ndim != 2 or first_a.ndim != 2:
        raise ValueError("factor 0 must be 2D matrices")
    d_out, d_in = first_b.shape[0], first_a.shape[1]
    b_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []

    for idx, (b, a) in enumerate(factors):
        if np.iscomplexobj(b) or np.iscomplexobj(a):
            raise ValueError("expected real factors")
        b64 = np.asarray(b, dtype=np.float64)
        a64 = np.asarray(a, dtype=np.float64)
        if b64.ndim != 2 or a64.ndim != 2:
            raise ValueError(f"factor {idx} must be 2D matrices")
        if (
            b64.shape[0] != d_out
            or a64.shape[1] != d_in
            or b64.shape[1] != a64.shape[0]
        ):
            raise ValueError(
                f"factor {idx} shape mismatch: B={b64.shape}, A={a64.shape}, "
                f"expected ({d_out}, r) and (r, {d_in})"
            )
        if (
            not b64.size
            or not a64.size
            or not np.isfinite(b64).all()
            or not np.isfinite(a64).all()
        ):
            raise ValueError(f"factor {idx} must be nonempty and finite")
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

    k = min(int(target_rank), len(s))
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
    rel_frob = (
        (float(np.sqrt(l2_drop)) / float(np.sqrt(l2_total))) if l2_total > 0.0 else 0.0
    )

    if any(np.max(np.abs(x)) > np.finfo(np.float32).max for x in (a_new, b_new)):
        raise ValueError("balanced factors exceed float32 output range")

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
    if any(np.ndim(x) != 2 or np.iscomplexobj(x) for x in (b_gate, a_gate, b_x, a_x)):
        raise ValueError("expected four real 2D matrices")
    bg = np.asarray(b_gate, dtype=np.float64)
    ag = np.asarray(a_gate, dtype=np.float64)
    bx = np.asarray(b_x, dtype=np.float64)
    ax = np.asarray(a_x, dtype=np.float64)

    if ag.shape[1] != ax.shape[1]:
        raise ValueError(
            f"input dim mismatch: gate d_in={ag.shape[1]} vs x d_in={ax.shape[1]}"
        )

    d_gate, r_gate = bg.shape
    d_x, r_x = bx.shape

    b_gate_padded = np.vstack([bg, np.zeros((d_x, r_gate), dtype=np.float64)])
    b_x_padded = np.vstack([np.zeros((d_gate, r_x), dtype=np.float64), bx])

    return compress_lora_sum_qr_svd(
        [(b_gate_padded, ag), (b_x_padded, ax)],
        target_rank=target_rank,
    )


def validate_peft_adapter_config(
    config: Mapping[str, object], max_rank: int = 32
) -> list[str]:
    """Validate fields used by this two-dimensional PEFT LoRA preflight."""
    if type(max_rank) is not int or max_rank < 1:
        raise ValueError("max_rank must be a positive integer")
    if not isinstance(config, Mapping):
        return ["adapter_config.json must contain a JSON object"]
    errors = []
    if config.get("peft_type") != "LORA":
        errors.append("Expected peft_type='LORA'")

    def check_rank(name: str, value: object) -> None:
        if type(value) is not int or not 1 <= value <= max_rank:
            errors.append(f"{name}={value!r} violates 1 <= rank <= {max_rank}")

    check_rank("r", config.get("r"))
    targets = config.get("target_modules")
    if isinstance(targets, str) and targets.strip():
        try:
            re.compile(targets)
        except re.error as err:
            errors.append(f"Invalid target_modules regex: {err}")
    elif (
        not isinstance(targets, list)
        or not targets
        or not all(isinstance(x, str) and x.strip() for x in targets)
    ):
        errors.append(
            "target_modules must be a non-empty list of names or regex string"
        )
    raw_pattern = config.get("rank_pattern")
    pattern = {} if raw_pattern is None else raw_pattern
    if not isinstance(pattern, Mapping):
        errors.append("rank_pattern must be a mapping")
    else:
        for name, r in pattern.items():
            check_rank(f"rank_pattern[{name!r}]", r)
            if not isinstance(name, str) or not name.strip():
                errors.append("rank_pattern keys must be nonempty strings")
                continue
            try:
                re.compile(name)
            except re.error as err:
                errors.append(f"Invalid rank_pattern {name!r}: {err}")
    return errors


def _layer_variants(name: str) -> tuple[str, ...]:
    stripped = name.removeprefix("base_model.model.")
    return (name,) if stripped == name else (name, stripped)


def _matches(name: str, targets: object) -> bool:
    variants = _layer_variants(name)
    if isinstance(targets, str):
        if targets == "all-linear":
            return True
        return any(bool(re.fullmatch(targets, v)) for v in variants)
    return any(v == x or v.endswith("." + x) for v in variants for x in targets)


def _check_pairs(
    shapes: Mapping[str, Sequence[int]],
    config: Mapping[str, object],
    max_rank: int,
) -> tuple[list[str], dict[str, object]]:
    pairs: dict[tuple[str, str | None], dict[str, Sequence[int]]] = {}
    errors: list[str] = []
    for key, shape in shapes.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])(\.[^.]+)?\.weight", key)
        if not match:
            if ".lora_A." in key or ".lora_B." in key:
                errors.append(f"Unexpected LoRA tensor key: {key}")
            continue
        layer, side, adapter = match.groups()
        pairs.setdefault((layer, adapter), {})[side] = shape
    if not pairs:
        errors.append("No linear LoRA A/B tensors found")
    ranks: set[int] = set()
    rank_pattern = config.get("rank_pattern") or {}
    for (layer, adapter), parts in pairs.items():
        label = layer + (adapter or "")
        if set(parts) != {"A", "B"}:
            errors.append(f"{label}: missing A/B partner")
            continue
        a, b = parts["A"], parts["B"]
        if len(a) != 2 or len(b) != 2 or min(*a, *b) <= 0:
            errors.append(f"{label}: expected nonempty matrices, got A={a}, B={b}")
            continue
        if a[0] != b[1] or a[0] > max_rank:
            errors.append(f"{label}: rank mismatch or over limit, A={a}, B={b}")
            continue
        ranks.add(a[0])
        if not _matches(layer, config["target_modules"]):
            errors.append(f"{label}: not in target_modules")
        expected = config["r"]
        variants = _layer_variants(layer)
        for pattern, rank in rank_pattern.items():
            regex = r"(?:.*\.)?(?:" + pattern + r")$"
            if any(re.match(regex, v) for v in variants):
                expected = rank
                break
        if a[0] != expected:
            errors.append(f"{label}: actual rank {a[0]}, configured rank {expected}")
    return errors, dict(
        pair_count=len(pairs), ranks=sorted(ranks), tensor_count=len(shapes)
    )


def _inspect_safetensors_shapes(
    weights_path: str | pathlib.Path,
) -> dict[str, list[int]]:
    from safetensors import safe_open

    with safe_open(str(weights_path), framework="np") as weights:
        return {
            name: weights.get_slice(name).get_shape() for name in weights.keys()
        }


def validate_adapter_dir(
    adapter_dir: str | pathlib.Path, max_rank: int = 32
) -> tuple[bool, list[str], dict[str, object]]:
    """Preflight an unpacked PEFT adapter directory without copying weights."""
    from safetensors import SafetensorError

    root = pathlib.Path(adapter_dir)
    cfg_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    summary: dict[str, object] = {}
    errors: list[str] = []
    for file_path in (cfg_path, weights_path):
        if not file_path.is_file():
            errors.append(f"Missing required file: {file_path.name}")
    if errors:
        return False, errors, summary
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        errors.extend(validate_peft_adapter_config(cfg, max_rank))
        if errors:
            return False, errors, summary
        summary["adapter_config"] = cfg
        shapes = _inspect_safetensors_shapes(weights_path)
        issues, details = _check_pairs(shapes, cfg, max_rank)
        errors.extend(issues)
        summary.update(details)
    except (
        OSError,
        UnicodeError,
        ValueError,
        SafetensorError,
        RuntimeError,
        re.error,
    ) as err:
        errors.append(f"Cannot validate adapter directory: {err}")
    return not errors, errors, summary


def validate_submission_zip(
    zip_path: str | pathlib.Path, max_rank: int = 32
) -> tuple[bool, list[str], dict[str, object]]:
    """Preflight a PEFT submission ZIP: root files, config, and safetensors A/B shapes.

    Streams ``adapter_model.safetensors`` to temporary disk and inspects tensor
    header shapes via ``safe_open`` without allocating dense weights in RAM.
    Does not load the base model or verify non-rank base dimensions.
    """
    from safetensors import SafetensorError

    summary: dict[str, object] = {}
    errors: list[str] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            summary["files"] = names
            for file in ("adapter_config.json", "adapter_model.safetensors"):
                if names.count(file) != 1:
                    errors.append(f"Expected exactly one {file} at ZIP root")
            if errors:
                return False, errors, summary
            cfg = json.loads(zf.read("adapter_config.json").decode("utf-8"))
            errors.extend(validate_peft_adapter_config(cfg, max_rank))
            if errors:
                return False, errors, summary
            summary["adapter_config"] = cfg
            with tempfile.TemporaryDirectory() as tmp:
                dest = pathlib.Path(tmp) / "adapter_model.safetensors"
                with zf.open(dest.name) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                shapes = _inspect_safetensors_shapes(dest)
                issues, details = _check_pairs(shapes, cfg, max_rank)
                errors.extend(issues)
                summary.update(details)
    except (
        OSError,
        zipfile.BadZipFile,
        UnicodeError,
        ValueError,
        SafetensorError,
        RuntimeError,
        re.error,
    ) as err:
        errors.append(f"Cannot validate archive: {err}")
    return not errors, errors, summary


def pack_and_verify_adapter(
    adapter_dir: str | pathlib.Path,
    out_zip: str | pathlib.Path = "submission.zip",
    max_rank: int = 32,
) -> dict[str, object]:
    """Pack only the two required PEFT files and replace ``out_zip`` only if preflight passes."""
    src = pathlib.Path(adapter_dir)
    output = pathlib.Path(out_zip)
    names = ("adapter_config.json", "adapter_model.safetensors")
    if output.resolve() in {(src / name).resolve() for name in names}:
        raise ValueError("Output cannot replace an input file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as root:
        tmp = pathlib.Path(root) / "validated.zip"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            for name in names:
                zf.write(src / name, name)
        ok, errors, summary = validate_submission_zip(tmp, max_rank)
        if not ok:
            raise ValueError("; ".join(errors))
        os.replace(tmp, output)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Preflight a PEFT LoRA submission.zip or adapter directory on CPU without loading the base model."
    )
    parser.add_argument("target", type=pathlib.Path)
    parser.add_argument("--max-rank", type=int, default=32)
    args = parser.parse_args()
    validator = validate_adapter_dir if args.target.is_dir() else validate_submission_zip
    ok, errors, summary = validator(args.target, max_rank=args.max_rank)
    print(json.dumps(dict(ok=ok, errors=errors, summary=summary), indent=2))
    raise SystemExit(0 if ok else 1)
