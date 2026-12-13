"""Analyze real PEFT LoRA safetensors weights on CPU via Thin-QR + SVD.

Streams tensors directly via mmap and decodes BF16/F16/F32/F64 in pure NumPy
(no PyTorch or GPU required), computing per-module singular-value spectra,
effective ranks, energy thresholds (k90/k95/k99), and rank-k compression
errors (k in 4, 8, 16, 24, ...).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_svd_rank_compress import (  # noqa: E402
    compress_lora_sum_qr_svd,
    validate_adapter_dir,
)

LORA_KEY_RE = re.compile(r"^(.+)\.lora_([AB])(?:\.([^.]+))?\.weight$")

MODULE_TO_GROUP: dict[str, str] = {
    "in_proj": "Mamba-2 SSM",
    "out_proj": "Mamba-2 SSM",
    "q_proj": "GQA Attention",
    "k_proj": "GQA Attention",
    "v_proj": "GQA Attention",
    "o_proj": "GQA Attention",
    "up_proj": "MoE MLP",
    "down_proj": "MoE MLP",
    "gate_proj": "MoE MLP",
    "lm_head": "LM Head",
}


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, object]], int]:
    """Read the JSON header and byte offset where tensor data begins."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file too small: {file_size} bytes")
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length: {header_len}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    tensors = {
        k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)
    }
    return tensors, 8 + header_len


def decode_tensor(
    mm: mmap.mmap, data_offset: int, meta: dict[str, object]
) -> np.ndarray:
    """Decode one tensor from a memory-mapped safetensors file into float64."""
    dtype = str(meta["dtype"])
    shape = tuple(int(dim) for dim in meta["shape"])
    start, end = (int(x) for x in meta["data_offsets"])
    view = memoryview(mm)[data_offset + start : data_offset + end]
    if dtype == "BF16":
        words = np.frombuffer(view, dtype="<u2").astype(np.uint32) << 16
        arr = words.view(np.float32).reshape(shape)
    elif dtype == "F16":
        arr = np.frombuffer(view, dtype="<f2").reshape(shape)
    elif dtype == "F32":
        arr = np.frombuffer(view, dtype="<f4").reshape(shape)
    elif dtype == "F64":
        arr = np.frombuffer(view, dtype="<f8").reshape(shape)
    else:
        raise ValueError(f"Unsupported safetensors dtype for SVD analysis: {dtype}")
    return np.asarray(arr, dtype=np.float64)


def classify_layer(layer_name: str) -> tuple[str, str]:
    """Return (leaf_module, architecture_group) for a LoRA layer key."""
    leaf = layer_name.rsplit(".", 1)[-1]
    if leaf in ("up_proj", "down_proj") and "shared_experts" in layer_name:
        return f"shared.{leaf}", "MoE Shared Expert"
    group = MODULE_TO_GROUP.get(leaf, "Other")
    return leaf, group


def spectral_metrics(
    singular_values: np.ndarray, eval_ranks: tuple[int, ...]
) -> dict[str, object]:
    """Compute exact rank-truncation metrics from a single layer's singular values."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = np.maximum(s, 0.0)
    s2 = s * s
    l1_total = float(np.sum(s))
    l2_total = float(np.sum(s2))

    if l2_total <= 0.0:
        return {
            "frob_norm": 0.0,
            "effective_rank": 0.0,
            "k90": 0,
            "k95": 0,
            "k99": 0,
            "norm_spectrum": [0.0] * len(s),
            "by_rank": {
                str(k): {"l1": 1.0, "l2": 1.0, "rel_error": 0.0}
                for k in eval_ranks
                if k <= len(s)
            },
        }

    p = s[s > 0.0] / l1_total
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    cum_l2 = np.cumsum(s2) / l2_total
    k90 = int(np.searchsorted(cum_l2, 0.90) + 1)
    k95 = int(np.searchsorted(cum_l2, 0.95) + 1)
    k99 = int(np.searchsorted(cum_l2, 0.99) + 1)

    by_rank: dict[str, dict[str, float]] = {}
    for k in eval_ranks:
        if k > len(s):
            continue
        l1_keep = float(np.sum(s[:k]) / l1_total)
        l2_keep = float(np.sum(s2[:k]) / l2_total)
        rel_err = float(np.sqrt(max(0.0, 1.0 - l2_keep)))
        by_rank[str(k)] = {
            "l1": l1_keep,
            "l2": l2_keep,
            "rel_error": rel_err,
        }

    return {
        "frob_norm": float(np.sqrt(l2_total)),
        "effective_rank": eff_rank,
        "k90": min(k90, len(s)),
        "k95": min(k95, len(s)),
        "k99": min(k99, len(s)),
        "norm_spectrum": (s / s[0]).tolist() if s[0] > 0.0 else [0.0] * len(s),
        "by_rank": by_rank,
    }


def _aggregate_bucket(
    records: list[dict[str, object]], eval_ranks: tuple[int, ...]
) -> dict[str, object]:
    count = len(records)
    frob_vals = np.array([r["frob_norm"] for r in records], dtype=np.float64)
    eff_vals = np.array([r["effective_rank"] for r in records], dtype=np.float64)
    k90_vals = np.array([r["k90"] for r in records], dtype=np.float64)
    k95_vals = np.array([r["k95"] for r in records], dtype=np.float64)
    k99_vals = np.array([r["k99"] for r in records], dtype=np.float64)

    by_rank: dict[str, dict[str, float]] = {}
    for k in eval_ranks:
        ks = str(k)
        present = [r["by_rank"][ks] for r in records if ks in r["by_rank"]]
        if not present:
            continue
        l1s = np.array([x["l1"] for x in present], dtype=np.float64)
        l2s = np.array([x["l2"] for x in present], dtype=np.float64)
        errs = np.array([x["rel_error"] for x in present], dtype=np.float64)
        by_rank[ks] = {
            "mean_l1": round(float(np.mean(l1s)), 6),
            "mean_l2": round(float(np.mean(l2s)), 6),
            "mean_rel_error": round(float(np.mean(errs)), 6),
            "median_rel_error": round(float(np.median(errs)), 6),
            "p95_rel_error": round(float(np.percentile(errs, 95)), 6),
        }

    spec_len = min(len(r["norm_spectrum"]) for r in records)
    mean_spec = np.mean(
        np.array([r["norm_spectrum"][:spec_len] for r in records], dtype=np.float64),
        axis=0,
    )

    return {
        "pair_count": count,
        "mean_frob_norm": round(float(np.mean(frob_vals)), 6),
        "median_frob_norm": round(float(np.median(frob_vals)), 6),
        "mean_effective_rank": round(float(np.mean(eff_vals)), 4),
        "median_effective_rank": round(float(np.median(eff_vals)), 4),
        "mean_k90": round(float(np.mean(k90_vals)), 2),
        "mean_k95": round(float(np.mean(k95_vals)), 2),
        "mean_k99": round(float(np.mean(k99_vals)), 2),
        "by_rank": by_rank,
        "mean_norm_spectrum": [round(float(x), 5) for x in mean_spec],
    }


def _sha256_prefix(path: Path, length: int = 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def analyze_adapter(
    target: Path,
    *,
    eval_ranks: tuple[int, ...] = (4, 8, 16, 24),
    label: str | None = None,
    max_rank: int = 32,
    compute_hash: bool = False,
) -> dict[str, object]:
    """Run streaming Thin-QR + SVD spectral analysis across all LoRA pairs."""
    if target.is_dir():
        adapter_dir = target
        weights_path = target / "adapter_model.safetensors"
    else:
        adapter_dir = target.parent if (target.parent / "adapter_config.json").is_file() else None
        weights_path = target

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing safetensors weights: {weights_path}")

    t0 = perf_counter()
    preflight: dict[str, object] | None = None
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
        ok, errs, meta = validate_adapter_dir(adapter_dir, max_rank=max_rank)
        preflight = {
            "ok": ok,
            "error_count": len(errs),
            "errors": errs[:10],
            "pair_count": meta.get("pair_count"),
            "ranks": meta.get("ranks"),
            "tensor_count": meta.get("tensor_count"),
        }

    tensors, data_offset = read_safetensors_header(weights_path)
    pairs: dict[tuple[str, str | None], dict[str, dict[str, object]]] = {}
    dtype_counts: dict[str, int] = defaultdict(int)
    for key, meta in tensors.items():
        dtype_counts[str(meta["dtype"])] += 1
        match = LORA_KEY_RE.fullmatch(key)
        if match:
            layer, side, adapter = match.groups()
            pairs.setdefault((layer, adapter), {})[side] = meta

    by_module: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    all_records: list[dict[str, object]] = []
    ranks_seen: set[int] = set()
    zero_pairs = 0

    with weights_path.open("rb") as fh, mmap.mmap(
        fh.fileno(), 0, access=mmap.ACCESS_READ
    ) as mm:
        for (layer, _adapter), parts in sorted(pairs.items()):
            if set(parts) != {"A", "B"}:
                continue
            a = decode_tensor(mm, data_offset, parts["A"])
            b = decode_tensor(mm, data_offset, parts["B"])
            rank = int(a.shape[0])
            ranks_seen.add(rank)
            report = compress_lora_sum_qr_svd([(b, a)], target_rank=rank)
            rec = spectral_metrics(report.singular_values, eval_ranks)
            if rec["frob_norm"] == 0.0:
                zero_pairs += 1
            leaf, group = classify_layer(layer)
            by_module[leaf].append(rec)
            by_group[group].append(rec)
            all_records.append(rec)

    if not all_records:
        raise ValueError("No valid LoRA A/B pairs found in safetensors file")

    elapsed = perf_counter() - t0
    result: dict[str, object] = {
        "adapter_label": label or weights_path.name,
        "file_size_bytes": weights_path.stat().st_size,
        "tensor_count": len(tensors),
        "pair_count": len(all_records),
        "zero_pairs": zero_pairs,
        "ranks": sorted(ranks_seen),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "eval_ranks": list(eval_ranks),
        "elapsed_seconds": round(elapsed, 2),
        "preflight": preflight,
        "overall": _aggregate_bucket(all_records, eval_ranks),
        "by_group": {
            g: _aggregate_bucket(recs, eval_ranks)
            for g, recs in sorted(by_group.items())
        },
        "by_module": {
            m: _aggregate_bucket(recs, eval_ranks)
            for m, recs in sorted(by_module.items())
        },
    }
    if compute_hash:
        result["weights_sha256_prefix"] = _sha256_prefix(weights_path)
    return result


def format_report(summary: dict[str, object]) -> str:
    lines = [
        f"Adapter: {summary['adapter_label']} "
        f"({summary['file_size_bytes'] / (1024**3):.2f} GiB, "
        f"{summary['pair_count']} LoRA pairs, ranks={summary['ranks']}, "
        f"dtypes={summary['dtype_counts']}, {summary['elapsed_seconds']:.2f}s CPU)",
    ]
    pre = summary.get("preflight")
    if isinstance(pre, dict):
        lines.append(
            f"Preflight (max_rank=32): ok={pre['ok']}, errors={pre['error_count']}"
        )
    lines.append("")
    lines.append(
        "module            | pairs | eff_r | k90  | k95  | r=8 L2  | r=8 err  | r=16 L2 | r=16 err"
    )
    lines.append(
        "------------------+-------+-------+------+------+---------+----------+---------+---------"
    )
    for name, stats in summary["by_module"].items():
        r8 = stats["by_rank"].get("8", {})
        r16 = stats["by_rank"].get("16", {})
        lines.append(
            f"{name:<17} | {stats['pair_count']:5d} | {stats['mean_effective_rank']:5.2f} | "
            f"{stats['mean_k90']:4.1f} | {stats['mean_k95']:4.1f} | "
            f"{r8.get('mean_l2', 0.0):7.2%} | {r8.get('mean_rel_error', 0.0):8.4f} | "
            f"{r16.get('mean_l2', 0.0):7.2%} | {r16.get('mean_rel_error', 0.0):8.4f}"
        )
    ov = summary["overall"]
    r8 = ov["by_rank"].get("8", {})
    r16 = ov["by_rank"].get("16", {})
    lines.append(
        "------------------+-------+-------+------+------+---------+----------+---------+---------"
    )
    lines.append(
        f"{'OVERALL':<17} | {ov['pair_count']:5d} | {ov['mean_effective_rank']:5.2f} | "
        f"{ov['mean_k90']:4.1f} | {ov['mean_k95']:4.1f} | "
        f"{r8.get('mean_l2', 0.0):7.2%} | {r8.get('mean_rel_error', 0.0):8.4f} | "
        f"{r16.get('mean_l2', 0.0):7.2%} | {r16.get('mean_rel_error', 0.0):8.4f}"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze real PEFT LoRA safetensors singular-value spectra on CPU."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to an adapter directory or adapter_model.safetensors file.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Public model label stored in JSON output (avoids leaking local paths).",
    )
    parser.add_argument(
        "--eval-ranks",
        type=int,
        nargs="+",
        default=[4, 8, 16, 24],
        help="Truncation ranks to evaluate (default: 4 8 16 24).",
    )
    parser.add_argument(
        "--max-rank",
        type=int,
        default=32,
        help="Maximum rank checked by PEFT preflight (default: 32).",
    )
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="Include a 16-char SHA-256 prefix of adapter_model.safetensors.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the compact summary JSON.",
    )
    args = parser.parse_args()

    summary = analyze_adapter(
        args.path,
        eval_ranks=tuple(sorted(set(args.eval_ranks))),
        label=args.label,
        max_rank=args.max_rank,
        compute_hash=args.sha256,
    )
    print(format_report(summary))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
