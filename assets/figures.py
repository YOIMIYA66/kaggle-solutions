"""Regenerate README SVG figures deterministically from CPU examples and saved summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
for name in ("deep-past-akkadian", "nvidia-nemotron-reasoning"):
    sys.path.insert(0, str(ROOT / name / "examples"))

INK = "#163447"
FAINT = "#4b6470"
TEAL = "#04776c"
BLUE = "#355bb0"
AMBER = "#b85d19"


def txt(x, y, content, size=16, color=INK, bold=False, anchor="start"):
    weight = 700 if bold else 400
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(content))}</text>'
    )


def rect(x, y, w, h, color):
    return f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" rx="3"/>'


def write(
    filename: str, title: str, desc: str, items: list[str], height: int = 320
) -> None:
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" width="900" height="{height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(desc)}</desc>',
        f'<rect width="900" height="{height}" rx="14" fill="#f4f8fa"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        txt(32, 40, title, 24, bold=True),
        *items,
        "</g>",
        "</svg>",
    ]
    path = Path(__file__).parent / filename
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def selection() -> None:
    from replay import read_pools, replay

    _, rows = replay(read_pools(ROOT / "deep-past-akkadian/examples/pools.jsonl"))
    r = rows[0]
    items = [txt(32, 69, "Mean sentence utility   /   higher wins", 16, FAINT)]
    for j, (mode, color, label) in enumerate(
        (("strict", BLUE, "Strict"), ("v6.3", TEAL, "v6.3 fallback"))
    ):
        x = 570 + j * 126
        items.extend(
            [rect(x, 57, 15, 12, color), txt(x + 22, 69, label, 16, color, True)]
        )
        for i, (name, score) in enumerate(
            zip(r["kept"], r["scores"][mode], strict=True)
        ):
            y = 96 + i * 65 + j * 24
            if j == 0:
                items.append(txt(32, y + 25, name, 19, bold=True))
            width = score * 22
            chosen = name == r["winners"][mode]
            items.extend(
                [
                    rect(201, y, width, 15, color),
                    txt(
                        211 + width,
                        y + 14,
                        f"{score:.2f}" + ("  WIN" if chosen else ""),
                        16,
                        color,
                        chosen,
                    ),
                ]
            )
    items.append(
        txt(
            32,
            301,
            "SacreBLEU 2.6.0    /    3 synthetic hypotheses    /    6 directed pairs    /    no reference translation",
            15,
            FAINT,
        )
    )
    write(
        "mbr.svg",
        "A zero-score fallback changes the selected unit",
        "Strict selects five shekels. The v6.3 fallback selects five minas.",
        items,
    )


def ranks() -> None:
    from rank_sweep import sweep

    rows = list(sweep())
    items = [
        txt(32, 77, "Rank", 16, FAINT),
        txt(153, 77, "Squared singular values retained (L2)", 16, FAINT),
        txt(652, 77, "Relative error", 16, FAINT),
        txt(795, 77, "FP32", 16, FAINT),
    ]
    for i, row in enumerate(rows):
        y = 103 + 60 * i
        items.extend(
            [
                txt(32, y + 22, row["rank"], 22, bold=True),
                rect(153, y, 400, 26, "#dfe9ed"),
                rect(153, y, 400 * row["l2"], 26, TEAL),
                txt(563, y + 21, f"{row['l2']:.2%}", 17, TEAL, True),
                txt(652, y + 21, f"{row['error']:.6f}", 18, BLUE, True),
                txt(795, y + 21, f"{row['kib']} KiB", 17),
            ]
        )
    items.append(
        txt(
            32,
            301,
            "Synthetic matrix    /    512 × 128    /    seed 2026    /    FP32 counts only the two output factors",
            15,
            FAINT,
        )
    )
    write(
        "compression.svg",
        "How much of the LoRA update survives Rank-r compression?",
        "Rank 32 retains 95.59 percent of squared singular values with 0.209950 relative Frobenius error.",
        items,
    )


def real_adapter_spectrum() -> None:
    summary_path = (
        ROOT / "nvidia-nemotron-reasoning/examples/real_adapter_summary.json"
    )
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    order = [
        ("GQA Attention", "GQA Attention", AMBER),
        ("Mamba-2 SSM", "Mamba-2 SSM", AMBER),
        ("MoE Shared Expert", "MoE Shared Expert", AMBER),
        ("MoE MLP", "MoE Routed Experts", TEAL),
        ("LM Head", "LM Head", BLUE),
    ]
    items = [
        txt(32, 74, "Architecture group (pairs)", 15, FAINT),
        txt(298, 74, "Mean effective rank (out of 32)", 15, FAINT),
        txt(628, 74, "k95", 15, FAINT),
        txt(698, 74, "r=8 L2", 15, FAINT),
        txt(788, 74, "r=8 err", 15, FAINT),
    ]
    bar_x, bar_w = 298, 255
    for i, (key, label, color) in enumerate(order):
        g = data["by_group"][key]
        eff = g["mean_effective_rank"]
        k95 = g["mean_k95"]
        r8 = g["by_rank"]["8"]
        y = 96 + i * 50
        items.extend(
            [
                txt(32, y + 20, f"{label} ({g['pair_count']:,})", 16, INK, True),
                rect(bar_x, y + 2, bar_w, 24, "#dfe9ed"),
                rect(bar_x, y + 2, bar_w * (eff / 32.0), 24, color),
                txt(bar_x + bar_w + 10, y + 20, f"{eff:.1f}", 16, color, True),
                txt(628, y + 20, f"{k95:.1f}", 16, INK),
                txt(698, y + 20, f"{r8['mean_l2']:.1%}", 16, TEAL, True),
                txt(788, y + 20, f"{r8['mean_rel_error']:.3f}", 16, BLUE, True),
            ]
        )
    items.append(
        txt(
            32,
            364,
            "Real weights: kienngx/tinker-adapter/1 (3.31 GiB, 6,005 FP32 LoRA pairs, r=32)  /  Thin-QR + SVD on CPU",
            14,
            FAINT,
        )
    )
    write(
        "real_adapter_spectrum.svg",
        "Real 30B Hybrid MoE LoRA: Effective Rank by Module Group",
        "Effective rank and rank-8 truncation error across all 6,005 LoRA pairs of kienngx's public Nemotron-3-Nano-30B adapter.",
        items,
        height=385,
    )


if __name__ == "__main__":
    selection()
    ranks()
    real_adapter_spectrum()
