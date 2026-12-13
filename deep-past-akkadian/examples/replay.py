"""Compare strict vs v6.3 MBR decisions on cached hypotheses, optionally with references."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    from sacrebleu.metrics import BLEU, CHRF
except ImportError as exc:
    raise SystemExit(
        "sacrebleu is required for replay.py. Run: python -m pip install -r requirements.txt"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from akkadian_mbr import GeometricMBRSelector, OldAssyrianPostprocessor  # noqa: E402


def read_pools(path: str | Path):
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or type(row.get("id")) not in (str, int)
                or not str(row["id"]).strip()
            ):
                raise ValueError(f"Missing id at line {line_number}")
            key = str(row["id"])
            if key in seen:
                raise ValueError(f"Duplicate id {key}")
            seen.add(key)
            pool = row.get("candidates")
            if (
                not isinstance(pool, list)
                or not pool
                or not all(isinstance(s, str) for s in pool)
            ):
                raise ValueError(f"Expected a list of strings for {key}")
            if "reference" in row and (
                not isinstance(row["reference"], str) or not row["reference"].strip()
            ):
                raise ValueError(f"Empty reference for {key}")
            yield row


def replay(rows, *, postprocess: bool = True, beam_limit: int | None = None):
    """Compare strict geometric-mean vs v6.3 fallback on per-sample candidate pools."""
    post = OldAssyrianPostprocessor()
    selectors = {
        mode: GeometricMBRSelector(zero_policy=mode, pool_cap=0)
        for mode in ("strict", "v6.3")
    }
    outputs = {mode: [] for mode in selectors}
    refs = []
    details = []
    for row in rows:
        pool = row["candidates"]
        if beam_limit is not None:
            sources = row.get("sources", [])
            if len(sources) != len(pool):
                raise ValueError("beam_limit requires one source per candidate")
            pool = [
                c
                for c, src in zip(pool, sources)
                if src["kind"] != "beam" or src["index"] <= beam_limit
            ]
        if postprocess:
            pool = post.postprocess_batch(pool)
        results = {k: sel.select(pool) for k, sel in selectors.items()}
        if not results["strict"].winner:
            raise ValueError(f"No nonempty candidates for {row['id']}")
        for mode, r in results.items():
            outputs[mode].append(r.winner)
        if "reference" in row:
            refs.append(row["reference"])
        s = results["strict"]
        details.append(
            dict(
                id=row["id"],
                raw_count=len(pool),
                kept=list(s.candidates),
                pairs=s.pairs,
                zero_pairs=s.zero_pairs,
                scores={k: [round(v, 4) for v in r.scores] for k, r in results.items()},
                winners={k: r.winner for k, r in results.items()},
            )
        )
    if not details or len(refs) not in (0, len(details)):
        raise ValueError("Provide at least one row and references for all rows or none")
    changed = sum(a != b for a, b in zip(*outputs.values()))
    report = dict(
        rows=len(details),
        changed=changed,
        changed_fraction=changed / len(details),
        pairs=sum(x["pairs"] for x in details),
        zero_pairs=sum(x["zero_pairs"] for x in details),
    )
    if refs:
        corpus = {}
        for mode, pred in outputs.items():
            b = BLEU().corpus_score(pred, [refs]).score
            c = CHRF(word_order=2).corpus_score(pred, [refs]).score
            corpus[mode] = dict(bleu=b, chrfpp=c, geometric_mean=math.sqrt(b * c))
        report["corpus"] = corpus
    return report, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path, default=Path(__file__).with_name("pools.jsonl")
    )
    parser.add_argument("--no-post", action="store_true")
    parser.add_argument("--beam-limit", type=int, choices=range(1, 9))
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    summary, details = replay(
        read_pools(args.path), postprocess=not args.no_post, beam_limit=args.beam_limit
    )
    for row in details if args.details else details[:1]:
        print(json.dumps(row, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2))
