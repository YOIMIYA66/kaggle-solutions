"""Offline ByT5 inference pipeline (v6.4). CPU replay and file I/O do not import torch."""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path

from akkadian_mbr import (
    GeometricMBRSelector,
    OldAssyrianPostprocessor,
    OptimizedPreprocessor,
)


def plan(beam_count: int = 4) -> list[tuple[float | None, int]]:
    if beam_count not in (4, 5):
        raise ValueError("Choose 4 or 5 beam candidates")
    return [(None, beam_count)] + [(t, 2) for t in (0.50, 0.65, 0.80, 1.00, 1.20)]


def generate_batches(model_path, rows, *, batch_size=2, beam_count=4, seed=2026):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True)
        .to("cuda")
        .eval()
    )
    bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    pre = OptimizedPreprocessor()
    texts = {
        r["id"]: "translate Akkadian to English: "
        + pre.preprocess_one(r["transliteration"])
        for r in rows
    }
    order = sorted(texts, key=lambda k: len(texts[k].encode("utf-8")))
    print(f"{model_path} | AMP BF16={bf16} | {len(rows)} samples", flush=True)
    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        encoded = tokenizer(
            [texts[k] for k in ids],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")
        short = encoded.attention_mask.sum(dim=1).float().median().item() < 100
        # Keep search width fixed at 8 when caching 5 beams so 4 vs 5 ablations match.
        width = 4 if short and beam_count == 4 else 8
        records = [dict(id=k, candidates=[], sources=[]) for k in ids]
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16),
        ):
            for temp, count in plan(beam_count):
                settings = (
                    dict(
                        do_sample=False,
                        num_beams=width,
                        early_stopping=True,
                        length_penalty=1.3,
                    )
                    if temp is None
                    else dict(do_sample=True, num_beams=1, top_p=0.92, temperature=temp)
                )
                generated = model.generate(
                    input_ids=encoded.input_ids,
                    attention_mask=encoded.attention_mask,
                    num_return_sequences=count,
                    max_new_tokens=384,
                    repetition_penalty=1.2,
                    use_cache=True,
                    **settings,
                )
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                if len(decoded) != len(ids) * count:
                    raise RuntimeError("Unexpected number of sequences from generate()")
                for i, record in enumerate(records):
                    record["candidates"].extend(decoded[i * count : (i + 1) * count])
                    record["sources"].extend(
                        dict(
                            kind="beam" if temp is None else "sample",
                            temperature=temp,
                            index=j + 1,
                        )
                        for j in range(count)
                    )
        yield from records


def combine(rows, model_pools):
    """Reassemble model pools by original sample ID order."""
    combined = []
    for row in rows:
        key = row["id"]
        item = dict(id=key, candidates=[], sources=[])
        for label, records in model_pools.items():
            part = records[key]
            if len(part["sources"]) != len(part["candidates"]):
                raise ValueError(f"Mismatched source count for {label}/{key}")
            item["candidates"].extend(part["candidates"])
            item["sources"].extend(dict(src, model=label) for src in part["sources"])
        combined.append(item)
    return combined


def write_jsonl(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def translate(
    test_file,
    model_paths,
    output_dir,
    *,
    batch_size=2,
    beam_count=4,
    seed=2026,
    save_pools=False,
    zero_policy="v6.3",
    generator=generate_batches,
):
    """Run sequential multi-model decoding + MBR selection.

    Candidate caching (``save_pools=True``) is disabled by default and intended
    only for permitted local validation experiments.
    """
    with Path(test_file).open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if not rows or any(
        not r.get("id") or not r.get("transliteration", "").strip() for r in rows
    ):
        raise ValueError("Expected nonempty id and transliteration columns")
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not model_paths:
        raise ValueError("Expected unique IDs and at least one model")
    selector = GeometricMBRSelector(zero_policy=zero_policy, pool_cap=0)
    if selector.backend != "sacrebleu":
        raise RuntimeError("Install sacrebleu before running inference")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for i, path in enumerate(model_paths):
        label = f"model-{i + 1}"
        started = time.perf_counter()
        records = list(
            generator(
                path, rows, batch_size=batch_size, beam_count=beam_count, seed=seed + i
            )
        )
        indexed = {r["id"]: r for r in records}
        if len(records) != len(ids) or set(indexed) != ids:
            raise ValueError(f"Missing or duplicate ids for {label}")
        models[label] = indexed
        if save_pools:
            write_jsonl(out / f"candidates-{label}.jsonl", records)
        gc.collect()
        if generator is generate_batches:
            import torch

            torch.cuda.empty_cache()
        print(f"{label}: {len(records)} rows in {time.perf_counter() - started:.1f}s")
    combined = combine(rows, models)
    if save_pools:
        write_jsonl(out / "candidates.jsonl", combined)
    post = OldAssyrianPostprocessor()
    temporary = out / "submission.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["id", "translation"])
        for row in combined:
            translation = selector.pick(post.postprocess_batch(row["candidates"]))
            if not translation:
                raise ValueError(f"No usable translations for {row['id']}")
            writer.writerow([row["id"], translation])
    temporary.replace(out / "submission.csv")
    return out / "submission.csv"
