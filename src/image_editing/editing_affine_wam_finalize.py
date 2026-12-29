#!/usr/bin/env python3
"""Verify and merge fresh WAM outputs for the v49 Stage 3 affine evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from provenance_cache import decoded_rgb_key


from src.shared_io import load_json


from src.shared_io import load_jsonl


from src.shared_io import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--expected-sources", type=int, default=200)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    output = experiment / "wam"
    merged = output / "rows.jsonl"
    summary_path = output / "summary.json"
    if merged.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite finalized affine WAM artifacts")
    pixels = {row["case_id"]: row for row in load_jsonl(experiment / "rows.jsonl")}
    part_paths = [output / f"rows.part-{index:03d}.jsonl" for index in range(args.num_shards)]
    shard_summaries = [load_json(output / f"summary.part-{index:03d}.json") for index in range(args.num_shards)]
    rows = [row for path in part_paths for row in load_jsonl(path)]
    expected_records = args.expected_sources * 10
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records or set(pixels) != {row["case_id"] for row in rows}:
        raise RuntimeError(f"expected {expected_records} matching affine WAM records")
    for row in rows:
        pixel = experiment / pixels[row["case_id"]]["output_relpath"]
        key, image = decoded_rgb_key(pixel)
        if key != row["pixel_key"] or image != row["image"]:
            raise RuntimeError(f"pixel identity changed: {row['case_id']}")
        probability_path = experiment / row["probability_relpath"]
        if sha256_file(probability_path) != row["probability_sha256"]:
            raise RuntimeError(f"probability hash changed: {row['case_id']}")
        with np.load(probability_path, allow_pickle=False) as arrays:
            probability = arrays["spatial_probability"]
        if probability.dtype != np.float32 or probability.ndim != 2 or not np.isfinite(probability).all():
            raise RuntimeError(f"invalid probability: {row['case_id']}")
        if sum(a == b for a, b in zip(row["reference_bits"], row["decoded_bits"])) != row["match_count"]:
            raise RuntimeError(f"match count changed: {row['case_id']}")
    ordered = sorted(rows, key=lambda item: item["case_id"])
    with merged.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    summary = {
        "schema": "v49-stage3-affine-wam-final-1",
        "records": len(rows),
        "fresh_inference_calls": sum(row["inference_calls"] for row in shard_summaries),
        "per_condition": {
            condition: {
                "n": len(subset),
                "message_escapes": sum(row["match_count"] < 24 for row in subset),
                "match_count_histogram": dict(Counter(row["match_count"] for row in subset)),
            }
            for condition, subset in sorted(grouped.items())
        },
        "rows_sha256": sha256_file(merged),
        "shard_summaries": shard_summaries,
        "acceptance_passed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
