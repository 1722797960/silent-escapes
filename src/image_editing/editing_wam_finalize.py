#!/usr/bin/env python3
"""Validate and merge fresh WAM outputs for the v49 Stage 3 mask evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from provenance_cache import decoded_rgb_key


from src.shared_io import load_json


from src.shared_io import load_jsonl


from src.shared_io import sha256_file


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--expected-sources", type=int, default=200)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    output = experiment / "wam"
    merged_path = output / "rows.jsonl"
    summary_path = output / "summary.json"
    if merged_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite finalized WAM artifacts")
    source_rows = {row["case_id"]: row for row in load_jsonl(experiment / "rows.jsonl")}
    part_paths = sorted(output.glob("rows.part-*.jsonl"))
    shard_paths = sorted(output.glob("summary.part-*.json"))
    if len(part_paths) != args.num_shards or len(shard_paths) != args.num_shards:
        raise RuntimeError(f"expected {args.num_shards} WAM shards")
    shards = [load_json(path) for path in shard_paths]
    rows = [row for path in part_paths for row in load_jsonl(path)]
    expected_records = args.expected_sources * 21
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique WAM rows")
    if set(source_rows) != {row["case_id"] for row in rows}:
        raise RuntimeError("WAM rows do not match the frozen pixel cohort")
    exact_checks = 0
    for row in rows:
        source = source_rows[row["case_id"]]
        pixel_path = experiment / source["output_relpath"]
        pixel_key, image = decoded_rgb_key(pixel_path)
        if pixel_key != row["pixel_key"] or image != row["image"]:
            raise RuntimeError(f"decoded pixel identity changed: {row['case_id']}")
        probability_path = experiment / row["probability_relpath"]
        if sha256_file(probability_path) != row["probability_sha256"]:
            raise RuntimeError(f"probability artifact changed: {row['case_id']}")
        with np.load(probability_path, allow_pickle=False) as arrays:
            probability = arrays["spatial_probability"]
        if probability.dtype != np.float32 or probability.ndim != 2:
            raise RuntimeError(f"invalid probability array: {row['case_id']}")
        if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
            raise RuntimeError(f"invalid probability values: {row['case_id']}")
        if len(row["reference_bits"]) != 32 or len(row["decoded_bits"]) != 32:
            raise RuntimeError(f"invalid bit length: {row['case_id']}")
        matches = sum(a == b for a, b in zip(row["reference_bits"], row["decoded_bits"]))
        if matches != row["match_count"]:
            raise RuntimeError(f"integer match count changed: {row['case_id']}")
        exact_checks += source["condition"] == "exact"

    ordered = sorted(rows, key=lambda row: row["case_id"])
    with merged_path.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    aggregates = []
    for condition, subset in sorted(grouped.items()):
        counts = Counter(row["match_count"] for row in subset)
        aggregates.append({
            "condition": condition,
            "n": len(subset),
            "message_escapes": sum(row["match_count"] < 24 for row in subset),
            "match_count_histogram": {str(key): value for key, value in sorted(counts.items())},
            "match_count_median": statistics.median(row["match_count"] for row in subset),
            "detector_latency_seconds_median": statistics.median(
                row["detector_latency_seconds"] for row in subset
            ),
        })
    summary = {
        "schema": "v49-stage3-wam-inference-final-1",
        "cases": len(rows),
        "fresh_inference_calls": sum(shard["inference_calls"] for shard in shards),
        "fresh_exact_integer_checks": exact_checks,
        "unique_pixel_keys": len({row["pixel_key"] for row in rows}),
        "duplicate_pixel_cases": len(rows) - len({row["pixel_key"] for row in rows}),
        "rows_sha256": sha256_file(merged_path),
        "pixel_rows_sha256": sha256_file(experiment / "rows.jsonl"),
        "model_params_sha256": shards[0]["model_params_sha256"],
        "checkpoint_sha256": shards[0]["checkpoint_sha256"],
        "shards": shards,
        "aggregates": aggregates,
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_json(summary_path, summary)
    atomic_json(output / "artifact_hashes.json", {
        "rows.jsonl": sha256_file(merged_path),
        "summary.json": sha256_file(summary_path),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
