#!/usr/bin/env python3
"""Merge and verify the preregistered affine pixel shards."""
from __future__ import annotations

import argparse
import hashlib
import json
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
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    registry = load_json(args.registry.resolve(strict=True))
    config = load_json(args.config.resolve(strict=True))
    merged = experiment / "rows.jsonl"
    summary_path = experiment / "pixel_summary.json"
    if merged.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite affine final artifacts")
    parts = [experiment / f"rows.part-{index:03d}.jsonl" for index in range(args.num_shards)]
    summaries = [load_json(experiment / f"summary.part-{index:03d}.json") for index in range(args.num_shards)]
    rows = [row for path in parts for row in load_jsonl(path)]
    expected = len(registry) * len(config["conditions"])
    if len(rows) != expected or len({row["case_id"] for row in rows}) != expected:
        raise RuntimeError(f"expected {expected} unique affine cases")
    for row in rows:
        pixel = experiment / row["output_relpath"]
        projection = experiment / row["projection_relpath"]
        if sha256_file(pixel) != row["output_sha256"] or sha256_file(projection) != row["projection_sha256"]:
            raise RuntimeError(f"artifact changed: {row['case_id']}")
        key, image = decoded_rgb_key(pixel)
        if image != {"width": row["width"], "height": row["height"], "mode": "RGB"}:
            raise RuntimeError(f"invalid decoded image: {row['case_id']}")
        with np.load(projection, allow_pickle=False) as arrays:
            declared = arrays["declared_projected_mask64"]
            oracle = arrays["oracle_projected_mask64"]
        if declared.shape != (64, 64) or oracle.shape != (64, 64):
            raise RuntimeError(f"invalid projection: {row['case_id']}")
        row["pixel_key"] = key
    with merged.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["case_id"]):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "schema": "v49-stage3-affine-pixels-final-1",
        "records": len(rows),
        "sources": len(registry),
        "conditions": len(config["conditions"]),
        "max_retention_abs_delta": max(row["retention_abs_delta"] for row in rows),
        "min_projection_iou": min(row["projection_iou"] for row in rows),
        "median_projection_iou": float(np.median([row["projection_iou"] for row in rows])),
        "rows_sha256": sha256_file(merged),
        "registry_sha256": sha256_file(args.registry),
        "config_sha256": sha256_file(args.config),
        "shard_summaries": summaries,
        "acceptance_passed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
