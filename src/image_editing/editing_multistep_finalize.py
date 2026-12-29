#!/usr/bin/env python3
"""Merge and verify Stage 3 multistep pixel shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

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
        raise FileExistsError("refusing to overwrite multistep final artifacts")
    rows = [
        row
        for index in range(args.num_shards)
        for row in load_jsonl(experiment / f"rows.part-{index:03d}.jsonl")
    ]
    expected_records = len(registry) * len(config["sequences"])
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique multistep records")
    for row in rows:
        pixel = experiment / row["output_relpath"]
        if sha256_file(pixel) != row["output_sha256"]:
            raise RuntimeError(f"pixel changed: {row['case_id']}")
        key, image = decoded_rgb_key(pixel)
        if [image["width"], image["height"]] != row["output_size_px"]:
            raise RuntimeError(f"size changed: {row['case_id']}")
        row["pixel_key"] = key
    with merged.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["case_id"]):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "schema": "v49-stage3-multistep-pixels-final-1",
        "records": len(rows),
        "sources": len(registry),
        "conditions": dict(Counter(row["condition"] for row in rows)),
        "rows_sha256": sha256_file(merged),
        "registry_sha256": sha256_file(args.registry),
        "config_sha256": sha256_file(args.config),
        "acceptance_passed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
