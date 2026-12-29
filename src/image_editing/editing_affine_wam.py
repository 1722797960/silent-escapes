#!/usr/bin/env python3
"""Run fresh WAM inference over the frozen v49 Stage 3 affine pixels."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from provenance_cache import decoded_rgb_key
from provenance_helpers import Detector


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_jsonl


from src.shared_io import sha256_file


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--expected-sources", type=int, default=200)
    parser.add_argument("--wam-repo", type=Path, default=ROOT / "third_party/watermark-anything")
    parser.add_argument("--params", type=Path, default=ROOT / "models/wam/params.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/wam/wam_mit.pth")
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("invalid shard id")
    experiment = args.experiment.resolve(strict=True)
    source_rows = load_jsonl(experiment / "rows.jsonl")
    expected_records = args.expected_sources * 10
    if len(source_rows) != expected_records:
        raise RuntimeError(f"expected {expected_records} finalized affine pixels")
    shard = [row for ordinal, row in enumerate(source_rows) if ordinal % args.num_shards == args.shard_id]
    output = experiment / "wam"
    arrays = output / "probabilities"
    arrays.mkdir(parents=True, exist_ok=True)
    rows_path = output / f"rows.part-{args.shard_id:03d}.jsonl"
    summary_path = output / f"summary.part-{args.shard_id:03d}.json"
    if rows_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite an affine WAM shard")
    detector = Detector(
        wam_repo=args.wam_repo.resolve(strict=True),
        params=args.params.resolve(strict=True),
        checkpoint=args.checkpoint.resolve(strict=True),
        device=args.device,
    )
    started = datetime.now(timezone.utc).isoformat()
    for ordinal, row in enumerate(shard, start=1):
        pixel_path = experiment / row["output_relpath"]
        if sha256_file(pixel_path) != row["output_sha256"]:
            raise RuntimeError(f"pixel changed: {row['case_id']}")
        pixel_key, image = decoded_rgb_key(pixel_path)
        if pixel_key != row["pixel_key"]:
            raise RuntimeError(f"decoded pixel key changed: {row['case_id']}")
        started_call = time.perf_counter()
        decoded_bits, probability = detector.run(pixel_path)
        latency = time.perf_counter() - started_call
        probability_path = arrays / f"{row['case_id']}.npz"
        if probability_path.exists():
            raise FileExistsError(probability_path)
        with probability_path.open("wb") as handle:
            np.savez_compressed(handle, spatial_probability=probability.astype(np.float32))
        reference = row["message_bits"]
        match_count = sum(a == b for a, b in zip(reference, decoded_bits))
        append_jsonl(
            rows_path,
            {
                "case_id": row["case_id"],
                "source_index": row["source_index"],
                "condition": row["condition"],
                "pixel_key": pixel_key,
                "image": image,
                "reference_bits": reference,
                "decoded_bits": decoded_bits,
                "match_count": match_count,
                "detector_latency_seconds": latency,
                "probability_relpath": str(probability_path.relative_to(experiment)),
                "probability_sha256": sha256_file(probability_path),
                "probability_shape": list(probability.shape),
                "probability_dtype": "float32",
                "probability_min": float(probability.min()),
                "probability_max": float(probability.max()),
                "model_params_sha256": sha256_file(args.params),
                "checkpoint_sha256": sha256_file(args.checkpoint),
            },
        )
        if ordinal % 20 == 0 or ordinal == len(shard):
            print(f"affine WAM shard {args.shard_id}: {ordinal}/{len(shard)}", flush=True)
    summary = {
        "schema": "v49-stage3-affine-wam-1",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "device": args.device,
        "cases": len(shard),
        "inference_calls": len(shard),
        "pixel_rows_sha256": sha256_file(experiment / "rows.jsonl"),
        "model_params_sha256": sha256_file(args.params),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "script_sha256": sha256_file(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
