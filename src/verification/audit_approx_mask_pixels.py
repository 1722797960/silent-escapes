"""Independently audit v54 approximate-mask LaMa pixels."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from approx_mask_common import (
    DEFAULT_CONFIG,
    load_config,
    locked_rows,
    mask_conditions,
    overlap_metrics,
)
from generation_common import ROOT, atomic_write_json, read_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-shards", type=int, default=3)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    rows = locked_rows(config)
    if args.limit is not None:
        rows = rows[: args.limit]
    input_root = (
        args.input_root.resolve()
        if args.input_root is not None
        else (ROOT / config["output_root"] / "pixels").resolve()
    )
    output = (
        args.output.resolve()
        if args.output is not None
        else (ROOT / config["output_root"] / "audits/pixel_audit.json").resolve()
    )

    summaries = sorted(input_root.glob("_summary_shard-*.json"))
    if len(summaries) != args.expected_shards:
        raise RuntimeError(f"expected {args.expected_shards} generation summaries")
    if sum(int(read_json(path)["shard_sources"]) for path in summaries) != len(rows):
        raise RuntimeError("generation summaries do not cover the frozen cohort")

    counts: Counter[str] = Counter()
    conditions: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    stratum_sources: dict[str, set[str]] = defaultdict(set)
    output_hashes: list[str] = []
    max_metric_error = 0.0
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = (ROOT / config["inputs"]["regional_wam_dir"] / generator).resolve()
        mask_dir = (ROOT / config["inputs"]["mask_dir"] / generator).resolve()
        source_path = wam_dir / f"{source_id}.png"
        mask_path = mask_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        source_hash = sha256_file(source_path)
        mask_hash = sha256_file(mask_path)
        with Image.open(source_path) as image:
            source = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as image:
            signed_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127

        exact_dir = (ROOT / config["inputs"]["exact_inpainting_dir"] / generator).resolve()
        exact_path = exact_dir / f"{source_id}.png"
        exact_meta = read_json(exact_dir / f"{source_id}.json")
        if exact_meta["output_sha256"] != sha256_file(exact_path):
            raise RuntimeError(f"exact output hash mismatch: {source_id}")
        with Image.open(exact_path) as image:
            exact = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if not np.array_equal(exact[~signed_mask], source[~signed_mask]):
            raise RuntimeError(f"exact output changed outside signed mask: {source_id}")
        counts["exact_outputs_verified"] += 1

        for condition, edit_mask, parameters in mask_conditions(
            signed_mask, config, include_exact=False
        ):
            case_dir = input_root / generator / source_id
            image_path = case_dir / f"{condition}.png"
            metadata_path = case_dir / f"{condition}.json"
            if not image_path.exists() or not metadata_path.exists():
                raise RuntimeError(f"missing approximate-mask output: {source_id}/{condition}")
            metadata = read_json(metadata_path)
            expected = {
                "source_id": source_id,
                "generator": generator,
                "split": row["split"],
                "condition": condition,
                "parameters": parameters,
                "regional_wam_sha256": source_hash,
                "signed_mask_sha256": mask_hash,
                "payload_hash_sha256": wam_meta["payload_hash_sha256"],
                "lama_commit": config["models"]["lama_commit"],
                "lama_checkpoint_sha256": config["models"]["lama_checkpoint_sha256"],
            }
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise RuntimeError(f"{source_id}/{condition}: metadata mismatch for {key}")
            image_hash = sha256_file(image_path)
            if metadata.get("output_sha256") != image_hash:
                raise RuntimeError(f"{source_id}/{condition}: output hash mismatch")
            with Image.open(image_path) as image:
                if image.mode != "RGB" or image.size != (source.shape[1], source.shape[0]):
                    raise RuntimeError(f"{source_id}/{condition}: invalid PNG geometry")
                result = np.asarray(image, dtype=np.uint8)
            if not np.array_equal(result[~edit_mask], source[~edit_mask]):
                raise RuntimeError(f"{source_id}/{condition}: pixels changed outside edit mask")
            observed = overlap_metrics(signed_mask, edit_mask)
            for key, value in observed.items():
                stored = metadata.get(key)
                if isinstance(value, int):
                    if int(stored) != value:
                        raise RuntimeError(f"{source_id}/{condition}: {key} mismatch")
                else:
                    error = abs(float(stored) - value)
                    max_metric_error = max(max_metric_error, error)
                    if not math.isclose(float(stored), value, rel_tol=0.0, abs_tol=1e-15):
                        raise RuntimeError(f"{source_id}/{condition}: {key} mismatch")
            if int(metadata["outside_edit_mask_diff_max"]) != 0:
                raise RuntimeError(f"{source_id}/{condition}: outside-mask invariant failed")
            counts["nonexact_outputs_verified"] += 1
            counts["outside_mask_exact"] += 1
            conditions[condition] += 1
            strata[generator]["cases_verified"] += 1
            stratum_sources[generator].add(source_id)
            output_hashes.append(image_hash)

    expected_cases = len(rows) * 20
    if counts["nonexact_outputs_verified"] != expected_cases:
        raise RuntimeError("pixel audit case count mismatch")
    if set(conditions.values()) != {len(rows)} or len(conditions) != 20:
        raise RuntimeError("pixel audit condition coverage mismatch")
    actual_metadata = list(input_root.glob("*/*/*.json"))
    if len(actual_metadata) != expected_cases:
        raise RuntimeError(
            f"unexpected metadata inventory: expected {expected_cases}, found {len(actual_metadata)}"
        )

    payload = {
        "audit": "v54_approx_mask_pixel_audit_v1",
        "status": "pass",
        "config_sha256": sha256_file(config_path),
        "source_count": len(rows),
        "condition_count": len(conditions),
        "case_count": expected_cases,
        "counts": dict(sorted(counts.items())),
        "condition_counts": dict(sorted(conditions.items())),
        "strata": {
            key: {"source_count": len(stratum_sources[key]), **dict(sorted(value.items()))}
            for key, value in sorted(strata.items())
        },
        "unique_output_hashes": len(set(output_hashes)),
        "duplicate_output_cases": len(output_hashes) - len(set(output_hashes)),
        "max_overlap_metric_abs_error": max_metric_error,
        "generation_summary_sha256": {path.name: sha256_file(path) for path in summaries},
    }
    atomic_write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
