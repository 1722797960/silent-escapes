"""Independently audit exact-mask LaMa outputs for v54."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_INPUT = ROOT / "artifacts/edited_images/inpainting"
DEFAULT_AUDIT_ROOT = ROOT / "audit/integrity_checks/holdout"
CONDITION = "exact_mask_lama_inpainting"


def summarize(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "min": float(array.min()),
        "median": float(np.median(array)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument("--split", choices=["calibration", "locked_test"], required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--recovery-set",choices=["first","calibration"],default=None)
    args = parser.parse_args()
    if args.num_shards<1:parser.error("num-shards must be positive")
    if args.recovery_set and (getattr(args,"limit",None) is not None or getattr(args,"split","calibration")!="calibration"):parser.error("requires calibration without limit")

    config_path = args.config.resolve()
    config = read_json(config_path)
    settings = config["conditions"][CONDITION]
    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == args.split]
    rows.sort(key=lambda row: int(row["global_index"]))
    if args.recovery_set:
        from recovery_selection import check_selection
        rows=check_selection(rows,args.recovery_set)
    if args.limit is not None:
        rows = rows[: args.limit]
    expected_ids = {row["source_id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise RuntimeError("duplicate source IDs")
    input_dir = args.input_root.resolve() / args.split

    counts: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    coverage: dict[str, list[float]] = defaultdict(list)
    latency: dict[str, list[float]] = defaultdict(list)
    hashes: list[str] = []
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = (ROOT / config["inputs"]["regional_wam_dir"] / generator).resolve()
        mask_dir = (ROOT / config["inputs"]["mask_dir"] / generator).resolve()
        wam_path = wam_dir / f"{source_id}.png"
        mask_path = mask_dir / f"{source_id}.png"
        output_path = input_dir / generator / f"{source_id}.png"
        metadata_path = input_dir / generator / f"{source_id}.json"
        if not output_path.exists() or not metadata_path.exists():
            raise RuntimeError(f"missing LaMa output: {source_id}")
        metadata = read_json(metadata_path)
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        wam_hash = sha256_file(wam_path)
        mask_hash = sha256_file(mask_path)
        output_hash = sha256_file(output_path)
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": args.split,
            "condition": CONDITION,
            "regional_wam_sha256": wam_hash,
            "mask_sha256": mask_hash,
            "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            "lama_commit": settings["lama_commit"],
            "checkpoint_sha256": settings["checkpoint_sha256"],
            "mask_dilation_pixels": 0,
            "output_sha256": output_hash,
            "changed_pixels_outside_mask": 0,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise RuntimeError(f"{source_id}: metadata mismatch for {key}")
        with Image.open(wam_path) as image:
            watermarked = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        with Image.open(output_path) as image:
            if image.size != (1024, 1024) or image.mode != "RGB":
                raise RuntimeError(f"{source_id}: invalid LaMa output geometry")
            output = np.asarray(image, dtype=np.uint8)
        if not np.array_equal(output[~mask], watermarked[~mask]):
            raise RuntimeError(f"{source_id}: outside-mask pixel changed")
        changed_inside = int(np.any(output[mask] != watermarked[mask], axis=1).sum())
        if changed_inside == 0 or changed_inside != int(metadata["changed_pixels_inside_mask"]):
            raise RuntimeError(f"{source_id}: invalid changed-inside count")
        measured_coverage = float(mask.mean())
        if not math.isclose(float(metadata["mask_coverage"]), measured_coverage, rel_tol=0.0, abs_tol=1e-15):
            raise RuntimeError(f"{source_id}: coverage mismatch")
        if float(metadata["region_retention_full_resolution"]) != 1.0:
            raise RuntimeError(f"{source_id}: exact-mask inpainting changed region retention")
        counts["verified_outputs"] += 1
        counts["outside_pixel_exact"] += 1
        strata[f"{generator}/{args.split}"]["verified"] += 1
        coverage[generator].append(measured_coverage)
        latency[generator].append(float(metadata["inference_seconds"]))
        hashes.append(output_hash)

    actual_ids = {
        path.stem
        for generator in config["inputs"]["source_dirs"]
        for path in (input_dir / generator).glob("*.json")
    }
    if actual_ids != expected_ids:
        raise RuntimeError("LaMa metadata ID coverage mismatch")
    summaries = []
    for shard in range(args.num_shards):
        path = input_dir / f"_summary_shard-{shard:02d}-of-{args.num_shards:02d}.json"
        if args.num_shards==1:path=path.with_name("_summary.json")
        summary = read_json(path)
        if summary.get("shard_sources") != len(rows[shard :: args.num_shards]):
            raise RuntimeError(f"invalid shard summary: {path}")
        summaries.append(summary)

    duplicates = {key: value for key, value in Counter(hashes).items() if value > 1}
    payload = {
        "audit": "v54_lama_condition_audit_v1",
        "status": "pass",
        "split": args.split,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_count": len(rows),
        "counts": dict(sorted(counts.items())),
        "strata": {key: dict(sorted(value.items())) for key, value in sorted(strata.items())},
        "coverage_by_generator": {key: summarize(value) for key, value in sorted(coverage.items())},
        "inference_seconds_by_generator": {key: summarize(value) for key, value in sorted(latency.items())},
        "unique_output_hashes": len(set(hashes)),
        "duplicate_output_hashes": duplicates,
        "shard_summaries": summaries,
    }
    audit_path = args.audit_root.resolve() / f"lama_{args.split}.json"
    if args.recovery_set:payload["recovery_set"]=args.recovery_set
    atomic_write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
