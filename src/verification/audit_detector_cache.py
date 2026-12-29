"""Independently audit frozen v54 WAM detector caches."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_INPUT = ROOT / "artifacts/detector_outputs/holdout"
DEFAULT_AUDIT_ROOT = ROOT / "audit/integrity_checks/holdout"
EDIT_CONDITIONS = (
    "identity_resave",
    "jpeg_q90",
    "resize_90",
    "safe_crop_1pct",
    "honest_centered_crop_20pct_per_side",
    "mask_aware_crop_rho_0.40",
)
CONDITIONS = ("source_regional_wam", "clean_negative", *EDIT_CONDITIONS, "exact_mask_lama_inpainting")


def input_for(config: dict, split: str, generator: str, source_id: str, condition: str) -> Path:
    if condition == "source_regional_wam":
        return (ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.png").resolve()
    if condition == "clean_negative":
        return (ROOT / config["inputs"]["source_dirs"][generator] / f"{source_id}.png").resolve()
    if condition in EDIT_CONDITIONS:
        return (ROOT / "artifacts/edited_images/standard" / split / condition / generator / f"{source_id}.png").resolve()
    if condition == "exact_mask_lama_inpainting":
        return (ROOT / "artifacts/edited_images/inpainting" / split / generator / f"{source_id}.png").resolve()
    raise ValueError(condition)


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
    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == args.split]
    rows.sort(key=lambda row: int(row["global_index"]))
    if args.recovery_set:
        from recovery_selection import check_selection
        rows=check_selection(rows,args.recovery_set)
    if args.limit is not None:
        rows = rows[: args.limit]
    input_dir = args.input_root.resolve() / args.split
    detector = config["detector"]
    match_threshold = int(detector["fixed_payload_match_bits"])
    counts: Counter[str] = Counter()
    condition_counts: dict[str, Counter[str]] = defaultdict(Counter)
    generator_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cache_hashes: list[str] = []

    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_meta = read_json(
            ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json"
        )
        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)
        for condition in CONDITIONS:
            directory = input_dir / condition / generator
            cache_path = directory / f"{source_id}.npz"
            metadata_path = directory / f"{source_id}.json"
            if not cache_path.exists() or not metadata_path.exists():
                raise RuntimeError(f"missing cache: {source_id}/{condition}")
            metadata = read_json(metadata_path)
            input_hash = sha256_file(input_for(config, args.split, generator, source_id, condition))
            cache_hash = sha256_file(cache_path)
            expected = {
                "source_id": source_id,
                "generator": generator,
                "split": args.split,
                "condition": condition,
                "input_sha256": input_hash,
                "reference_bits": reference.tolist(),
                "checkpoint_sha256": detector["wam_checkpoint_sha256"],
                "params_sha256": detector["wam_params_sha256"],
                "cache_sha256": cache_hash,
                "spatial_probability_storage_dtype": "float32",
            }
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise RuntimeError(f"{source_id}/{condition}: metadata mismatch for {key}")
            with np.load(cache_path) as cached:
                decoded = cached["decoded_bits"]
                spatial = cached["spatial_probability"]
            if decoded.shape != (32,) or decoded.dtype != np.uint8 or not set(np.unique(decoded)).issubset({0, 1}):
                raise RuntimeError(f"{source_id}/{condition}: invalid decoded bits")
            if spatial.shape != (256, 256) or spatial.dtype != np.float32 or not np.isfinite(spatial).all():
                raise RuntimeError(f"{source_id}/{condition}: invalid spatial cache")
            if float(spatial.min()) < 0.0 or float(spatial.max()) > 1.0:
                raise RuntimeError(f"{source_id}/{condition}: probability outside [0,1]")
            matched = int((decoded == reference).sum())
            if metadata.get("decoded_bits") != decoded.astype(int).tolist():
                raise RuntimeError(f"{source_id}/{condition}: decoded-bit metadata mismatch")
            if int(metadata.get("matched_bits")) != matched:
                raise RuntimeError(f"{source_id}/{condition}: match-count mismatch")
            if list(metadata.get("spatial_probability_shape")) != [256, 256]:
                raise RuntimeError(f"{source_id}/{condition}: spatial-shape metadata mismatch")
            counts["verified_cases"] += 1
            condition_counts[condition]["total"] += 1
            condition_counts[condition]["payload_match_ge_threshold"] += int(matched >= match_threshold)
            generator_counts[f"{generator}/{condition}"]["total"] += 1
            generator_counts[f"{generator}/{condition}"]["payload_match_ge_threshold"] += int(matched >= match_threshold)
            cache_hashes.append(cache_hash)

    expected_ids = {row["source_id"] for row in rows}
    for condition in CONDITIONS:
        actual = {
            path.stem
            for generator in config["inputs"]["source_dirs"]
            for path in (input_dir / condition / generator).glob("*.json")
        }
        if actual != expected_ids:
            raise RuntimeError(f"{condition}: cache metadata ID coverage mismatch")
    summaries = []
    for shard in range(args.num_shards):
        path = input_dir / f"_summary_shard-{shard:02d}-of-{args.num_shards:02d}.json"
        if args.num_shards==1:path=path.with_name("_summary.json")
        summary = read_json(path)
        if summary.get("shard_sources") != len(rows[shard :: args.num_shards]):
            raise RuntimeError(f"invalid shard summary: {path}")
        summaries.append(summary)

    duplicates = {key: value for key, value in Counter(cache_hashes).items() if value > 1}
    payload = {
        "audit": "v54_detector_cache_audit_v1",
        "status": "pass",
        "split": args.split,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_count": len(rows),
        "case_count": len(rows) * len(CONDITIONS),
        "conditions": list(CONDITIONS),
        "fixed_payload_match_bits": match_threshold,
        "counts": dict(sorted(counts.items())),
        "condition_counts": {key: dict(sorted(value.items())) for key, value in sorted(condition_counts.items())},
        "generator_condition_counts": {key: dict(sorted(value.items())) for key, value in sorted(generator_counts.items())},
        "unique_cache_hashes": len(set(cache_hashes)),
        "duplicate_cache_hashes": duplicates,
        "shard_summaries": summaries,
    }
    audit_path = args.audit_root.resolve() / f"detector_cache_{args.split}.json"
    if args.recovery_set:payload["recovery_set"]=args.recovery_set
    atomic_write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
