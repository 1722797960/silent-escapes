"""Independently audit the formal v54 SAM-mask cohort."""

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


DEFAULT_CONFIG = ROOT / "configs/watermarking.json"
DEFAULT_MASK_DIR = ROOT / "datasets/masks/extension"
DEFAULT_AUDIT = ROOT / "audit/integrity_checks/holdout/sam_mask_audit.json"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["global_index"]))
    if len(rows) != 600:
        raise RuntimeError(f"expected 600 manifest rows, found {len(rows)}")
    if len({row["source_id"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate source ID in manifest")
    return rows


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "q1": None, "median": None, "q3": None, "max": None, "mean": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "min": float(array.min()),
        "q1": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q3": float(np.quantile(array, 0.75)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--recovery-set",choices=["first","calibration"],default=None)
    parser.add_argument("--num-shards",type=int,default=3)
    args = parser.parse_args()
    if args.num_shards<1:parser.error("num-shards must be positive")
    if args.recovery_set and (getattr(args,"limit",None) is not None or getattr(args,"split","calibration")!="calibration"):parser.error("requires calibration without limit")

    config_path = args.config.resolve()
    mask_dir = args.mask_dir.resolve()
    audit_path = args.audit_path.resolve()
    config = read_json(config_path)
    manifest_path = (ROOT / config["source_manifest"]).resolve()
    rows = load_manifest(manifest_path)
    if args.recovery_set:
        from recovery_selection import check_selection
        rows=check_selection(rows,args.recovery_set)

    expected_ids = {row["source_id"] for row in rows}
    actual_metadata = {
        path.stem
        for generator in config["source_dirs"]
        for path in (mask_dir / generator).glob("*.json")
    }
    missing = sorted(expected_ids - actual_metadata)
    unexpected = sorted(actual_metadata - expected_ids)
    if missing or unexpected:
        raise RuntimeError(f"mask metadata coverage mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    counts: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    area_by_generator: dict[str, list[float]] = defaultdict(list)
    area_by_split: dict[str, list[float]] = defaultdict(list)
    mask_hashes: list[str] = []
    out_of_band: list[dict[str, object]] = []
    ineligible: list[str] = []
    low, high = map(float, config["sam"]["preferred_area_fraction"])

    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        split = row["split"]
        source_dir = (ROOT / config["source_dirs"][generator]).resolve()
        source_path = source_dir / f"{source_id}.png"
        source_meta_path = source_dir / f"{source_id}.json"
        metadata_path = mask_dir / generator / f"{source_id}.json"
        mask_path = mask_dir / generator / f"{source_id}.png"

        source_meta = read_json(source_meta_path)
        metadata = read_json(metadata_path)
        source_hash = sha256_file(source_path)
        for key, value in {
            "source_id": source_id,
            "generator": generator,
            "split": split,
            "source_image_sha256": source_hash,
        }.items():
            if metadata.get(key) != value:
                raise RuntimeError(f"{source_id}: metadata mismatch for {key}")
        if source_meta.get("image_sha256") != source_hash:
            raise RuntimeError(f"{source_id}: source sidecar hash mismatch")

        with Image.open(source_path) as image:
            image.load()
            if image.size != (1024, 1024) or image.mode != "RGB":
                raise RuntimeError(f"{source_id}: invalid source image")
        counts["metadata"] += 1
        key = f"{generator}/{split}"
        strata[key]["total"] += 1

        eligible = bool(metadata.get("eligible"))
        mode = str(metadata.get("selection_mode"))
        modes[mode] += 1
        if not eligible:
            if mask_path.exists():
                raise RuntimeError(f"{source_id}: ineligible source has a mask")
            if metadata.get("mask_sha256") is not None or metadata.get("area_fraction") is not None:
                raise RuntimeError(f"{source_id}: ineligible metadata contains mask values")
            counts["ineligible"] += 1
            strata[key]["ineligible"] += 1
            ineligible.append(source_id)
            continue

        if not mask_path.exists():
            raise RuntimeError(f"{source_id}: eligible source has no mask")
        mask_hash = sha256_file(mask_path)
        if metadata.get("mask_sha256") != mask_hash:
            raise RuntimeError(f"{source_id}: mask hash mismatch")
        with Image.open(mask_path) as image:
            image.load()
            if image.size != (1024, 1024) or image.mode != "L":
                raise RuntimeError(f"{source_id}: invalid mask geometry or mode")
            array = np.asarray(image)
        unique = set(np.unique(array).tolist())
        if not unique.issubset({0, 255}) or 255 not in unique:
            raise RuntimeError(f"{source_id}: mask is not nonempty binary data")
        area = float(np.count_nonzero(array == 255) / array.size)
        recorded_area = float(metadata["area_fraction"])
        if not math.isclose(area, recorded_area, rel_tol=0.0, abs_tol=1.0 / array.size):
            raise RuntimeError(f"{source_id}: area mismatch ({area} != {recorded_area})")
        if int(metadata.get("num_masks", 0)) < 1:
            raise RuntimeError(f"{source_id}: eligible source records no SAM candidate")
        if mode.startswith("band_") and not low <= area <= high:
            raise RuntimeError(f"{source_id}: band mode has out-of-band area {area}")
        is_out = not low <= area <= high
        if is_out and not mode.startswith("closest_to_target_out_of_band"):
            raise RuntimeError(f"{source_id}: unrecorded out-of-band selection")
        if is_out:
            out_of_band.append({"source_id": source_id, "generator": generator, "split": split, "area_fraction": area, "selection_mode": mode})

        counts["eligible"] += 1
        counts["mask_png"] += 1
        strata[key]["eligible"] += 1
        area_by_generator[generator].append(area)
        area_by_split[split].append(area)
        mask_hashes.append(mask_hash)

    summaries = []
    for shard in range(args.num_shards):
        path = mask_dir / f"_summary_shard-{shard:02d}-of-{args.num_shards:02d}.json"
        if args.num_shards==1:path=path.with_name("_summary.json")
        if not path.exists():
            raise RuntimeError(f"missing shard summary: {path}")
        summary = read_json(path)
        if summary.get("shard_index") != shard or summary.get("shard_rows") != len(rows[shard::args.num_shards]):
            raise RuntimeError(f"invalid shard summary: {path}")
        summaries.append(summary)
    if sum(int(item["eligible"]) for item in summaries) != counts["eligible"]:
        raise RuntimeError("shard eligible totals disagree with independent audit")

    duplicate_hashes = {key: value for key, value in Counter(mask_hashes).items() if value > 1}
    payload = {
        "audit": "v54_sam_mask_audit_v1",
        "status": "pass",
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "expected_sources": len(rows),
        "counts": dict(sorted(counts.items())),
        "strata": {key: dict(sorted(value.items())) for key, value in sorted(strata.items())},
        "selection_modes": dict(sorted(modes.items())),
        "preferred_area_fraction": [low, high],
        "out_of_band_count": len(out_of_band),
        "out_of_band": out_of_band,
        "ineligible_source_ids": ineligible,
        "area_by_generator": {key: summarize(value) for key, value in sorted(area_by_generator.items())},
        "area_by_split": {key: summarize(value) for key, value in sorted(area_by_split.items())},
        "unique_mask_hashes": len(set(mask_hashes)),
        "duplicate_mask_hashes": duplicate_hashes,
        "shard_summaries": summaries,
    }
    if args.recovery_set:payload["recovery_set"]=args.recovery_set
    atomic_write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
