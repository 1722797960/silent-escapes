"""Independently audit deterministic regional-WAM embedding outputs for v54."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/watermarking.json"
DEFAULT_MASK_DIR = ROOT / "datasets/masks/extension"
DEFAULT_INPUT = ROOT / "artifacts/watermarked_images/extension"
DEFAULT_AUDIT = ROOT / "audit/integrity_checks/holdout/regional_wam_audit.json"


def derive_payload(domain: str, source_id: str, bits: int) -> tuple[list[int], str, str]:
    digest = hashlib.sha256(f"{domain}|{source_id}".encode("utf-8")).digest()
    payload = [int((digest[index // 8] >> (7 - index % 8)) & 1) for index in range(bits)]
    bitstring = "".join(str(bit) for bit in payload)
    return payload, bitstring, hashlib.sha256(bitstring.encode("ascii")).hexdigest()


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None, "mean": None}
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
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--recovery-set",choices=["first","calibration"],default=None)
    args = parser.parse_args()
    if args.num_shards<1:parser.error("num-shards must be positive")
    if args.recovery_set and (getattr(args,"limit",None) is not None or getattr(args,"split","calibration")!="calibration"):parser.error("requires calibration without limit")

    config_path = args.config.resolve()
    mask_dir = args.mask_dir.resolve()
    input_dir = args.input_dir.resolve()
    audit_path = args.audit_path.resolve()
    config = read_json(config_path)
    manifest_path = (ROOT / config["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["global_index"]))
    if args.recovery_set:
        from recovery_selection import check_selection
        rows=check_selection(rows,args.recovery_set)
    if args.limit is not None:
        rows = rows[: args.limit]
    expected_ids = {row["source_id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise RuntimeError("duplicate source ID in audit selection")

    actual_ids = {
        path.stem
        for generator in config["source_dirs"]
        for path in (input_dir / generator).glob("*.json")
    }
    missing = sorted(expected_ids - actual_ids)
    unexpected = sorted(actual_ids - expected_ids)
    if missing or unexpected:
        raise RuntimeError(f"WAM metadata coverage mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    settings = config["wam"]
    domain = str(settings["payload_domain_separator"])
    bits = int(settings["payload_bits"])
    grid = tuple(map(int, settings["signed_mask_grid"]))
    counts: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    psnr: dict[str, list[float]] = defaultdict(list)
    image_mse: dict[str, list[float]] = defaultdict(list)
    regional_mse: dict[str, list[float]] = defaultdict(list)
    output_hashes: list[str] = []
    payload_hashes: list[str] = []

    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        split = row["split"]
        source_dir = (ROOT / config["source_dirs"][generator]).resolve()
        source_path = source_dir / f"{source_id}.png"
        mask_path = mask_dir / generator / f"{source_id}.png"
        output_path = input_dir / generator / f"{source_id}.png"
        metadata_path = input_dir / generator / f"{source_id}.json"
        metadata = read_json(metadata_path)
        source_hash = sha256_file(source_path)
        mask_hash = sha256_file(mask_path)
        output_hash = sha256_file(output_path)
        payload, bitstring, payload_hash = derive_payload(domain, source_id, bits)
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": split,
            "source_image_sha256": source_hash,
            "mask_sha256": mask_hash,
            "payload_bits": payload,
            "payload_bitstring": bitstring,
            "payload_hash_sha256": payload_hash,
            "watermarked_image_sha256": output_hash,
            "changed_pixels_outside_mask": 0,
            "embedding_algorithm": "wam_mit_regional",
            "checkpoint_sha256": settings["checkpoint_sha256"],
            "params_sha256": settings["params_sha256"],
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise RuntimeError(f"{source_id}: metadata mismatch for {key}")

        with Image.open(source_path) as image:
            source = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        with Image.open(output_path) as image:
            if image.size != (1024, 1024) or image.mode != "RGB":
                raise RuntimeError(f"{source_id}: invalid WAM output image")
            output = np.asarray(image, dtype=np.uint8)
        if not np.array_equal(output[~mask], source[~mask]):
            raise RuntimeError(f"{source_id}: changed pixel outside signed mask")
        changed_inside = int(np.any(output[mask] != source[mask], axis=1).sum())
        if changed_inside != int(metadata["changed_pixels_inside_mask"]) or changed_inside == 0:
            raise RuntimeError(f"{source_id}: changed-inside count mismatch or zero")

        delta = (output.astype(np.float64) - source.astype(np.float64)) / 255.0
        measured_image_mse = float(np.mean(delta * delta))
        measured_regional_mse = float(np.mean(delta[mask] * delta[mask]))
        measured_psnr = float(-10.0 * math.log10(measured_image_mse))
        for name, measured in {
            "image_mse": measured_image_mse,
            "regional_mse": measured_regional_mse,
            "image_psnr_db": measured_psnr,
            "mask_coverage": float(mask.mean()),
        }.items():
            if not math.isclose(float(metadata[name]), measured, rel_tol=1e-12, abs_tol=1e-15):
                raise RuntimeError(f"{source_id}: metric mismatch for {name}")

        small = Image.fromarray(mask.astype(np.uint8) * 255, "L").resize(grid, Image.Resampling.BILINEAR)
        packed = np.packbits((np.asarray(small) > 127).astype(np.uint8).reshape(-1)).tobytes()
        if base64.b64encode(packed).decode("ascii") != metadata.get("bitmap64"):
            raise RuntimeError(f"{source_id}: bitmap64 mismatch")
        if hashlib.sha256(packed).hexdigest() != metadata.get("bitmap64_sha256"):
            raise RuntimeError(f"{source_id}: bitmap64 hash mismatch")

        counts["images"] += 1
        counts["metadata"] += 1
        counts["outside_pixel_exact"] += 1
        strata[f"{generator}/{split}"]["verified"] += 1
        psnr[generator].append(measured_psnr)
        image_mse[generator].append(measured_image_mse)
        regional_mse[generator].append(measured_regional_mse)
        output_hashes.append(output_hash)
        payload_hashes.append(payload_hash)

    summaries = []
    for shard in range(args.num_shards):
        path = input_dir / f"_summary_shard-{shard:02d}-of-{args.num_shards:02d}.json"
        if args.num_shards==1:path=path.with_name("_summary.json")
        if not path.exists():
            raise RuntimeError(f"missing shard summary: {path}")
        summary = read_json(path)
        expected_rows = len(rows[shard :: args.num_shards])
        if summary.get("shard_index") != shard or summary.get("shard_rows") != expected_rows:
            raise RuntimeError(f"invalid shard summary: {path}")
        summaries.append(summary)

    output_duplicates = {key: value for key, value in Counter(output_hashes).items() if value > 1}
    payload_duplicates = {key: value for key, value in Counter(payload_hashes).items() if value > 1}
    payload = {
        "audit": "v54_regional_wam_audit_v1",
        "status": "pass",
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "expected_sources": len(rows),
        "counts": dict(sorted(counts.items())),
        "strata": {key: dict(sorted(value.items())) for key, value in sorted(strata.items())},
        "unique_output_hashes": len(set(output_hashes)),
        "duplicate_output_hashes": output_duplicates,
        "unique_payload_hashes": len(set(payload_hashes)),
        "duplicate_payload_hashes": payload_duplicates,
        "psnr_db_by_generator": {key: summarize(value) for key, value in sorted(psnr.items())},
        "image_mse_by_generator": {key: summarize(value) for key, value in sorted(image_mse.items())},
        "regional_mse_by_generator": {key: summarize(value) for key, value in sorted(regional_mse.items())},
        "shard_summaries": summaries,
    }
    if args.recovery_set:payload["recovery_set"]=args.recovery_set
    atomic_write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
