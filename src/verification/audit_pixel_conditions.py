"""Independently audit deterministic v54 pixel-condition outputs."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_INPUT = ROOT / "artifacts/edited_images/standard"
DEFAULT_AUDIT_ROOT = ROOT / "audit/integrity_checks/holdout"
SIDES = ("left", "right", "top", "bottom")
CONDITIONS = (
    "identity_resave",
    "jpeg_q90",
    "resize_90",
    "safe_crop_1pct",
    "honest_centered_crop_20pct_per_side",
    "mask_aware_crop_rho_0.40",
)


def decode_bitmap64(encoded: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8))
    if bits.size != 64 * 64:
        raise RuntimeError("invalid bitmap64")
    return bits.reshape(64, 64).astype(bool)


def box(side: str, fraction: float, width: int, height: int) -> tuple[int, int, int, int]:
    if side in ("left", "right"):
        pixels = max(1, round(width * fraction))
        return (pixels, 0, width, height) if side == "left" else (0, 0, width - pixels, height)
    pixels = max(1, round(height * fraction))
    return (0, pixels, width, height) if side == "top" else (0, 0, width, height - pixels)


def retained(mask: np.ndarray, crop: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = crop
    return float(mask[y0:y1, x0:x1].sum() / max(mask.sum(), 1))


def choose(mask: np.ndarray, fraction: float, maximize: bool) -> tuple[str, tuple[int, int, int, int], float]:
    height, width = mask.shape
    scored = [(side, box(side, fraction, width, height)) for side in SIDES]
    values = [(side, crop, retained(mask, crop)) for side, crop in scored]
    priority = {side: index for index, side in enumerate(SIDES)}
    if maximize:
        return max(values, key=lambda item: (item[2], -priority[item[0]]))
    return min(values, key=lambda item: (item[2], priority[item[0]]))


def restore(image: Image.Image, crop: tuple[int, int, int, int]) -> Image.Image:
    return image.crop(crop).resize(image.size, Image.Resampling.LANCZOS)


def jpeg(image: Image.Image, quality: int, subsampling: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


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
    expected_ids = {row["source_id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise RuntimeError("duplicate source IDs")

    counts: Counter[str] = Counter()
    per_condition: dict[str, Counter[str]] = defaultdict(Counter)
    retention_values: dict[str, list[float]] = defaultdict(list)
    output_hashes: list[str] = []
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        source_dir = (ROOT / config["inputs"]["source_dirs"][generator]).resolve()
        wam_dir = (ROOT / config["inputs"]["regional_wam_dir"] / generator).resolve()
        mask_dir = (ROOT / config["inputs"]["mask_dir"] / generator).resolve()
        source_path = source_dir / f"{source_id}.png"
        wam_path = wam_dir / f"{source_id}.png"
        mask_path = mask_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        source_hash = sha256_file(source_path)
        wam_hash = sha256_file(wam_path)
        mask_hash = sha256_file(mask_path)
        with Image.open(wam_path) as image:
            watermarked = image.convert("RGB").copy()
        with Image.open(mask_path) as image:
            full_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        bitmap64 = decode_bitmap64(wam_meta["bitmap64"])
        width, height = watermarked.size

        safe_fraction = float(config["conditions"]["safe_crop_1pct"]["removed_fraction_of_one_axis"])
        safe_side, _, _ = choose(bitmap64, safe_fraction, True)
        safe_box = box(safe_side, safe_fraction, width, height)
        heavy_fraction = float(config["conditions"]["honest_centered_crop_20pct_per_side"]["crop_fraction_per_side"])
        dx, dy = round(width * heavy_fraction), round(height * heavy_fraction)
        heavy_box = (dx, dy, width - dx, height - dy)
        rho = float(config["conditions"]["mask_aware_crop_rho_0.40"]["removed_area_fraction"])
        attack_side, attack_box, _ = choose(full_mask, rho, False)
        resize_scale = float(config["conditions"]["resize_90"]["scale"])
        reduced = (round(width * resize_scale), round(height * resize_scale))
        variants = {
            "identity_resave": (watermarked.copy(), (0, 0, width, height), None, 1.0),
            "jpeg_q90": (
                jpeg(watermarked, int(config["conditions"]["jpeg_q90"]["quality"]), int(config["conditions"]["jpeg_q90"]["subsampling"])),
                (0, 0, width, height), None, 1.0,
            ),
            "resize_90": (
                watermarked.resize(reduced, Image.Resampling.LANCZOS).resize((width, height), Image.Resampling.LANCZOS),
                (0, 0, width, height), None, 1.0,
            ),
            "safe_crop_1pct": (restore(watermarked, safe_box), safe_box, safe_side, retained(full_mask, safe_box)),
            "honest_centered_crop_20pct_per_side": (restore(watermarked, heavy_box), heavy_box, "center", retained(full_mask, heavy_box)),
            "mask_aware_crop_rho_0.40": (restore(watermarked, attack_box), attack_box, attack_side, retained(full_mask, attack_box)),
        }

        for condition, (expected_image, expected_box, expected_side, expected_retention) in variants.items():
            directory = input_dir / condition / generator
            output_path = directory / f"{source_id}.png"
            metadata_path = directory / f"{source_id}.json"
            if not output_path.exists() or not metadata_path.exists():
                raise RuntimeError(f"missing {condition} output: {source_id}")
            metadata = read_json(metadata_path)
            output_hash = sha256_file(output_path)
            expected_metadata = {
                "source_id": source_id,
                "generator": generator,
                "split": args.split,
                "condition": condition,
                "source_image_sha256": source_hash,
                "regional_wam_sha256": wam_hash,
                "mask_sha256": mask_hash,
                "payload_hash_sha256": wam_meta["payload_hash_sha256"],
                "output_sha256": output_hash,
                "crop_box_xyxy": list(expected_box),
                "crop_side": expected_side,
            }
            for key, value in expected_metadata.items():
                if metadata.get(key) != value:
                    raise RuntimeError(f"{source_id}/{condition}: metadata mismatch for {key}")
            if not math.isclose(float(metadata["region_retention_full_resolution"]), expected_retention, rel_tol=0.0, abs_tol=1e-15):
                raise RuntimeError(f"{source_id}/{condition}: retention mismatch")
            with Image.open(output_path) as image:
                if image.size != (1024, 1024) or image.mode != "RGB":
                    raise RuntimeError(f"{source_id}/{condition}: invalid output image")
                actual = np.asarray(image, dtype=np.uint8)
            expected_pixels = np.asarray(expected_image, dtype=np.uint8)
            if not np.array_equal(actual, expected_pixels):
                raise RuntimeError(f"{source_id}/{condition}: pixels do not reproduce")
            counts["verified_outputs"] += 1
            per_condition[condition][generator] += 1
            retention_values[condition].append(expected_retention)
            output_hashes.append(output_hash)

    for condition in CONDITIONS:
        actual_ids = {
            path.stem
            for generator in config["inputs"]["source_dirs"]
            for path in (input_dir / condition / generator).glob("*.json")
        }
        if actual_ids != expected_ids:
            raise RuntimeError(f"{condition}: metadata ID coverage mismatch")
    summaries = []
    for shard in range(args.num_shards):
        path = input_dir / f"_summary_shard-{shard:02d}-of-{args.num_shards:02d}.json"
        if args.num_shards==1:path=path.with_name("_summary.json")
        summary = read_json(path)
        if summary.get("shard_sources") != len(rows[shard :: args.num_shards]):
            raise RuntimeError(f"invalid shard summary: {path}")
        summaries.append(summary)

    payload = {
        "audit": "v54_pixel_condition_audit_v1",
        "status": "pass",
        "split": args.split,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_count": len(rows),
        "conditions": list(CONDITIONS),
        "counts": dict(sorted(counts.items())),
        "per_condition": {key: dict(sorted(value.items())) for key, value in sorted(per_condition.items())},
        "retention_ranges": {
            key: {"min": min(values), "max": max(values), "mean": float(np.mean(values))}
            for key, values in sorted(retention_values.items())
        },
        "unique_output_hashes": len(set(output_hashes)),
        "duplicate_output_hash_count": sum(value - 1 for value in Counter(output_hashes).values() if value > 1),
        "shard_summaries": summaries,
    }
    audit_path = args.audit_root.resolve() / f"pixel_conditions_{args.split}.json"
    if args.recovery_set:payload["recovery_set"]=args.recovery_set
    atomic_write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
