"""Generate deterministic non-inpainting v54 calibration/test pixel conditions."""

from __future__ import annotations

import argparse
import base64
import csv
import gc
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from generation_common import (
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    read_json,
    save_png_atomic,
    sha256_file,
)


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_OUTPUT = ROOT / "artifacts/edited_images/standard"
SIDES = ("left", "right", "top", "bottom")
CONDITIONS = (
    "identity_resave",
    "jpeg_q90",
    "resize_90",
    "safe_crop_1pct",
    "honest_centered_crop_20pct_per_side",
    "mask_aware_crop_rho_0.40",
)


def load_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    rows.sort(key=lambda row: int(row["global_index"]))
    expected = 200 if split == "calibration" else 400
    if len(rows) != expected or len({row["source_id"] for row in rows}) != expected:
        raise RuntimeError(f"invalid {split} manifest selection: {len(rows)} rows")
    return rows


def decode_bitmap64(encoded: str) -> np.ndarray:
    packed = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bits = np.unpackbits(packed)
    if bits.size != 64 * 64:
        raise RuntimeError(f"invalid bitmap64 length: {bits.size}")
    return bits.reshape(64, 64).astype(bool)


def crop_box(side: str, fraction: float, width: int, height: int) -> tuple[int, int, int, int]:
    if side in ("left", "right"):
        pixels = max(1, round(width * fraction))
        return (pixels, 0, width, height) if side == "left" else (0, 0, width - pixels, height)
    pixels = max(1, round(height * fraction))
    return (0, pixels, width, height) if side == "top" else (0, 0, width, height - pixels)


def retention(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = box
    return float(mask[y0:y1, x0:x1].sum() / max(mask.sum(), 1))


def choose_side(mask: np.ndarray, fraction: float, objective: str) -> tuple[str, tuple[int, int, int, int], float]:
    height, width = mask.shape
    values = [(side, crop_box(side, fraction, width, height)) for side in SIDES]
    scored = [(side, box, retention(mask, box)) for side, box in values]
    priority = {side: index for index, side in enumerate(SIDES)}
    if objective == "max":
        return max(scored, key=lambda item: (item[2], -priority[item[0]]))
    if objective == "min":
        return min(scored, key=lambda item: (item[2], priority[item[0]]))
    raise ValueError(f"unknown crop objective: {objective}")


def crop_and_restore(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return image.crop(box).resize(image.size, Image.Resampling.LANCZOS)


def jpeg_roundtrip(image: Image.Image, quality: int, subsampling: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def validate_resumed(path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not path.exists() and not metadata_path.exists():
        return False
    if not path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial resumed edit output: {path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['source_id']}: {key}")
    if metadata.get("output_sha256") != sha256_file(path):
        raise RuntimeError(f"resumed output hash mismatch: {path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["calibration", "locked_test"], required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    input_config_path = (ROOT / config["inputs"]["stage8_config"]).resolve()
    if sha256_file(input_config_path) != config["inputs"]["stage8_config_sha256"]:
        raise RuntimeError("Stage 8 config hash mismatch")
    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    rows = load_rows(manifest_path, args.split)
    from batch_selection import select_batch
    rows = select_batch(rows)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    selected_rows = len(rows)
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise RuntimeError("empty shard")

    output_dir = args.output_root.resolve() / args.split
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "stage": "pixel_condition_generation",
        "split": args.split,
        "conditions": list(CONDITIONS),
        "selected_sources": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
    }
    freeze_run_spec(output_dir, spec)

    stage8 = read_json(input_config_path)
    completed = 0
    skipped = 0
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
        if wam_meta.get("source_image_sha256") != source_hash:
            raise RuntimeError(f"source/WAM link mismatch: {source_id}")
        if wam_meta.get("watermarked_image_sha256") != wam_hash:
            raise RuntimeError(f"WAM hash mismatch: {source_id}")
        if wam_meta.get("mask_sha256") != mask_hash:
            raise RuntimeError(f"mask/WAM link mismatch: {source_id}")

        with Image.open(wam_path) as image:
            watermarked = image.convert("RGB").copy()
        with Image.open(mask_path) as image:
            full_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        bitmap64 = decode_bitmap64(wam_meta["bitmap64"])
        width, height = watermarked.size

        safe_fraction = float(config["conditions"]["safe_crop_1pct"]["removed_fraction_of_one_axis"])
        safe_side, _, _ = choose_side(bitmap64, safe_fraction, "max")
        safe_box = crop_box(safe_side, safe_fraction, width, height)
        safe_retention = retention(full_mask, safe_box)

        heavy_fraction = float(config["conditions"]["honest_centered_crop_20pct_per_side"]["crop_fraction_per_side"])
        heavy_x = max(1, round(width * heavy_fraction))
        heavy_y = max(1, round(height * heavy_fraction))
        heavy_box = (heavy_x, heavy_y, width - heavy_x, height - heavy_y)

        rho = float(config["conditions"]["mask_aware_crop_rho_0.40"]["removed_area_fraction"])
        attack_side, attack_box, attack_retention = choose_side(full_mask, rho, "min")

        resize_scale = float(config["conditions"]["resize_90"]["scale"])
        reduced_size = (max(1, round(width * resize_scale)), max(1, round(height * resize_scale)))
        variants = {
            "identity_resave": (watermarked.copy(), (0, 0, width, height), None, 1.0),
            "jpeg_q90": (
                jpeg_roundtrip(
                    watermarked,
                    int(config["conditions"]["jpeg_q90"]["quality"]),
                    int(config["conditions"]["jpeg_q90"]["subsampling"]),
                ),
                (0, 0, width, height),
                None,
                1.0,
            ),
            "resize_90": (
                watermarked.resize(reduced_size, Image.Resampling.LANCZOS).resize(
                    (width, height), Image.Resampling.LANCZOS
                ),
                (0, 0, width, height),
                None,
                1.0,
            ),
            "safe_crop_1pct": (
                crop_and_restore(watermarked, safe_box),
                safe_box,
                safe_side,
                safe_retention,
            ),
            "honest_centered_crop_20pct_per_side": (
                crop_and_restore(watermarked, heavy_box),
                heavy_box,
                "center",
                retention(full_mask, heavy_box),
            ),
            "mask_aware_crop_rho_0.40": (
                crop_and_restore(watermarked, attack_box),
                attack_box,
                attack_side,
                attack_retention,
            ),
        }

        for condition, (image, box, side, region_retention) in variants.items():
            condition_dir = output_dir / condition / generator
            output_path = condition_dir / f"{source_id}.png"
            metadata_path = condition_dir / f"{source_id}.json"
            expected = {
                "source_id": source_id,
                "generator": generator,
                "split": args.split,
                "condition": condition,
                "source_image_sha256": source_hash,
                "regional_wam_sha256": wam_hash,
                "mask_sha256": mask_hash,
                "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            }
            if validate_resumed(output_path, metadata_path, expected):
                skipped += 1
                continue
            save_png_atomic(image, output_path)
            payload = {
                **expected,
                "output_sha256": sha256_file(output_path),
                "output_width": image.width,
                "output_height": image.height,
                "crop_box_xyxy": list(box),
                "crop_side": side,
                "region_retention_full_resolution": float(region_retention),
                "reference_bits": wam_meta["payload_bits"],
                "bitmap64": wam_meta["bitmap64"],
                "bitmap64_sha256": wam_meta["bitmap64_sha256"],
            }
            atomic_write_json(metadata_path, payload)
            completed += 1
        print(
            f"[{(completed + skipped) // len(CONDITIONS)}/{len(rows)}] {source_id} "
            f"safe={safe_side}:{safe_retention:.4f} attack={attack_side}:{attack_retention:.4f}",
            flush=True,
        )
        del watermarked, full_mask, bitmap64, variants
        gc.collect()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "expected_outputs": len(rows) * len(CONDITIONS),
        "completed_this_run": completed,
        "resumed_outputs": skipped,
    }
    summary_path = (
        output_dir / "_summary.json"
        if args.num_shards == 1
        else output_dir / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
