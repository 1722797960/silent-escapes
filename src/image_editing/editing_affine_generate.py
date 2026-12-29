#!/usr/bin/env python3
"""Generate preregistered light affine pixels and independent mask projections."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from inpainting_common import sha256_file


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_json


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def matrix_for(condition: dict[str, Any], width: int, height: int) -> np.ndarray:
    family = condition["family"]
    cx, cy = width / 2.0, height / 2.0
    if family == "rotation":
        angle = math.radians(float(condition["degrees"]))
        scale = 1.0
    elif family == "scale":
        angle = 0.0
        scale = float(condition["factor"])
    elif family == "translation":
        return np.array(
            [
                [1.0, 0.0, float(condition["dx_fraction"]) * width],
                [0.0, 1.0, float(condition["dy_fraction"]) * height],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"unknown affine family: {family}")
    cosine = scale * math.cos(angle)
    sine = scale * math.sin(angle)
    linear = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    center = np.array([cx, cy], dtype=np.float64)
    offset = center - linear @ center
    return np.array(
        [[linear[0, 0], linear[0, 1], offset[0]],
         [linear[1, 0], linear[1, 1], offset[1]],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def inverse_coefficients(forward: np.ndarray) -> tuple[float, ...]:
    inverse = np.linalg.inv(forward)
    return tuple(float(value) for value in inverse[:2].reshape(-1))


def transform_image(image: Image.Image, forward: np.ndarray, *, is_mask: bool) -> Image.Image:
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BICUBIC
    fill = 0 if is_mask else (0, 0, 0)
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        inverse_coefficients(forward),
        resample=resample,
        fillcolor=fill,
    )


def unpack_bitmap64(value: str) -> np.ndarray:
    packed = np.frombuffer(base64.b64decode(value), dtype=np.uint8)
    bits = np.unpackbits(packed)
    if bits.size != 4096:
        raise ValueError("signed bitmap is not 64x64")
    return bits.reshape(64, 64).astype(bool)


def grid_matrix(forward: np.ndarray, width: int, height: int) -> np.ndarray:
    source_to_grid = np.array(
        [[64.0 / width, 0.0, 0.0], [0.0, 64.0 / height, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    grid_to_source = np.linalg.inv(source_to_grid)
    return source_to_grid @ forward @ grid_to_source


def visible_fraction(mask: np.ndarray, forward: np.ndarray, width: int, height: int) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask")
    points = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs)], axis=0)
    mapped = forward @ points
    visible = (
        (mapped[0] >= 0.0) & (mapped[0] < width)
        & (mapped[1] >= 0.0) & (mapped[1] < height)
    )
    return float(np.mean(visible))


def quality(source: np.ndarray, result: np.ndarray) -> tuple[float | None, float]:
    difference = source.astype(np.float64) - result.astype(np.float64)
    mse = float(np.mean(difference * difference))
    psnr = None if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    ssim = float(structural_similarity(source, result, channel_axis=2, data_range=255))
    return psnr, ssim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("invalid shard id")
    registry_path = args.registry.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pixels_dir = output / "pixels"
    projection_dir = output / "projections"
    pixels_dir.mkdir(exist_ok=True)
    projection_dir.mkdir(exist_ok=True)
    rows_path = output / f"rows.part-{args.shard_id:03d}.jsonl"
    summary_path = output / f"summary.part-{args.shard_id:03d}.json"
    if rows_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite an existing affine shard")
    registry = load_json(registry_path)
    config = load_json(config_path)
    conditions = config["conditions"]
    if len(conditions) != 10 or len({row["name"] for row in conditions}) != 10:
        raise RuntimeError("expected ten preregistered affine conditions")
    selected = [row for offset, row in enumerate(registry) if offset % args.num_shards == args.shard_id]
    metadata = {
        int(row["index"]): row
        for row in load_json(ROOT / "results/centered_cropping/sdxl_signed/embed_meta.json")["images"]
    }
    started = datetime.now(timezone.utc).isoformat()
    completed = 0
    for source_ordinal, source in enumerate(selected, start=1):
        index = int(source["source_index"])
        meta = metadata[index]
        source_path = ROOT / "results/centered_cropping/sdxl_signed/watermarked_unsigned" / meta["unsigned_image"]
        mask_path = ROOT / "datasets/masks/sdxl" / f"{Path(meta['input_image']).stem}_mask.png"
        source_image = Image.open(source_path).convert("RGB")
        width, height = source_image.size
        source_u8 = np.asarray(source_image, dtype=np.uint8)
        full_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        signed_mask64 = unpack_bitmap64(meta["bitmap64"])
        if full_mask.shape != (height, width) or not full_mask.any() or not signed_mask64.any():
            raise RuntimeError(f"invalid masks for source {index}")
        for condition in conditions:
            name = condition["name"]
            case_id = f"s2a_{index:04d}__{name}"
            forward = matrix_for(condition, width, height)
            transformed = transform_image(source_image, forward, is_mask=False)
            pixel_path = pixels_dir / f"{case_id}.png"
            transformed.save(pixel_path, format="PNG")
            result_u8 = np.asarray(Image.open(pixel_path).convert("RGB"), dtype=np.uint8)
            oracle_full = np.asarray(
                transform_image(Image.fromarray(full_mask.astype(np.uint8) * 255), forward, is_mask=True),
                dtype=np.uint8,
            ) > 127
            oracle64 = np.asarray(
                Image.fromarray(oracle_full.astype(np.uint8) * 255).resize((64, 64), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            ) > 127
            projected64 = np.asarray(
                transform_image(
                    Image.fromarray(signed_mask64.astype(np.uint8) * 255),
                    grid_matrix(forward, width, height),
                    is_mask=True,
                ),
                dtype=np.uint8,
            ) > 127
            intersection = int(np.count_nonzero(projected64 & oracle64))
            union = int(np.count_nonzero(projected64 | oracle64))
            symmetric = int(np.count_nonzero(projected64 ^ oracle64))
            declared_retention = visible_fraction(signed_mask64, grid_matrix(forward, width, height), 64, 64)
            oracle_retention = visible_fraction(full_mask, forward, width, height)
            projection_path = projection_dir / f"{case_id}.npz"
            with projection_path.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    declared_projected_mask64=projected64.astype(np.uint8),
                    oracle_projected_mask64=oracle64.astype(np.uint8),
                )
            psnr, ssim = quality(source_u8, result_u8)
            append_jsonl(
                rows_path,
                {
                    "case_id": case_id,
                    "source_index": index,
                    "input_image": meta["input_image"],
                    "condition": name,
                    "parameters": condition,
                    "width": width,
                    "height": height,
                    "forward_matrix": [float(value) for value in forward[:2].reshape(-1)],
                    "source_sha256": sha256_file(source_path),
                    "source_mask_sha256": sha256_file(mask_path),
                    "output_relpath": str(pixel_path.relative_to(output)),
                    "output_sha256": sha256_file(pixel_path),
                    "projection_relpath": str(projection_path.relative_to(output)),
                    "projection_sha256": sha256_file(projection_path),
                    "declared_retention": declared_retention,
                    "oracle_retention": oracle_retention,
                    "retention_abs_delta": abs(declared_retention - oracle_retention),
                    "projection_iou": intersection / max(union, 1),
                    "projection_symmetric_difference": symmetric,
                    "projection_symmetric_difference_over_oracle": symmetric / max(int(oracle64.sum()), 1),
                    "declared_projected_area": int(projected64.sum()),
                    "oracle_projected_area": int(oracle64.sum()),
                    "psnr_db": psnr,
                    "ssim": ssim,
                    "message_bits": source["message_bits"],
                },
            )
            completed += 1
        print(
            f"affine shard {args.shard_id}: source {source_ordinal}/{len(selected)} cases={completed}",
            flush=True,
        )
    summary = {
        "schema": "v49-stage3-affine-pixels-1",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "sources": len(selected),
        "cases": completed,
        "conditions_per_source": len(conditions),
        "registry_sha256": sha256_file(registry_path),
        "config_sha256": sha256_file(config_path),
        "script_sha256": sha256_file(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
