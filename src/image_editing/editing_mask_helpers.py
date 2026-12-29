#!/usr/bin/env python3
"""Generate the complete Stage 3 non-exact-mask LaMa pixels.

The source registry must be frozen before this script runs. Each shard owns a
disjoint set of sources and appends one JSONL row only after the corresponding
PNG has been reopened and checked. No manifest is written at this stage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity

from inpainting_common import sha256_file
from inpainting_lama import load_lama, run_lama


ROOT = Path(__file__).resolve().parents[2]
DILATION_RADII = (2, 4, 8, 16)
EROSION_RADII = (2, 4, 8, 16)
TRANSLATION_FRACTIONS = (0.05, 0.10, 0.15)
TRANSLATION_DIRECTIONS = ("up", "down", "left", "right")


from src.shared_io import load_json


def disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius)


def translate(mask: np.ndarray, *, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    output = np.zeros_like(mask)
    source_x0 = max(0, -dx)
    source_x1 = min(width, width - dx)
    source_y0 = max(0, -dy)
    source_y1 = min(height, height - dy)
    destination_x0 = max(0, dx)
    destination_x1 = min(width, width + dx)
    destination_y0 = max(0, dy)
    destination_y1 = min(height, height + dy)
    if source_x1 > source_x0 and source_y1 > source_y0:
        output[destination_y0:destination_y1, destination_x0:destination_x1] = (
            mask[source_y0:source_y1, source_x0:source_x1]
        )
    return output


def conditions(mask: np.ndarray) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    height, width = mask.shape
    output: list[tuple[str, np.ndarray, dict[str, Any]]] = [
        ("exact", mask.copy(), {"family": "exact", "radius_px": 0})
    ]
    for radius in DILATION_RADII:
        output.append((
            f"dilate_r{radius:02d}",
            ndimage.binary_dilation(mask, structure=disk(radius)),
            {"family": "dilation", "radius_px": radius, "structuring_element": "disk"},
        ))
    for radius in EROSION_RADII:
        output.append((
            f"erode_r{radius:02d}",
            ndimage.binary_erosion(mask, structure=disk(radius)),
            {"family": "erosion", "radius_px": radius, "structuring_element": "disk"},
        ))
    for fraction in TRANSLATION_FRACTIONS:
        for direction in TRANSLATION_DIRECTIONS:
            dx = 0
            dy = 0
            if direction == "left":
                dx = -int(round(width * fraction))
            elif direction == "right":
                dx = int(round(width * fraction))
            elif direction == "up":
                dy = -int(round(height * fraction))
            elif direction == "down":
                dy = int(round(height * fraction))
            output.append((
                f"translate_{direction}_{round(100 * fraction):02d}pct",
                translate(mask, dx=dx, dy=dy),
                {"family": "translation", "direction": direction,
                 "fraction": fraction, "dx_px": dx, "dy_px": dy},
            ))
    if len(output) != 21 or len({name for name, _, _ in output}) != 21:
        raise AssertionError("expected 21 unique mask conditions")
    return output


def quality(source: np.ndarray, result: np.ndarray) -> tuple[float | None, float]:
    difference = source.astype(np.float64) - result.astype(np.float64)
    mse = float(np.mean(difference * difference))
    psnr = None if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    ssim = float(structural_similarity(source, result, channel_axis=2, data_range=255))
    return psnr, ssim


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lama-source", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("invalid shard id")
    registry_path = args.registry.resolve(strict=True)
    registry = load_json(registry_path)
    selected = [
        row for offset, row in enumerate(registry)
        if offset % args.num_shards == args.shard_id
    ]
    output = args.output.resolve()
    pixels = output / "pixels"
    pixels.mkdir(parents=True, exist_ok=True)
    rows_path = output / f"rows.part-{args.shard_id:03d}.jsonl"
    summary_path = output / f"summary.part-{args.shard_id:03d}.json"
    if rows_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite an existing shard")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the Stage 3 full evaluation requires CUDA")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = load_lama(args.lama_source, args.model_dir, device)
    metadata = load_json(ROOT / "results/centered_cropping/sdxl_signed/embed_meta.json")["images"]
    by_index = {int(row["index"]): row for row in metadata}
    started = datetime.now(timezone.utc).isoformat()
    completed = 0
    inference_calls = 0
    empty_masks = 0
    for source_number, source in enumerate(selected, 1):
        index = int(source["source_index"])
        entry = by_index[index]
        source_path = ROOT / "results/centered_cropping/sdxl_signed/watermarked_signed_ra" / entry["signed_image"]
        mask_path = ROOT / "datasets/masks/sdxl" / f"{Path(entry['input_image']).stem}_mask.png"
        source_u8 = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8).copy()
        signed_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        if signed_mask.shape != source_u8.shape[:2] or not signed_mask.any():
            raise RuntimeError(f"invalid source mask: {index}")
        for condition, edit_mask, parameters in conditions(signed_mask):
            case_id = f"s2_{index:04d}__{condition}"
            output_path = pixels / f"{case_id}.png"
            if output_path.exists():
                raise FileExistsError(output_path)
            start = time.perf_counter()
            inference_executed = bool(edit_mask.any())
            if inference_executed:
                result_u8 = run_lama(model, source_u8, edit_mask, device)
                inference_calls += 1
            else:
                result_u8 = source_u8.copy()
                empty_masks += 1
            latency = time.perf_counter() - start
            outside = ~edit_mask
            outside_diff = int(np.abs(
                result_u8[outside].astype(np.int16) - source_u8[outside].astype(np.int16)
            ).max(initial=0))
            if outside_diff != 0:
                raise RuntimeError(f"outside edit mask changed: {case_id}")
            Image.fromarray(result_u8, mode="RGB").save(output_path, format="PNG")
            reopened = np.asarray(Image.open(output_path).convert("RGB"), dtype=np.uint8)
            if not np.array_equal(reopened, result_u8):
                raise RuntimeError(f"PNG round trip changed pixels: {case_id}")
            intersection = int(np.count_nonzero(signed_mask & edit_mask))
            signed_area = int(signed_mask.sum())
            edit_area = int(edit_mask.sum())
            union = signed_area + edit_area - intersection
            psnr, ssim = quality(source_u8, result_u8)
            append_jsonl(rows_path, {
                "case_id": case_id,
                "source_index": index,
                "input_image": entry["input_image"],
                "condition": condition,
                "parameters": parameters,
                "width": int(source_u8.shape[1]),
                "height": int(source_u8.shape[0]),
                "signed_mask_area": signed_area,
                "edit_mask_area": edit_area,
                "signed_region_coverage": intersection / signed_area,
                "mask_iou": intersection / max(union, 1),
                "edit_area_fraction": edit_area / edit_mask.size,
                "inference_executed": inference_executed,
                "lama_latency_seconds": latency,
                "outside_edit_mask_diff_max": outside_diff,
                "psnr_db": psnr,
                "ssim": ssim,
                "source_sha256": sha256_file(source_path),
                "signed_mask_sha256": sha256_file(mask_path),
                "output_relpath": str(output_path.relative_to(output)),
                "output_sha256": sha256_file(output_path),
                "message_bits": source["message_bits"],
            })
            completed += 1
        print(
            f"shard {args.shard_id}: source {source_number}/{len(selected)} "
            f"index={index} cases={completed}", flush=True
        )

    summary = {
        "schema": "v49-stage3-mask-full-pixels-1",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "device": str(device),
        "sources": len(selected),
        "cases": completed,
        "inference_calls": inference_calls,
        "empty_edit_masks": empty_masks,
        "conditions_per_source": 21,
        "registry_sha256": sha256_file(registry_path),
        "lama_commit": os.environ.get("LAMA_COMMIT", "unknown"),
        "checkpoint_sha256": sha256_file(args.model_dir / "models/best.ckpt"),
        "script_sha256": sha256_file(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
