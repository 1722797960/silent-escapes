#!/usr/bin/env python3
"""Generate four two-step edit sequences for the Stage 3 full cohort."""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inpainting_common import sha256_file
from inpainting_lama import load_lama, run_lama


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_json


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def centered_crop_box(width: int, height: int, removed_area: float) -> list[int]:
    keep_side = math.sqrt(1.0 - removed_area)
    crop_width = max(1, min(width, int(round(width * keep_side))))
    crop_height = max(1, min(height, int(round(height * keep_side))))
    x0 = (width - crop_width) // 2
    y0 = (height - crop_height) // 2
    return [x0, y0, x0 + crop_width, y0 + crop_height]


def crop_step(source_size: list[int], box: list[int]) -> dict[str, Any]:
    return {
        "type": "crop",
        "source_size_px": source_size,
        "crop_box_px": box,
        "output_size_px": [box[2] - box[0], box[3] - box[1]],
        "resize_filter": "NONE",
    }


def resize_step(source_size: list[int], output_size: list[int]) -> dict[str, Any]:
    return {
        "type": "resize",
        "source_size_px": source_size,
        "output_size_px": output_size,
        "resize_filter": "LANCZOS",
    }


def inpaint_step(size: list[int]) -> dict[str, Any]:
    return {"type": "inpaint", "source_size_px": size, "output_size_px": size}


def save_png(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path, format="PNG")
    if not np.array_equal(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8), array):
        raise RuntimeError(f"PNG roundtrip changed pixels: {path}")


def run_lama_arbitrary_size(
    model: Any, image: np.ndarray, mask: np.ndarray, device: Any
) -> tuple[np.ndarray, dict[str, int]]:
    """Pad to LaMa's stride without changing the externally observed canvas."""
    height, width = mask.shape
    padded_height = int(math.ceil(height / 8) * 8)
    padded_width = int(math.ceil(width / 8) * 8)
    pad_bottom = padded_height - height
    pad_right = padded_width - width
    if pad_bottom or pad_right:
        padded_image = np.pad(
            image,
            ((0, pad_bottom), (0, pad_right), (0, 0)),
            mode="reflect",
        )
        padded_mask = np.pad(
            mask,
            ((0, pad_bottom), (0, pad_right)),
            mode="constant",
            constant_values=False,
        )
    else:
        padded_image, padded_mask = image, mask
    result = run_lama(model, padded_image, padded_mask, device)[:height, :width]
    outside = ~mask
    if not np.array_equal(result[outside], image[outside]):
        raise RuntimeError("LaMa padding path changed pixels outside the edit mask")
    return result, {
        "pad_right_px": pad_right,
        "pad_bottom_px": pad_bottom,
        "padded_width": padded_width,
        "padded_height": padded_height,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mask-experiment", type=Path, required=True)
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
    config_path = args.config.resolve(strict=True)
    mask_experiment = args.mask_experiment.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    intermediates = output / "intermediate_pixels"
    finals = output / "pixels"
    intermediates.mkdir(exist_ok=True)
    finals.mkdir(exist_ok=True)
    rows_path = output / f"rows.part-{args.shard_id:03d}.jsonl"
    summary_path = output / f"summary.part-{args.shard_id:03d}.json"
    if rows_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite a multistep pixel shard")
    registry = load_json(registry_path)
    config = load_json(config_path)
    selected = [row for index, row in enumerate(registry) if index % args.num_shards == args.shard_id]
    metadata = {
        int(row["index"]): row
        for row in load_json(ROOT / "results/centered_cropping/sdxl_signed/embed_meta.json")["images"]
    }
    import torch
    device = torch.device(args.device)
    model = load_lama(args.lama_source.resolve(strict=True), args.model_dir.resolve(strict=True), device)
    started = datetime.now(timezone.utc).isoformat()
    inference_calls = 0
    cases = 0
    for source_ordinal, source in enumerate(selected, start=1):
        index = int(source["source_index"])
        meta = metadata[index]
        source_path = ROOT / "results/centered_cropping/sdxl_signed/watermarked_unsigned" / meta["unsigned_image"]
        mask_path = ROOT / "datasets/masks/sdxl" / f"{Path(meta['input_image']).stem}_mask.png"
        source_u8 = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)
        source_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        height, width = source_u8.shape[:2]
        box1 = centered_crop_box(width, height, float(config["first_crop_removed_area"]))
        crop1_u8 = source_u8[box1[1]:box1[3], box1[0]:box1[2]].copy()
        crop1_mask = source_mask[box1[1]:box1[3], box1[0]:box1[2]].copy()
        crop1_path = intermediates / f"{index:04d}__crop1.png"
        save_png(crop1_u8, crop1_path)
        crop1_size = [crop1_u8.shape[1], crop1_u8.shape[0]]
        source_size = [width, height]
        first_crop = crop_step(source_size, box1)

        crop_resize = np.asarray(
            Image.fromarray(crop1_u8).resize((width, height), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        crop_resize_steps = [first_crop, resize_step(crop1_size, source_size)]

        if crop1_mask.any():
            crop_inpaint, lama_padding = run_lama_arbitrary_size(
                model, crop1_u8, crop1_mask, device
            )
            inference_calls += 1
        else:
            crop_inpaint = crop1_u8.copy()
            lama_padding = {
                "pad_right_px": 0,
                "pad_bottom_px": 0,
                "padded_width": crop1_size[0],
                "padded_height": crop1_size[1],
            }
        crop_inpaint_steps = [first_crop, inpaint_step(crop1_size)]

        exact_path = mask_experiment / "pixels" / f"s2_{index:04d}__exact.png"
        exact_u8 = np.asarray(Image.open(exact_path).convert("RGB"), dtype=np.uint8)
        if exact_u8.shape != source_u8.shape:
            raise RuntimeError(f"exact inpaint size changed: {index}")
        inpaint_crop = exact_u8[box1[1]:box1[3], box1[0]:box1[2]].copy()
        inpaint_crop_steps = [inpaint_step(source_size), first_crop]

        box2 = centered_crop_box(crop1_size[0], crop1_size[1], float(config["second_crop_removed_area"]))
        crop_crop = crop1_u8[box2[1]:box2[3], box2[0]:box2[2]].copy()
        crop_crop_steps = [first_crop, crop_step(crop1_size, box2)]

        variants = [
            ("crop_resize", crop_resize, crop_resize_steps),
            ("crop_inpaint", crop_inpaint, crop_inpaint_steps),
            ("inpaint_crop", inpaint_crop, inpaint_crop_steps),
            ("crop_crop", crop_crop, crop_crop_steps),
        ]
        for condition, result, steps in variants:
            case_id = f"s2m_{index:04d}__{condition}"
            final_path = finals / f"{case_id}.png"
            save_png(result, final_path)
            append_jsonl(
                rows_path,
                {
                    "case_id": case_id,
                    "source_index": index,
                    "input_image": meta["input_image"],
                    "condition": condition,
                    "steps": steps,
                    "source_size_px": source_size,
                    "output_size_px": [result.shape[1], result.shape[0]],
                    "source_sha256": sha256_file(source_path),
                    "source_mask_sha256": sha256_file(mask_path),
                    "crop1_pixel_relpath": str(crop1_path.relative_to(output)),
                    "crop1_pixel_sha256": sha256_file(crop1_path),
                    "exact_inpaint_relpath": str(exact_path.relative_to(mask_experiment)),
                    "exact_inpaint_sha256": sha256_file(exact_path),
                    "output_relpath": str(final_path.relative_to(output)),
                    "output_sha256": sha256_file(final_path),
                    "message_bits": source["message_bits"],
                    "crop1_mask_nonempty": bool(crop1_mask.any()),
                    "lama_padding": lama_padding if condition == "crop_inpaint" else None,
                },
            )
            cases += 1
        print(
            f"multistep shard {args.shard_id}: source {source_ordinal}/{len(selected)} cases={cases}",
            flush=True,
        )
    summary = {
        "schema": "v49-stage3-multistep-pixels-1",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "device": str(device),
        "sources": len(selected),
        "cases": cases,
        "lama_inference_calls": inference_calls,
        "registry_sha256": sha256_file(registry_path),
        "config_sha256": sha256_file(config_path),
        "script_sha256": sha256_file(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
