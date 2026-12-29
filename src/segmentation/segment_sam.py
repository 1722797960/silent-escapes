"""Derive deterministic SAM masks for the frozen v54 source cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from generation_common import (
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    read_json,
    save_png_atomic,
    sha256_file,
)


DEFAULT_CONFIG = ROOT / "configs/watermarking.json"
DEFAULT_OUTPUT = ROOT / "datasets/masks/extension"


def load_rows(manifest: Path, generator: str, split: str) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if (generator == "all" or row["generator"] == generator)
        and (split == "all" or row["split"] == split)
    ]
    selected.sort(key=lambda row: int(row["global_index"]))
    if not selected:
        raise ValueError("no manifest rows selected")
    if len({row["source_id"] for row in selected}) != len(selected):
        raise ValueError("duplicate source ID in manifest selection")
    return selected


def validate_resumed(
    metadata_path: Path,
    mask_path: Path,
    expected: dict[str, object],
) -> bool:
    if not metadata_path.exists() and not mask_path.exists():
        return False
    if not metadata_path.exists():
        raise RuntimeError(f"mask exists without metadata: {mask_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['source_id']}: {key}")
    if metadata["eligible"]:
        if not mask_path.exists():
            raise RuntimeError(f"eligible metadata has no mask: {mask_path}")
        with Image.open(mask_path) as image:
            image.load()
            values = set(np.unique(np.asarray(image.convert("L"))).tolist())
            if image.size != (1024, 1024) or not values.issubset({0, 255}):
                raise RuntimeError(f"invalid resumed mask: {mask_path}")
        if metadata.get("mask_sha256") != sha256_file(mask_path):
            raise RuntimeError(f"resumed mask hash mismatch: {mask_path}")
    elif mask_path.exists():
        raise RuntimeError(f"ineligible source unexpectedly has a mask: {mask_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--generator", choices=["all", "sdxl", "pixart_alpha"], default="all")
    parser.add_argument("--split", choices=["all", "calibration", "locked_test"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    config = read_json(config_path)
    settings = config["sam"]
    manifest_path = (ROOT / config["source_manifest"]).resolve()
    rows = load_rows(manifest_path, args.generator, args.split)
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
        raise ValueError("selected shard is empty")

    checkpoint = (ROOT / settings["checkpoint"]).resolve()
    if sha256_file(checkpoint) != settings["checkpoint_sha256"]:
        raise RuntimeError("SAM checkpoint hash mismatch")
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "stage": "sam_segmentation",
        "generator": args.generator,
        "split": args.split,
        "selected_rows": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "sam": settings,
    }
    freeze_run_spec(output_dir, spec)

    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[settings["model_type"]](checkpoint=str(checkpoint))
    sam.to(args.device).eval()
    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=int(settings["points_per_side"]),
        pred_iou_thresh=float(settings["pred_iou_threshold"]),
        stability_score_thresh=float(settings["stability_threshold"]),
        min_mask_region_area=int(settings["min_mask_region_area"]),
    )

    completed = 0
    skipped = 0
    eligible = 0
    modes: Counter[str] = Counter()
    low, high = map(float, settings["preferred_area_fraction"])
    for row in rows:
        source_id = row["source_id"]
        source_dir = (ROOT / config["source_dirs"][row["generator"]]).resolve()
        source_path = source_dir / f"{source_id}.png"
        source_metadata_path = source_dir / f"{source_id}.json"
        source_metadata = read_json(source_metadata_path)
        source_hash = sha256_file(source_path)
        if source_metadata.get("image_sha256") != source_hash:
            raise RuntimeError(f"source-image hash mismatch: {source_id}")
        generator_dir = output_dir / row["generator"]
        mask_path = generator_dir / f"{source_id}.png"
        metadata_path = generator_dir / f"{source_id}.json"
        expected = {
            "source_id": source_id,
            "generator": row["generator"],
            "split": row["split"],
            "source_image_sha256": source_hash,
        }
        if validate_resumed(metadata_path, mask_path, expected):
            metadata = read_json(metadata_path)
            skipped += 1
            eligible += int(metadata["eligible"])
            modes[metadata["selection_mode"]] += 1
            continue

        with Image.open(source_path) as source_image:
            image = np.asarray(source_image.convert("RGB"))
        with torch.inference_mode():
            masks = generator.generate(image)
        if not masks:
            payload = {
                **expected,
                "eligible": False,
                "selection_mode": "no_mask_ineligible",
                "source_width": int(image.shape[1]),
                "source_height": int(image.shape[0]),
                "num_masks": 0,
                "band_candidates": 0,
                "area_fraction": None,
                "predicted_iou": None,
                "stability_score": None,
                "mask_sha256": None,
            }
        else:
            pixels = image.shape[0] * image.shape[1]
            band = [mask for mask in masks if low <= mask["area"] / pixels <= high]
            if band:
                candidates = band
                mode = "band_best_predicted_iou"
            else:
                candidates = [
                    min(
                        masks,
                        key=lambda mask: abs(
                            mask["area"] / pixels - float(settings["out_of_band_target_fraction"])
                        ),
                    )
                ]
                mode = "closest_to_target_out_of_band"
            best = max(candidates, key=lambda mask: mask["predicted_iou"])
            if best["area"] / pixels < float(settings["small_subject_fraction"]):
                best = max(candidates, key=lambda mask: mask["area"])
                mode += "_largest_candidate"
            binary = best["segmentation"].astype(np.uint8) * 255
            save_png_atomic(Image.fromarray(binary, mode="L"), mask_path)
            payload = {
                **expected,
                "eligible": True,
                "selection_mode": mode,
                "source_width": int(image.shape[1]),
                "source_height": int(image.shape[0]),
                "num_masks": len(masks),
                "band_candidates": len(band),
                "area_fraction": float(best["area"] / pixels),
                "predicted_iou": float(best["predicted_iou"]),
                "stability_score": float(best["stability_score"]),
                "mask_sha256": sha256_file(mask_path),
            }
        atomic_write_json(metadata_path, payload)
        completed += 1
        eligible += int(payload["eligible"])
        modes[payload["selection_mode"]] += 1
        print(
            f"[{completed + skipped}/{len(rows)}] {source_id} "
            f"eligible={payload['eligible']} area={payload['area_fraction']} mode={payload['selection_mode']}",
            flush=True,
        )
        del masks, image
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_rows": len(rows),
        "device": args.device,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "eligible": eligible,
        "ineligible": len(rows) - eligible,
        "selection_modes": dict(sorted(modes.items())),
        "torch": torch.__version__,
    }
    summary_path = (
        output_dir / "_summary.json"
        if args.num_shards == 1
        else output_dir / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
