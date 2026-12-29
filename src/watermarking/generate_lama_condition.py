"""Generate exact-mask LaMa inpainting for the frozen v54 cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inpainting_lama import load_lama, run_lama
from generation_common import (
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    read_json,
    save_png_atomic,
    sha256_file,
)


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_OUTPUT = ROOT / "artifacts/edited_images/inpainting"
CONDITION = "exact_mask_lama_inpainting"


def load_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    rows.sort(key=lambda row: int(row["global_index"]))
    expected = 200 if split == "calibration" else 400
    if len(rows) != expected or len({row["source_id"] for row in rows}) != expected:
        raise RuntimeError(f"invalid {split} cohort")
    return rows


def validate_resumed(path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not path.exists() and not metadata_path.exists():
        return False
    if not path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial resumed LaMa output: {path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['source_id']}: {key}")
    if metadata.get("output_sha256") != sha256_file(path):
        raise RuntimeError(f"resumed LaMa output hash mismatch: {path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["calibration", "locked_test"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    settings = config["conditions"][CONDITION]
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
        raise RuntimeError("empty LaMa shard")

    lama_source = Path(settings["lama_source"]).resolve()
    model_dir = Path(settings["model_dir"]).resolve()
    checkpoint = Path(settings["checkpoint"]).resolve()
    if sha256_file(checkpoint) != settings["checkpoint_sha256"]:
        raise RuntimeError("LaMa checkpoint hash mismatch")
    commit = subprocess.run(
        ["git", "-C", str(lama_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != settings["lama_commit"]:
        raise RuntimeError(f"LaMa source commit mismatch: {commit}")
    output_dir = args.output_root.resolve() / args.split
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "stage": "exact_mask_lama_inpainting",
        "split": args.split,
        "selected_sources": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "lama_commit": commit,
        "checkpoint_sha256": settings["checkpoint_sha256"],
        "mask_dilation_pixels": int(settings["mask_dilation_pixels"]),
    }
    freeze_run_spec(output_dir, spec)

    device = torch.device(args.device)
    model = load_lama(lama_source, model_dir, device)
    completed = 0
    skipped = 0
    inference_seconds = 0.0
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = (ROOT / config["inputs"]["regional_wam_dir"] / generator).resolve()
        mask_dir = (ROOT / config["inputs"]["mask_dir"] / generator).resolve()
        wam_path = wam_dir / f"{source_id}.png"
        mask_path = mask_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        wam_hash = sha256_file(wam_path)
        mask_hash = sha256_file(mask_path)
        if wam_meta.get("watermarked_image_sha256") != wam_hash:
            raise RuntimeError(f"WAM hash mismatch: {source_id}")
        if wam_meta.get("mask_sha256") != mask_hash:
            raise RuntimeError(f"mask/WAM link mismatch: {source_id}")
        generator_dir = output_dir / generator
        output_path = generator_dir / f"{source_id}.png"
        metadata_path = generator_dir / f"{source_id}.json"
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": args.split,
            "condition": CONDITION,
            "regional_wam_sha256": wam_hash,
            "mask_sha256": mask_hash,
            "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            "lama_commit": commit,
            "checkpoint_sha256": settings["checkpoint_sha256"],
            "mask_dilation_pixels": 0,
        }
        if validate_resumed(output_path, metadata_path, expected):
            skipped += 1
            continue

        with Image.open(wam_path) as image:
            source = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        if source.shape[:2] != mask.shape or not np.any(mask):
            raise RuntimeError(f"invalid inpainting geometry: {source_id}")
        start = time.perf_counter()
        result = run_lama(model, source, mask, device)
        elapsed = time.perf_counter() - start
        if not np.array_equal(result[~mask], source[~mask]):
            raise RuntimeError(f"LaMa changed pixels outside signed mask: {source_id}")
        changed_inside = int(np.any(result[mask] != source[mask], axis=1).sum())
        if changed_inside == 0:
            raise RuntimeError(f"LaMa changed no signed-mask pixel: {source_id}")
        save_png_atomic(Image.fromarray(result, "RGB"), output_path)
        payload = {
            **expected,
            "output_sha256": sha256_file(output_path),
            "width": int(source.shape[1]),
            "height": int(source.shape[0]),
            "mask_coverage": float(mask.mean()),
            "region_retention_full_resolution": 1.0,
            "changed_pixels_inside_mask": changed_inside,
            "changed_pixels_outside_mask": 0,
            "inference_seconds": elapsed,
            "reference_bits": wam_meta["payload_bits"],
            "bitmap64": wam_meta["bitmap64"],
            "bitmap64_sha256": wam_meta["bitmap64_sha256"],
        }
        atomic_write_json(metadata_path, payload)
        completed += 1
        inference_seconds += elapsed
        print(
            f"[{completed + skipped}/{len(rows)}] {source_id} coverage={mask.mean():.6f} "
            f"time={elapsed:.3f}s",
            flush=True,
        )
        del source, mask, result
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "device": str(device),
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "inference_seconds_this_run": inference_seconds,
        "torch": torch.__version__,
        "lama_source": str(lama_source),
        "model_dir": str(model_dir),
    }
    summary_path = (
        output_dir / "_summary.json"
        if args.num_shards == 1
        else output_dir / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
