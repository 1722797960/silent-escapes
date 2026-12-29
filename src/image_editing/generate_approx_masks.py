"""Generate the 20 non-exact LaMa mask variants for the v54 locked cohort."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inpainting_lama import load_lama, run_lama
from approx_mask_common import (
    DEFAULT_CONFIG,
    case_id,
    load_config,
    locked_rows,
    mask_conditions,
    overlap_metrics,
    quality,
)
from generation_common import (
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    read_json,
    save_png_atomic,
    sha256_file,
)


def validate_case(image_path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not image_path.exists() and not metadata_path.exists():
        return False
    if not image_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial approximate-mask output: {image_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['case_id']}: {key}")
    if metadata.get("output_sha256") != sha256_file(image_path):
        raise RuntimeError(f"resumed image hash mismatch: {image_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")

    config_path = args.config.resolve()
    config = load_config(config_path)
    all_rows = locked_rows(config)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        all_rows = all_rows[: args.limit]
    selected = all_rows[args.shard_index :: args.num_shards]
    if not selected:
        raise RuntimeError("empty approximate-mask shard")

    model_settings = config["models"]
    lama_source = Path(model_settings["lama_source"]).resolve()
    model_dir = Path(model_settings["lama_model_dir"]).resolve()
    checkpoint = Path(model_settings["lama_checkpoint"]).resolve()
    if sha256_file(checkpoint) != model_settings["lama_checkpoint_sha256"]:
        raise RuntimeError("LaMa checkpoint hash mismatch")
    commit = subprocess.run(
        ["git", "-C", str(lama_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != model_settings["lama_commit"]:
        raise RuntimeError(f"LaMa source commit mismatch: {commit}")

    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else (ROOT / config["output_root"] / "pixels").resolve()
    )
    manifest = (ROOT / config["inputs"]["source_manifest"]).resolve()
    spec = {
        "experiment_id": config["experiment_id"],
        "stage": "approximate_mask_lama_pixels",
        "cohort_sources": len(all_rows),
        "conditions_per_source": 20,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest),
        "lama_commit": commit,
        "lama_checkpoint_sha256": model_settings["lama_checkpoint_sha256"],
    }
    freeze_run_spec(output_root, spec)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("full approximate-mask generation requires CUDA")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = load_lama(lama_source, model_dir, device)
    completed = skipped = inference_calls = empty_masks = 0
    inference_seconds = 0.0
    for source_number, row in enumerate(selected, 1):
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = (ROOT / config["inputs"]["regional_wam_dir"] / generator).resolve()
        mask_dir = (ROOT / config["inputs"]["mask_dir"] / generator).resolve()
        source_path = wam_dir / f"{source_id}.png"
        mask_path = mask_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        source_hash = sha256_file(source_path)
        mask_hash = sha256_file(mask_path)
        if wam_meta["watermarked_image_sha256"] != source_hash:
            raise RuntimeError(f"regional WAM hash mismatch: {source_id}")
        if wam_meta["mask_sha256"] != mask_hash:
            raise RuntimeError(f"signed mask hash mismatch: {source_id}")
        with Image.open(source_path) as image:
            source = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(mask_path) as image:
            signed_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        if source.shape[:2] != signed_mask.shape or not signed_mask.any():
            raise RuntimeError(f"invalid source geometry: {source_id}")

        for condition, edit_mask, parameters in mask_conditions(
            signed_mask, config, include_exact=False
        ):
            identifier = case_id(source_id, condition)
            case_dir = output_root / generator / source_id
            output_path = case_dir / f"{condition}.png"
            metadata_path = case_dir / f"{condition}.json"
            expected = {
                "case_id": identifier,
                "source_id": source_id,
                "generator": generator,
                "split": row["split"],
                "condition": condition,
                "parameters": parameters,
                "regional_wam_sha256": source_hash,
                "signed_mask_sha256": mask_hash,
                "payload_hash_sha256": wam_meta["payload_hash_sha256"],
                "lama_commit": commit,
                "lama_checkpoint_sha256": model_settings["lama_checkpoint_sha256"],
            }
            if validate_case(output_path, metadata_path, expected):
                skipped += 1
                continue

            start = time.perf_counter()
            if edit_mask.any():
                result = run_lama(model, source, edit_mask, device)
                inference_calls += 1
            else:
                result = source.copy()
                empty_masks += 1
            elapsed = time.perf_counter() - start
            outside_diff = int(
                np.abs(result[~edit_mask].astype(np.int16) - source[~edit_mask].astype(np.int16)).max(
                    initial=0
                )
            )
            if outside_diff != 0:
                raise RuntimeError(f"outside edit mask changed: {identifier}")
            save_png_atomic(Image.fromarray(result, "RGB"), output_path)
            with Image.open(output_path) as image:
                reopened = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if not np.array_equal(reopened, result):
                raise RuntimeError(f"PNG round trip changed pixels: {identifier}")
            psnr, ssim = quality(source, result)
            metrics = overlap_metrics(signed_mask, edit_mask)
            payload = {
                **expected,
                **metrics,
                "width": int(source.shape[1]),
                "height": int(source.shape[0]),
                "inference_executed": bool(edit_mask.any()),
                "outside_edit_mask_diff_max": outside_diff,
                "psnr_db": psnr,
                "ssim": ssim,
                "inference_seconds": elapsed,
                "output_sha256": sha256_file(output_path),
                "reference_bits": wam_meta["payload_bits"],
                "bitmap64": wam_meta["bitmap64"],
                "bitmap64_sha256": wam_meta["bitmap64_sha256"],
            }
            atomic_write_json(metadata_path, payload)
            completed += 1
            inference_seconds += elapsed
        print(
            f"shard {args.shard_index}: {source_number}/{len(selected)} "
            f"{source_id} cases={completed + skipped}",
            flush=True,
        )
        del source, signed_mask
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(selected),
        "device": str(device),
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "inference_calls_this_run": inference_calls,
        "empty_masks_this_run": empty_masks,
        "inference_seconds_this_run": inference_seconds,
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(
        output_root / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json",
        summary,
    )


if __name__ == "__main__":
    main()
