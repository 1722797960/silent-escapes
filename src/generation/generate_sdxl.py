"""Generate the frozen v54 SDXL holdout from an explicit manifest."""

from __future__ import annotations

import argparse
import gc
import platform
from pathlib import Path

import diffusers
import torch
from diffusers import DiffusionPipeline

from generation_common import (
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    load_manifest,
    read_json,
    resumable_png_complete,
    save_png_atomic,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "datasets/images/extension/sdxl",
    )
    parser.add_argument("--split", choices=["all", "calibration", "locked_test"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    config = read_json(config_path)
    settings = config["sdxl"]
    rows = load_manifest(manifest_path, "sdxl", args.split)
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

    spec = {
        "experiment_id": config["experiment_id"],
        "stage": "sdxl_generation",
        "generator": "sdxl",
        "split": args.split,
        "selected_rows": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model": settings["model"],
        "width": int(settings["width"]),
        "height": int(settings["height"]),
        "num_inference_steps": int(settings["num_inference_steps"]),
        "guidance_scale": float(settings["guidance_scale"]),
        "add_watermarker": bool(settings["add_watermarker"]),
    }
    freeze_run_spec(output_dir, spec)

    pipe = DiffusionPipeline.from_pretrained(
        str(ROOT / "models/sdxl"),
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        add_watermarker=bool(settings["add_watermarker"]),
        local_files_only=True,
    )
    pipe.to(args.device)
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    completed = 0
    skipped = 0
    for row in rows:
        source_id = row["source_id"]
        image_path = output_dir / f"{source_id}.png"
        metadata_path = output_dir / f"{source_id}.json"
        expected = {
            "source_id": source_id,
            "generator": "sdxl",
            "split": row["split"],
            "prompt_canonical_sha256": row["prompt_canonical_sha256"],
            "generation_seed": int(row["generation_seed"]),
        }
        if resumable_png_complete(
            image_path,
            metadata_path,
            expected,
            spec["width"],
            spec["height"],
        ):
            skipped += 1
            continue
        generator = torch.Generator(device=args.device).manual_seed(expected["generation_seed"])
        with torch.inference_mode():
            image = pipe(
                prompt=row["prompt"],
                height=spec["height"],
                width=spec["width"],
                num_inference_steps=spec["num_inference_steps"],
                guidance_scale=spec["guidance_scale"],
                generator=generator,
            ).images[0]
        save_png_atomic(image, image_path)
        payload = {
            **expected,
            "category": row["category"],
            "challenge": row["challenge"],
            "dataset_index": int(row["dataset_index"]),
            "image_sha256": sha256_file(image_path),
            "width": spec["width"],
            "height": spec["height"],
            "model": spec["model"],
            "num_inference_steps": spec["num_inference_steps"],
            "guidance_scale": spec["guidance_scale"],
        }
        atomic_write_json(metadata_path, payload)
        completed += 1
        print(f"[{completed + skipped}/{len(rows)}] {source_id} {payload['image_sha256'][:12]}", flush=True)
        del image
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)),
    }
    summary.update(
        {
            "shard_index": args.shard_index,
            "shard_rows": len(rows),
            "device": args.device,
        }
    )
    summary_path = (
        output_dir / "_summary.json"
        if args.num_shards == 1
        else output_dir / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)
    print(summary)


if __name__ == "__main__":
    main()
