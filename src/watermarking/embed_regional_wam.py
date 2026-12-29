"""Embed deterministic 32-bit WAM payloads inside the frozen v54 SAM masks."""

from __future__ import annotations

import argparse
import base64
import csv
import gc
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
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
DEFAULT_MASK_DIR = ROOT / "datasets/masks/extension"
DEFAULT_OUTPUT = ROOT / "artifacts/watermarked_images/extension"
WAM_REPO = ROOT / "third_party/watermark-anything"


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


def derive_payload(domain: str, source_id: str, bits: int) -> tuple[list[int], str, str]:
    if bits < 1 or bits > 256:
        raise ValueError("payload length must be between 1 and 256 bits")
    digest = hashlib.sha256(f"{domain}|{source_id}".encode("utf-8")).digest()
    payload = [int((digest[index // 8] >> (7 - index % 8)) & 1) for index in range(bits)]
    bitstring = "".join(str(bit) for bit in payload)
    return payload, bitstring, hashlib.sha256(bitstring.encode("ascii")).hexdigest()


def region_scope(mask: np.ndarray, grid: tuple[int, int]) -> tuple[str, str, list[float]]:
    height, width = mask.shape
    ys, xs = np.where(mask)
    if not len(ys):
        raise ValueError("empty mask")
    bbox = [
        float(xs.min()) / width,
        float(ys.min()) / height,
        float(xs.max() + 1) / width,
        float(ys.max() + 1) / height,
    ]
    small = Image.fromarray(mask.astype(np.uint8) * 255, "L").resize(grid, Image.Resampling.BILINEAR)
    binary = (np.asarray(small) > 127).astype(np.uint8)
    packed = np.packbits(binary.reshape(-1)).tobytes()
    return base64.b64encode(packed).decode("ascii"), hashlib.sha256(packed).hexdigest(), bbox


def validate_resumed(image_path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not image_path.exists() and not metadata_path.exists():
        return False
    if not image_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial resumed WAM output: {image_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['source_id']}: {key}")
    if metadata.get("watermarked_image_sha256") != sha256_file(image_path):
        raise RuntimeError(f"resumed WAM image hash mismatch: {image_path}")
    with Image.open(image_path) as image:
        image.load()
        if image.size != (1024, 1024) or image.mode != "RGB":
            raise RuntimeError(f"invalid resumed WAM image: {image_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--generator", choices=["all", "sdxl", "pixart_alpha"], default="all")
    parser.add_argument("--split", choices=["all", "calibration", "locked_test"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    mask_dir = args.mask_dir.resolve()
    output_dir = args.output_dir.resolve()
    config = read_json(config_path)
    settings = config["wam"]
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
    params = (ROOT / settings["params_json"]).resolve()
    if sha256_file(checkpoint) != settings["checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != settings["params_sha256"]:
        raise RuntimeError("WAM parameter hash mismatch")
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "stage": "regional_wam_embedding",
        "generator": args.generator,
        "split": args.split,
        "selected_rows": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "wam": settings,
    }
    freeze_run_spec(output_dir, spec)

    sys.path.insert(0, str(WAM_REPO))
    previous = Path.cwd()
    os.chdir(WAM_REPO)
    try:
        from notebooks.inference_utils import load_model_from_checkpoint

        model = load_model_from_checkpoint(str(params), str(checkpoint))
    finally:
        os.chdir(previous)
    model.to(args.device).eval()
    to_tensor = T.ToTensor()
    payload_bits = int(settings["payload_bits"])
    domain = str(settings["payload_domain_separator"])
    grid = tuple(map(int, settings["signed_mask_grid"]))

    completed = 0
    skipped = 0
    payload_hashes: list[str] = []
    metrics: Counter[str] = Counter()
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        source_dir = (ROOT / config["source_dirs"][generator]).resolve()
        source_path = source_dir / f"{source_id}.png"
        source_metadata = read_json(source_dir / f"{source_id}.json")
        mask_path = mask_dir / generator / f"{source_id}.png"
        mask_metadata = read_json(mask_dir / generator / f"{source_id}.json")
        if not mask_metadata.get("eligible"):
            raise RuntimeError(f"formal cohort contains an ineligible mask: {source_id}")
        source_hash = sha256_file(source_path)
        mask_hash = sha256_file(mask_path)
        if source_metadata.get("image_sha256") != source_hash:
            raise RuntimeError(f"source-image hash mismatch: {source_id}")
        if mask_metadata.get("source_image_sha256") != source_hash:
            raise RuntimeError(f"mask/source link mismatch: {source_id}")
        if mask_metadata.get("mask_sha256") != mask_hash:
            raise RuntimeError(f"mask hash mismatch: {source_id}")

        payload, bitstring, payload_hash = derive_payload(domain, source_id, payload_bits)
        generator_dir = output_dir / generator
        image_path = generator_dir / f"{source_id}.png"
        metadata_path = generator_dir / f"{source_id}.json"
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": row["split"],
            "source_image_sha256": source_hash,
            "mask_sha256": mask_hash,
            "payload_bits": payload,
            "payload_bitstring": bitstring,
            "payload_hash_sha256": payload_hash,
        }
        if validate_resumed(image_path, metadata_path, expected):
            skipped += 1
            payload_hashes.append(payload_hash)
            continue

        with Image.open(source_path) as image:
            source_image = image.convert("RGB")
            source_u8 = np.asarray(source_image, dtype=np.uint8)
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        if source_u8.shape[:2] != mask.shape or not np.any(mask):
            raise RuntimeError(f"invalid mask geometry: {source_id}")
        image_tensor = to_tensor(source_image).unsqueeze(0).to(args.device)
        message_tensor = torch.tensor(payload, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            candidate = model.embed(image_tensor, message_tensor)["imgs_w"].clamp(0, 1)
        candidate_u8 = (
            candidate[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        )
        output_u8 = np.where(mask[..., None], candidate_u8, source_u8).astype(np.uint8)
        if not np.array_equal(output_u8[~mask], source_u8[~mask]):
            raise RuntimeError(f"pixels changed outside signed mask: {source_id}")
        save_png_atomic(Image.fromarray(output_u8, "RGB"), image_path)

        delta = (output_u8.astype(np.float64) - source_u8.astype(np.float64)) / 255.0
        image_mse = float(np.mean(delta * delta))
        regional_mse = float(np.mean(delta[mask] * delta[mask]))
        changed_inside = int(np.any(output_u8[mask] != source_u8[mask], axis=1).sum())
        bitmap64, bitmap64_hash, bbox = region_scope(mask, grid)
        payload_metadata = {
            **expected,
            "watermarked_image_sha256": sha256_file(image_path),
            "mask_coverage": float(mask.mean()),
            "changed_pixels_inside_mask": changed_inside,
            "changed_pixels_outside_mask": 0,
            "image_mse": image_mse,
            "regional_mse": regional_mse,
            "image_psnr_db": None if image_mse == 0 else float(-10.0 * math.log10(image_mse)),
            "bbox_normalized_xyxy": bbox,
            "bitmap64": bitmap64,
            "bitmap64_sha256": bitmap64_hash,
            "bitmap_grid": list(grid),
            "embedding_algorithm": "wam_mit_regional",
            "checkpoint_sha256": settings["checkpoint_sha256"],
            "params_sha256": settings["params_sha256"],
        }
        atomic_write_json(metadata_path, payload_metadata)
        completed += 1
        payload_hashes.append(payload_hash)
        metrics["changed_pixels_inside"] += changed_inside
        print(
            f"[{completed + skipped}/{len(rows)}] {source_id} "
            f"coverage={mask.mean():.6f} psnr={payload_metadata['image_psnr_db']:.3f}",
            flush=True,
        )
        del image_tensor, message_tensor, candidate, candidate_u8, output_u8, source_u8, mask
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_rows": len(rows),
        "device": args.device,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "unique_payload_hashes_in_shard": len(set(payload_hashes)),
        "changed_pixels_inside_this_run": int(metrics["changed_pixels_inside"]),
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
