"""Report the attainable uint8 MSE-match error on a small frozen cohort."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from expanded_crop_grid import load_locked_rows
from spatial_support_grid import WAM_REPO, energy_match_u8, mse_u8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/spatial_support_native.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-per-generator", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    base = read_json(ROOT / config["base_config"])
    rows = load_locked_rows(ROOT / base["inputs"]["source_manifest"], args.limit_per_generator)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    rows = rows[args.shard_index :: args.num_shards]
    detector = base["detector"]
    checkpoint = ROOT / detector["wam_checkpoint"]
    params = ROOT / detector["wam_params"]
    if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash mismatch")
    if sha256_file(params) != detector["wam_params_sha256"]:
        raise RuntimeError("params hash mismatch")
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
    results = []
    for row in rows:
        source_id, generator = row["source_id"], row["generator"]
        source_path = ROOT / base["inputs"]["source_dirs"][generator] / f"{source_id}.png"
        mask_path = ROOT / base["inputs"]["mask_dir"] / generator / f"{source_id}.png"
        wam_dir = ROOT / base["inputs"]["regional_wam_dir"] / generator
        subject_path = wam_dir / f"{source_id}.png"
        meta = read_json(wam_dir / f"{source_id}.json")
        source_pil = Image.open(source_path).convert("RGB")
        source = np.asarray(source_pil, dtype=np.uint8).copy()
        subject = np.asarray(Image.open(subject_path).convert("RGB"), dtype=np.uint8).copy()
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        message = torch.tensor(meta["payload_bits"], dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            candidate_t = model.embed(to_tensor(source_pil).unsqueeze(0).to(args.device), message)["imgs_w"].clamp(0, 1)
        candidate = candidate_t[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        if not np.array_equal(np.where(mask[..., None], candidate, source).astype(np.uint8), subject):
            raise RuntimeError(f"subject regeneration mismatch: {source_id}")
        target = mse_u8(subject, source)
        matched, alpha, achieved = energy_match_u8(source, candidate, target)
        relative = abs(achieved - target) / max(target, 1e-15)
        psnr_target = -10.0 * np.log10(target)
        psnr_achieved = -10.0 * np.log10(achieved)
        result = {
            "source_id": source_id,
            "generator": generator,
            "mask_coverage": float(mask.mean()),
            "target_mse": target,
            "achieved_mse": achieved,
            "relative_error": relative,
            "psnr_target_db": float(psnr_target),
            "psnr_achieved_db": float(psnr_achieved),
            "psnr_abs_difference_db": float(abs(psnr_achieved - psnr_target)),
            "alpha": alpha,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    summary = {
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "sources": len(results),
        "max_relative_error": max(row["relative_error"] for row in results),
        "median_relative_error": float(np.median([row["relative_error"] for row in results])),
        "p95_relative_error": float(np.quantile([row["relative_error"] for row in results], 0.95)),
        "max_psnr_abs_difference_db": max(row["psnr_abs_difference_db"] for row in results),
        "median_psnr_abs_difference_db": float(np.median([row["psnr_abs_difference_db"] for row in results])),
        "p95_psnr_abs_difference_db": float(np.quantile([row["psnr_abs_difference_db"] for row in results], 0.95)),
        "rows": results,
    }
    if args.output:
        atomic_write_json(args.output, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
