"""Cache WAM decoded bits and spatial probabilities for one frozen v54 split."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from generation_common import ROOT, atomic_write_json, freeze_run_spec, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_OUTPUT = ROOT / "artifacts/detector_outputs/holdout"
WAM_REPO = ROOT / "third_party/watermark-anything"
EDIT_CONDITIONS = (
    "identity_resave",
    "jpeg_q90",
    "resize_90",
    "safe_crop_1pct",
    "honest_centered_crop_20pct_per_side",
    "mask_aware_crop_rho_0.40",
)
CONDITIONS = ("source_regional_wam", "clean_negative", *EDIT_CONDITIONS, "exact_mask_lama_inpainting")


def load_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    rows.sort(key=lambda row: int(row["global_index"]))
    expected = 200 if split == "calibration" else 400
    if len(rows) != expected or len({row["source_id"] for row in rows}) != expected:
        raise RuntimeError(f"invalid {split} cohort")
    return rows


def save_npz_atomic(path: Path, decoded_bits: np.ndarray, spatial_probability: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(
            handle,
            decoded_bits=decoded_bits.astype(np.uint8),
            spatial_probability=spatial_probability.astype(np.float32),
        )
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def input_for_condition(config: dict, split: str, row: dict[str, str], condition: str) -> Path:
    generator = row["generator"]
    source_id = row["source_id"]
    if condition == "source_regional_wam":
        return (ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.png").resolve()
    if condition == "clean_negative":
        return (ROOT / config["inputs"]["source_dirs"][generator] / f"{source_id}.png").resolve()
    if condition in EDIT_CONDITIONS:
        return (ROOT / "artifacts/edited_images/standard" / split / condition / generator / f"{source_id}.png").resolve()
    if condition == "exact_mask_lama_inpainting":
        return (ROOT / "artifacts/edited_images/inpainting" / split / generator / f"{source_id}.png").resolve()
    raise ValueError(condition)


def validate_resumed(cache_path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not cache_path.exists() and not metadata_path.exists():
        return False
    if not cache_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial detector cache: {cache_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed cache mismatch for {expected['source_id']}/{expected['condition']}: {key}")
    if metadata.get("cache_sha256") != sha256_file(cache_path):
        raise RuntimeError(f"detector cache hash mismatch: {cache_path}")
    with np.load(cache_path) as cached:
        bits = cached["decoded_bits"]
        spatial = cached["spatial_probability"]
    if bits.shape != (32,) or spatial.ndim != 2 or spatial.size == 0:
        raise RuntimeError(f"invalid detector cache arrays: {cache_path}")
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
    if args.split == "locked_test":
        threshold_path = ROOT / config["calibration"]["threshold_artifact"]
        hash_path = threshold_path.with_suffix(threshold_path.suffix + ".sha256")
        if not threshold_path.exists() or not hash_path.exists():
            raise RuntimeError("locked-test access denied: serialized threshold artifact and hash are absent")
        recorded = hash_path.read_text(encoding="ascii").strip().split()[0]
        if sha256_file(threshold_path) != recorded:
            raise RuntimeError("locked-test access denied: threshold artifact hash mismatch")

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
        raise RuntimeError("empty detector-cache shard")

    detector = config["detector"]
    checkpoint = (ROOT / detector["wam_checkpoint"]).resolve()
    params = (ROOT / detector["wam_params"]).resolve()
    if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != detector["wam_params_sha256"]:
        raise RuntimeError("WAM parameter hash mismatch")
    output_dir = args.output_root.resolve() / args.split
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "stage": "wam_detector_cache",
        "split": args.split,
        "conditions": list(CONDITIONS),
        "selected_sources": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "checkpoint_sha256": detector["wam_checkpoint_sha256"],
        "params_sha256": detector["wam_params_sha256"],
        "preprocessing": detector["preprocessing"],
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
    from watermark_anything.data.metrics import msg_predict_inference
    from watermark_anything.data.transforms import default_transform

    completed = 0
    skipped = 0
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_metadata = read_json(
            ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json"
        )
        reference = np.asarray(wam_metadata["payload_bits"], dtype=np.uint8)
        if reference.shape != (32,):
            raise RuntimeError(f"invalid reference payload: {source_id}")
        for condition in CONDITIONS:
            input_path = input_for_condition(config, args.split, row, condition)
            input_hash = sha256_file(input_path)
            condition_dir = output_dir / condition / generator
            cache_path = condition_dir / f"{source_id}.npz"
            metadata_path = condition_dir / f"{source_id}.json"
            expected = {
                "source_id": source_id,
                "generator": generator,
                "split": args.split,
                "condition": condition,
                "input_sha256": input_hash,
                "reference_bits": reference.tolist(),
                "checkpoint_sha256": detector["wam_checkpoint_sha256"],
                "params_sha256": detector["wam_params_sha256"],
            }
            if validate_resumed(cache_path, metadata_path, expected):
                skipped += 1
                continue

            with Image.open(input_path) as image:
                tensor = default_transform(image.convert("RGB")).unsqueeze(0).to(args.device)
            with torch.inference_mode():
                predictions = model.detect(tensor)["preds"]
                spatial = torch.sigmoid(predictions[:, 0])
                decoded = msg_predict_inference(predictions[:, 1:], spatial)[0].to(torch.uint8)
            decoded_np = decoded.cpu().numpy()
            spatial_np = spatial[0].detach().cpu().numpy()
            save_npz_atomic(cache_path, decoded_np, spatial_np)
            payload = {
                **expected,
                "cache_sha256": sha256_file(cache_path),
                "decoded_bits": decoded_np.astype(int).tolist(),
                "decoded_bitstring": "".join(str(int(value)) for value in decoded_np),
                "matched_bits": int((decoded_np == reference).sum()),
                "spatial_probability_shape": list(spatial_np.shape),
                "spatial_probability_storage_dtype": "float32",
                "spatial_probability_min": float(spatial_np.min()),
                "spatial_probability_max": float(spatial_np.max()),
                "spatial_probability_mean": float(spatial_np.mean()),
                "preprocessing": detector["preprocessing"],
            }
            atomic_write_json(metadata_path, payload)
            completed += 1
            print(f"[{completed + skipped}/{len(rows) * len(CONDITIONS)}] {source_id} {condition}", flush=True)
            del tensor, predictions, spatial, decoded, decoded_np, spatial_np
            gc.collect()
            torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "expected_cases": len(rows) * len(CONDITIONS),
        "device": args.device,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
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
