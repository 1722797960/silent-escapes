"""Generate and detect the v54 paired spatial-support controls.

This post-hoc breadth extension uses only the frozen prompt-disjoint locked-test
sources.  For each source, one WAM candidate perturbation and one 32-bit payload
produce four supports: the existing SAM subject region, a compact equal-area
region, native full frame, and an MSE-matched full frame.  Every condition then
uses the same centered removed-area crop grid.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from generation_common import ROOT, atomic_write_json, freeze_run_spec, read_json, sha256_file
from expanded_crop_grid import load_locked_rows, removed_area_box, save_npz_atomic


DEFAULT_CONFIG = ROOT / "configs/experiments/spatial_support_native.json"
DEFAULT_OUTPUT = ROOT / "artifacts/spatial_support/native"
WAM_REPO = ROOT / "third_party/watermark-anything"


def stable_seed(seed: int, source_id: str) -> int:
    material = f"{seed}|compact-support|{source_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def compact_equal_area(shape: tuple[int, int], area: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = shape
    if not 0 < area <= height * width:
        raise ValueError("invalid compact-support area")
    patch_width = min(width, max(1, int(math.ceil(math.sqrt(area * width / height)))))
    patch_height = int(math.ceil(area / patch_width))
    while patch_height > height:
        patch_width += 1
        patch_height = int(math.ceil(area / patch_width))
    full_rows, remainder = divmod(area, patch_width)
    used_height = full_rows + int(remainder > 0)
    rng = random.Random(seed)
    x0 = rng.randint(0, width - patch_width)
    y0 = rng.randint(0, height - used_height)
    mask = np.zeros((height, width), dtype=bool)
    if full_rows:
        mask[y0 : y0 + full_rows, x0 : x0 + patch_width] = True
    if remainder:
        mask[y0 + full_rows, x0 : x0 + remainder] = True
    if int(mask.sum()) != area:
        raise AssertionError("compact-support area mismatch")
    return mask, {
        "bbox_xyxy": [x0, y0, x0 + patch_width, y0 + used_height],
        "area_pixels": area,
        "partial_final_row_pixels": remainder,
    }


def mse_u8(left: np.ndarray, right: np.ndarray) -> float:
    delta = left.astype(np.float64) - right.astype(np.float64)
    return float(np.mean(delta * delta) / (255.0 * 255.0))


def energy_match_u8(original: np.ndarray, candidate: np.ndarray, target: float) -> tuple[np.ndarray, float, float]:
    native = mse_u8(candidate, original)
    if target < 0 or target > native * (1.0 + 1e-12):
        raise ValueError(f"target MSE {target} exceeds native MSE {native}")
    if target == 0 or native == 0:
        return original.copy(), 0.0, 0.0
    source = original.astype(np.float64)
    delta = candidate.astype(np.float64) - source
    low, high = 0.0, 1.0
    best = original.copy()
    best_alpha = 0.0
    best_mse = 0.0
    best_error = target
    for _ in range(34):
        alpha = (low + high) / 2.0
        trial = np.rint(np.clip(source + alpha * delta, 0, 255)).astype(np.uint8)
        value = mse_u8(trial, original)
        error = abs(value - target)
        if error < best_error:
            best, best_alpha, best_mse, best_error = trial, alpha, value, error
        if value < target:
            low = alpha
        else:
            high = alpha
    return best, best_alpha, best_mse


def save_png_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".png", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        Image.fromarray(array, "RGB").save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def raw_rgb_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def validate_resumed(output_root: Path, source_id: str, generator: str, expected: dict[str, Any]) -> bool:
    metadata_path = output_root / generator / f"{source_id}.json"
    cache_path = output_root / generator / f"{source_id}.npz"
    image_paths = [
        output_root / "images" / condition / generator / f"{source_id}.png"
        for condition in ("compact_equal_area", "fullframe_native", "fullframe_mse_matched")
    ]
    if not metadata_path.exists() and not cache_path.exists():
        # Image files alone can be remnants of an interrupted source. They are
        # deterministic and are overwritten before the source is committed.
        return False
    paths = [metadata_path, cache_path, *image_paths]
    if not all(path.exists() for path in paths):
        raise RuntimeError(f"partial spatial-support cache: {source_id}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch: {source_id} {key}")
    if metadata.get("cache_sha256") != sha256_file(cache_path):
        raise RuntimeError(f"resumed cache hash mismatch: {source_id}")
    for condition, path in zip(
        ("compact_equal_area", "fullframe_native", "fullframe_mse_matched"), image_paths
    ):
        if metadata["condition_images"][condition]["file_sha256"] != sha256_file(path):
            raise RuntimeError(f"resumed image hash mismatch: {source_id} {condition}")
    with np.load(cache_path) as cache:
        if cache["decoded_bits"].shape != (36, 32):
            raise RuntimeError(f"invalid detector cache: {source_id}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-per-generator", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    base_path = (ROOT / config["base_config"]).resolve()
    threshold_path = (ROOT / config["threshold_artifact"]).resolve()
    if sha256_file(base_path) != config["base_config_sha256"]:
        raise RuntimeError("base config hash mismatch")
    if sha256_file(threshold_path) != config["threshold_artifact_sha256"]:
        raise RuntimeError("threshold artifact hash mismatch")
    base = read_json(base_path)
    manifest_path = (ROOT / base["inputs"]["source_manifest"]).resolve()
    rows = load_locked_rows(manifest_path, args.limit_per_generator)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    selected_sources = len(rows)
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise RuntimeError("empty shard")

    conditions = list(config["conditions"])
    rhos = [float(value) for value in config["removed_area_fractions"]]
    if conditions != ["subject_region", "compact_equal_area", "fullframe_native", "fullframe_mse_matched"]:
        raise RuntimeError("unexpected spatial-support conditions")
    if len(rhos) != 9:
        raise RuntimeError("expected nine removed-area levels")

    detector = base["detector"]
    checkpoint = (ROOT / detector["wam_checkpoint"]).resolve()
    params = (ROOT / detector["wam_params"]).resolve()
    if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != detector["wam_params_sha256"]:
        raise RuntimeError("WAM params hash mismatch")

    output_root = args.output_root.resolve()
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "analysis_status": config["analysis_status"],
        "stage": "spatial_support_embedding_and_detector_cache",
        "selected_sources": selected_sources,
        "conditions": conditions,
        "cases_per_source": 36,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "threshold_artifact_sha256": config["threshold_artifact_sha256"],
        "checkpoint_sha256": detector["wam_checkpoint_sha256"],
        "params_sha256": detector["wam_params_sha256"],
    }
    freeze_run_spec(output_root, spec)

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
    to_tensor = T.ToTensor()

    completed = skipped = detector_calls = 0
    tolerance = float(config["energy_match_relative_tolerance"])
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        source_path = (ROOT / base["inputs"]["source_dirs"][generator] / f"{source_id}.png").resolve()
        mask_path = (ROOT / base["inputs"]["mask_dir"] / generator / f"{source_id}.png").resolve()
        wam_dir = (ROOT / base["inputs"]["regional_wam_dir"] / generator).resolve()
        subject_path = wam_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": "locked_test",
            "source_image_sha256": sha256_file(source_path),
            "subject_image_sha256": sha256_file(subject_path),
            "signed_mask_sha256": sha256_file(mask_path),
            "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            "config_sha256": sha256_file(config_path),
        }
        if validate_resumed(output_root, source_id, generator, expected):
            skipped += 1
            continue

        source_pil = Image.open(source_path).convert("RGB")
        source = np.asarray(source_pil, dtype=np.uint8).copy()
        subject = np.asarray(Image.open(subject_path).convert("RGB"), dtype=np.uint8).copy()
        signed_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        if source.shape[:2] != signed_mask.shape or source.shape != subject.shape or not signed_mask.any():
            raise RuntimeError(f"invalid source geometry: {source_id}")
        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)

        image_tensor = to_tensor(source_pil).unsqueeze(0).to(args.device)
        message_tensor = torch.tensor(reference, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            candidate_tensor = model.embed(image_tensor, message_tensor)["imgs_w"].clamp(0, 1)
        candidate = candidate_tensor[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        regenerated_subject = np.where(signed_mask[..., None], candidate, source).astype(np.uint8)
        if not np.array_equal(regenerated_subject, subject):
            raise RuntimeError(f"subject-region regeneration mismatch: {source_id}")

        compact_mask, compact_meta = compact_equal_area(
            signed_mask.shape, int(signed_mask.sum()), stable_seed(int(config["random_seed"]), source_id)
        )
        compact = np.where(compact_mask[..., None], candidate, source).astype(np.uint8)
        native = candidate.copy()
        subject_mse = mse_u8(subject, source)
        matched, alpha, matched_mse = energy_match_u8(source, candidate, subject_mse)
        relative_error = abs(matched_mse - subject_mse) / max(subject_mse, 1e-15)
        if relative_error > tolerance:
            raise RuntimeError(f"energy-match tolerance exceeded: {source_id} {relative_error}")

        arrays = {
            "subject_region": subject,
            "compact_equal_area": compact,
            "fullframe_native": native,
            "fullframe_mse_matched": matched,
        }
        image_records: dict[str, Any] = {
            "subject_region": {
                "file_sha256": sha256_file(subject_path),
                "raw_rgb_sha256": raw_rgb_sha256(subject),
                "mse": subject_mse,
            }
        }
        for condition in conditions[1:]:
            path = output_root / "images" / condition / generator / f"{source_id}.png"
            save_png_atomic(path, arrays[condition])
            image_records[condition] = {
                "file_sha256": sha256_file(path),
                "raw_rgb_sha256": raw_rgb_sha256(arrays[condition]),
                "mse": mse_u8(arrays[condition], source),
            }

        case_ids: list[str] = []
        decoded: list[np.ndarray] = []
        cases: list[dict[str, Any]] = []
        height, width = source.shape[:2]
        for condition in conditions:
            base_image = Image.fromarray(arrays[condition], "RGB")
            for rho in rhos:
                box = removed_area_box("center", rho, width, height, random.Random(0))
                attacked = base_image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
                tensor = default_transform(attacked).unsqueeze(0).to(args.device)
                with torch.inference_mode():
                    predictions = model.detect(tensor)["preds"]
                    spatial = torch.sigmoid(predictions[:, 0])
                    prediction_tensor = msg_predict_inference(predictions[:, 1:], spatial).cpu().to(torch.uint8)[0]
                prediction = prediction_tensor.numpy().astype(np.uint8)
                matches = int((prediction == reference).sum())
                x0, y0, x1, y1 = box
                actual = 1.0 - ((x1 - x0) * (y1 - y0) / (width * height))
                case_id = f"{condition}|{rho:.3f}"
                case_ids.append(case_id)
                decoded.append(prediction)
                cases.append({
                    "case_id": case_id,
                    "condition": condition,
                    "rho_requested": rho,
                    "rho_actual": actual,
                    "crop_box_xyxy": list(box),
                    "pixel_rgb_sha256": raw_rgb_sha256(np.asarray(attacked, dtype=np.uint8)),
                    "matched_bits": matches,
                    "bit_accuracy": matches / 32.0,
                    "detected": matches >= int(config["fixed_payload_match_bits"]),
                })
                detector_calls += 1
                del attacked, tensor, predictions, spatial, prediction_tensor

        cache_path = output_root / generator / f"{source_id}.npz"
        metadata_path = output_root / generator / f"{source_id}.json"
        save_npz_atomic(cache_path, case_ids=np.asarray(case_ids), decoded_bits=np.stack(decoded).astype(np.uint8))
        metadata = {
            **expected,
            "reference_bits": reference.tolist(),
            "subject_mask_pixels": int(signed_mask.sum()),
            "compact_mask_raw_sha256": hashlib.sha256(compact_mask.astype(np.uint8).tobytes()).hexdigest(),
            "compact_support": compact_meta,
            "energy_match_alpha": alpha,
            "energy_match_relative_error": relative_error,
            "condition_images": image_records,
            "cases": cases,
            "cache_sha256": sha256_file(cache_path),
        }
        atomic_write_json(metadata_path, metadata)
        completed += 1
        print(f"[{completed + skipped}/{len(rows)}] {source_id} cases=36", flush=True)
        del image_tensor, message_tensor, candidate_tensor, candidate, regenerated_subject
        del compact, native, matched, arrays, decoded, source, subject, signed_mask, compact_mask
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "completed_this_run": completed,
        "resumed_sources": skipped,
        "detector_calls_this_run": detector_calls,
        "device": args.device,
        "torch": torch.__version__,
    }
    summary_path = (
        output_root / "_summary.json"
        if args.num_shards == 1
        else output_root / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
