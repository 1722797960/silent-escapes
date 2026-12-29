"""Run the pooled 600-source v54 spatial-support control under one method."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from generation_common import ROOT, atomic_write_json, freeze_run_spec, read_json, sha256_file
from expanded_crop_grid import removed_area_box, save_npz_atomic
from integer_energy_match import integer_energy_match, squared_energy, stable_seed as match_seed
from spatial_support_grid import WAM_REPO, compact_equal_area, raw_rgb_sha256, save_png_atomic


DEFAULT_CONFIG = ROOT / "configs/experiments/spatial_support_integer.json"
DEFAULT_OUTPUT = ROOT / "artifacts/spatial_support/integer"


def compact_seed(seed: int, source_id: str) -> int:
    material = f"{seed}|compact-support|{source_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def load_registry(
    config: dict[str, Any],
    limit_per_cohort: int | None,
    source_ids: set[str] | None,
) -> tuple[Path, list[dict[str, Any]]]:
    path = (ROOT / config["registry"]).resolve()
    if sha256_file(path) != config["registry_sha256"]:
        raise RuntimeError("spatial-support registry hash mismatch")
    payload = read_json(path)
    rows = list(payload["sources"])
    if len(rows) != int(config["source_count"]) or len({row["source_id"] for row in rows}) != len(rows):
        raise RuntimeError("invalid spatial-support registry")
    if source_ids:
        rows = [row for row in rows if row["source_id"] in source_ids]
        missing = source_ids - {row["source_id"] for row in rows}
        if missing:
            raise ValueError(f"unknown --source-ids: {sorted(missing)}")
    if limit_per_cohort is not None:
        if limit_per_cohort < 1:
            raise ValueError("--limit-per-cohort must be positive")
        selected: list[dict[str, Any]] = []
        for cohort in ("original_benchmark", "prompt_disjoint_extension"):
            selected.extend([row for row in rows if row["cohort"] == cohort][:limit_per_cohort])
        rows = selected
    return path, rows


def validate_resumed(output: Path, record: dict[str, Any], config_hash: str) -> bool:
    source_id = record["source_id"]
    cohort = record["cohort"]
    metadata_path = output / "metadata" / cohort / f"{source_id}.json"
    cache_path = output / "detector_cache" / cohort / f"{source_id}.npz"
    image_paths = {
        condition: output / "images" / condition / cohort / f"{source_id}.png"
        for condition in (
            "subject_region",
            "compact_equal_area",
            "fullframe_native",
            "fullframe_integer_energy_matched",
        )
    }
    if not metadata_path.exists() and not cache_path.exists():
        return False
    if not metadata_path.exists() or not cache_path.exists() or not all(path.exists() for path in image_paths.values()):
        raise RuntimeError(f"partial pooled spatial-support source: {source_id}")
    metadata = read_json(metadata_path)
    expected = {
        "source_id": source_id,
        "cohort": cohort,
        "generator": record["generator"],
        "config_sha256": config_hash,
        "registry_source_sha256": record["source_file_sha256"],
        "registry_mask_sha256": record["mask_file_sha256"],
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch: {source_id} {key}")
    if metadata["cache_sha256"] != sha256_file(cache_path):
        raise RuntimeError(f"resumed detector-cache hash mismatch: {source_id}")
    for condition, path in image_paths.items():
        if metadata["condition_images"][condition]["file_sha256"] != sha256_file(path):
            raise RuntimeError(f"resumed image hash mismatch: {source_id} {condition}")
    with np.load(cache_path) as cache:
        if cache["decoded_bits"].shape != (36, 32):
            raise RuntimeError(f"invalid resumed detector cache: {source_id}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-per-cohort", type=int)
    parser.add_argument("--source-ids", help="comma-separated source IDs for a boundary pilot")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    wam_config_path = (ROOT / config["wam_config"]).resolve()
    if sha256_file(wam_config_path) != config["wam_config_sha256"]:
        raise RuntimeError("WAM config hash mismatch")
    wam_config = read_json(wam_config_path)
    requested_ids = {value.strip() for value in args.source_ids.split(",") if value.strip()} if args.source_ids else None
    registry_path, rows = load_registry(config, args.limit_per_cohort, requested_ids)
    selected_sources = len(rows)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise RuntimeError("empty spatial-support shard")

    conditions = list(config["conditions"])
    rhos = [float(value) for value in config["removed_area_fractions"]]
    if len(conditions) != 4 or len(rhos) != 9:
        raise RuntimeError("unexpected pooled spatial-support grid")
    detector = wam_config["detector"]
    checkpoint = (ROOT / detector["wam_checkpoint"]).resolve()
    params = (ROOT / detector["wam_params"]).resolve()
    if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != detector["wam_params_sha256"]:
        raise RuntimeError("WAM params hash mismatch")

    output = args.output_root.resolve()
    config_hash = sha256_file(config_path)
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "analysis_status": config["analysis_status"],
        "stage": "pooled_spatial_support_embedding_and_detection",
        "selected_sources": selected_sources,
        "cases_per_source": 36,
        "conditions": conditions,
        "num_shards": args.num_shards,
        "config_sha256": config_hash,
        "registry_sha256": config["registry_sha256"],
        "checkpoint_sha256": detector["wam_checkpoint_sha256"],
        "params_sha256": detector["wam_params_sha256"],
        "energy_match_module_sha256": sha256_file(ROOT / "src/watermarking/integer_energy_match.py"),
    }
    freeze_run_spec(output, spec)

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
    old_subject_matches = 0
    max_energy_error = 0
    for record in rows:
        source_id = record["source_id"]
        cohort = record["cohort"]
        generator = record["generator"]
        if validate_resumed(output, record, config_hash):
            skipped += 1
            continue
        source_path = (ROOT / record["source_relpath"]).resolve()
        mask_path = (ROOT / record["mask_relpath"]).resolve()
        registry_subject_path = (ROOT / record["subject_relpath"]).resolve()
        if sha256_file(source_path) != record["source_file_sha256"] or sha256_file(mask_path) != record["mask_file_sha256"]:
            raise RuntimeError(f"registry input changed: {source_id}")
        source_pil = Image.open(source_path).convert("RGB")
        source = np.asarray(source_pil, dtype=np.uint8).copy()
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        registry_subject = np.asarray(Image.open(registry_subject_path).convert("RGB"), dtype=np.uint8).copy()
        reference = np.asarray(record["payload_bits"], dtype=np.uint8)
        image_tensor = to_tensor(source_pil).unsqueeze(0).to(args.device)
        message_tensor = torch.tensor(reference, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            candidate_tensor = model.embed(image_tensor, message_tensor)["imgs_w"].clamp(0, 1)
        candidate = candidate_tensor[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        subject = np.where(mask[..., None], candidate, source).astype(np.uint8)
        subject_matches_registry = bool(np.array_equal(subject, registry_subject))
        old_subject_matches += int(subject_matches_registry)

        compact_mask, compact_metadata = compact_equal_area(
            mask.shape,
            int(mask.sum()),
            compact_seed(int(config["random_seed"]), source_id),
        )
        compact = np.where(compact_mask[..., None], candidate, source).astype(np.uint8)
        matched, energy_metadata = integer_energy_match(
            source,
            candidate,
            subject,
            seed=match_seed(f"{config['random_seed']}|integer-energy|{source_id}"),
        )
        energy_error = abs(int(energy_metadata["achieved_energy"]) - int(energy_metadata["target_energy"]))
        if energy_error > 1:
            raise RuntimeError(f"integer-energy constraint failed: {source_id}")
        max_energy_error = max(max_energy_error, energy_error)
        arrays = {
            "subject_region": subject,
            "compact_equal_area": compact,
            "fullframe_native": candidate,
            "fullframe_integer_energy_matched": matched,
        }
        image_records: dict[str, Any] = {}
        for condition, array in arrays.items():
            path = output / "images" / condition / cohort / f"{source_id}.png"
            save_png_atomic(path, array)
            image_records[condition] = {
                "file_sha256": sha256_file(path),
                "raw_rgb_sha256": raw_rgb_sha256(array),
                "squared_energy": squared_energy(array, source),
                "changed_pixels": int(np.any(array != source, axis=2).sum()),
            }

        cases: list[dict[str, Any]] = []
        case_ids: list[str] = []
        decoded: list[np.ndarray] = []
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
                    predicted_tensor = msg_predict_inference(predictions[:, 1:], spatial).cpu().to(torch.uint8)[0]
                predicted = predicted_tensor.numpy().astype(np.uint8)
                matches = int((predicted == reference).sum())
                x0, y0, x1, y1 = box
                actual = 1.0 - ((x1 - x0) * (y1 - y0) / (width * height))
                case_id = f"{condition}|{rho:.3f}"
                case_ids.append(case_id)
                decoded.append(predicted)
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
                del attacked, tensor, predictions, spatial, predicted_tensor

        metadata_dir = output / "metadata" / cohort
        cache_dir = output / "detector_cache" / cohort
        cache_path = cache_dir / f"{source_id}.npz"
        metadata_path = metadata_dir / f"{source_id}.json"
        save_npz_atomic(cache_path, case_ids=np.asarray(case_ids), decoded_bits=np.stack(decoded).astype(np.uint8))
        metadata = {
            "source_id": source_id,
            "cohort": cohort,
            "generator": generator,
            "split": record["split"],
            "config_sha256": config_hash,
            "registry_source_sha256": record["source_file_sha256"],
            "registry_mask_sha256": record["mask_file_sha256"],
            "registry_subject_sha256": record["subject_file_sha256"],
            "registry_subject_matches_standardized_rounding": subject_matches_registry,
            "reference_bits": reference.tolist(),
            "mask_pixels": int(mask.sum()),
            "mask_coverage": float(mask.mean()),
            "compact_mask_raw_sha256": hashlib.sha256(compact_mask.astype(np.uint8).tobytes()).hexdigest(),
            "compact_support": compact_metadata,
            "energy_match": energy_metadata,
            "condition_images": image_records,
            "cases": cases,
            "cache_sha256": sha256_file(cache_path),
        }
        atomic_write_json(metadata_path, metadata)
        completed += 1
        print(
            f"[{completed + skipped}/{len(rows)}] {source_id} cases=36 "
            f"energy_error={energy_error} legacy_subject_match={subject_matches_registry}",
            flush=True,
        )
        del source, mask, registry_subject, candidate, subject, compact, matched
        del compact_mask, arrays, decoded, image_tensor, message_tensor, candidate_tensor
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "completed_this_run": completed,
        "resumed_sources": skipped,
        "detector_calls_this_run": detector_calls,
        "registry_subject_matches_standardized_rounding_this_run": old_subject_matches,
        "max_integer_energy_error_this_run": max_energy_error,
        "device": args.device,
        "torch": torch.__version__,
    }
    summary_path = (
        output / "_summary.json"
        if args.num_shards == 1
        else output / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
