"""Independently audit the pooled v54 spatial-support rerun."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from expanded_crop_grid import removed_area_box
from integer_energy_match import integer_energy_match, squared_energy, stable_seed as match_seed
from spatial_support_grid import WAM_REPO, compact_equal_area, raw_rgb_sha256
from spatial_support_grid_integer import compact_seed, load_registry


DEFAULT_CONFIG = ROOT / "configs/experiments/spatial_support_integer.json"
DEFAULT_INPUT = ROOT / "artifacts/spatial_support/integer"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rerun-detector", action="store_true")
    parser.add_argument("--source-ids", help="comma-separated source IDs")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    wam_config_path = (ROOT / config["wam_config"]).resolve()
    if sha256_file(wam_config_path) != config["wam_config_sha256"]:
        raise RuntimeError("WAM config hash mismatch")
    wam_config = read_json(wam_config_path)
    requested_ids = {value.strip() for value in args.source_ids.split(",") if value.strip()} if args.source_ids else None
    registry_path, rows = load_registry(config, None, requested_ids)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise RuntimeError("empty audit shard")
    input_root = args.input_root.resolve()
    run_spec_path = input_root / "_run_spec.json"
    run_spec = read_json(run_spec_path)
    if run_spec["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("run spec config mismatch")
    if run_spec["registry_sha256"] != sha256_file(registry_path):
        raise RuntimeError("run spec registry mismatch")

    model = None
    default_transform = None
    msg_predict_inference = None
    if args.rerun_detector:
        detector = wam_config["detector"]
        checkpoint = (ROOT / detector["wam_checkpoint"]).resolve()
        params = (ROOT / detector["wam_params"]).resolve()
        if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
            raise RuntimeError("WAM checkpoint hash mismatch")
        if sha256_file(params) != detector["wam_params_sha256"]:
            raise RuntimeError("WAM params hash mismatch")
        sys.path.insert(0, str(WAM_REPO))
        previous = Path.cwd()
        os.chdir(WAM_REPO)
        try:
            from notebooks.inference_utils import load_model_from_checkpoint
            model = load_model_from_checkpoint(str(params), str(checkpoint))
        finally:
            os.chdir(previous)
        model.to(args.device).eval()
        from watermark_anything.data.metrics import msg_predict_inference as message_inference
        from watermark_anything.data.transforms import default_transform as image_transform
        msg_predict_inference = message_inference
        default_transform = image_transform

    conditions = list(config["conditions"])
    rhos = [float(value) for value in config["removed_area_fractions"]]
    cases_checked = detector_cases = 0
    cohort_counts: Counter[str] = Counter()
    generator_counts: Counter[str] = Counter()
    escape_counts: Counter[str] = Counter()
    registry_subject_matches = 0
    max_energy_error = 0
    for offset, record in enumerate(rows, 1):
        source_id = record["source_id"]
        cohort = record["cohort"]
        metadata_path = input_root / "metadata" / cohort / f"{source_id}.json"
        cache_path = input_root / "detector_cache" / cohort / f"{source_id}.npz"
        metadata = read_json(metadata_path)
        if metadata["cache_sha256"] != sha256_file(cache_path):
            raise RuntimeError(f"cache hash mismatch: {source_id}")
        source_path = (ROOT / record["source_relpath"]).resolve()
        mask_path = (ROOT / record["mask_relpath"]).resolve()
        if metadata["registry_source_sha256"] != sha256_file(source_path):
            raise RuntimeError(f"source link mismatch: {source_id}")
        if metadata["registry_mask_sha256"] != sha256_file(mask_path):
            raise RuntimeError(f"mask link mismatch: {source_id}")
        source = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8).copy()
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        arrays: dict[str, np.ndarray] = {}
        for condition in conditions:
            path = input_root / "images" / condition / cohort / f"{source_id}.png"
            image_record = metadata["condition_images"][condition]
            if image_record["file_sha256"] != sha256_file(path):
                raise RuntimeError(f"image file hash mismatch: {source_id} {condition}")
            arrays[condition] = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()
            if image_record["raw_rgb_sha256"] != raw_rgb_sha256(arrays[condition]):
                raise RuntimeError(f"image RGB hash mismatch: {source_id} {condition}")
            if int(image_record["squared_energy"]) != squared_energy(arrays[condition], source):
                raise RuntimeError(f"image energy mismatch: {source_id} {condition}")

        candidate = arrays["fullframe_native"]
        expected_subject = np.where(mask[..., None], candidate, source).astype(np.uint8)
        if not np.array_equal(expected_subject, arrays["subject_region"]):
            raise RuntimeError(f"subject support mismatch: {source_id}")
        compact_mask, compact_metadata = compact_equal_area(
            mask.shape,
            int(mask.sum()),
            compact_seed(int(config["random_seed"]), source_id),
        )
        if compact_metadata != metadata["compact_support"]:
            raise RuntimeError(f"compact metadata mismatch: {source_id}")
        expected_compact = np.where(compact_mask[..., None], candidate, source).astype(np.uint8)
        if not np.array_equal(expected_compact, arrays["compact_equal_area"]):
            raise RuntimeError(f"compact support mismatch: {source_id}")
        expected_matched, energy_metadata = integer_energy_match(
            source,
            candidate,
            arrays["subject_region"],
            seed=match_seed(f"{config['random_seed']}|integer-energy|{source_id}"),
        )
        if not np.array_equal(expected_matched, arrays["fullframe_integer_energy_matched"]):
            raise RuntimeError(f"energy-matched pixels mismatch: {source_id}")
        if energy_metadata != metadata["energy_match"]:
            raise RuntimeError(f"energy metadata mismatch: {source_id}")
        energy_error = abs(int(energy_metadata["achieved_energy"]) - int(energy_metadata["target_energy"]))
        max_energy_error = max(max_energy_error, energy_error)
        if energy_error > 1:
            raise RuntimeError(f"energy constraint mismatch: {source_id}")
        registry_subject = np.asarray(
            Image.open(ROOT / record["subject_relpath"]).convert("RGB"), dtype=np.uint8
        )
        subject_match = bool(np.array_equal(registry_subject, arrays["subject_region"]))
        if subject_match != bool(metadata["registry_subject_matches_standardized_rounding"]):
            raise RuntimeError(f"legacy subject-match flag mismatch: {source_id}")
        registry_subject_matches += int(subject_match)

        with np.load(cache_path) as cache:
            case_ids = cache["case_ids"].astype(str).tolist()
            decoded = cache["decoded_bits"].astype(np.uint8)
        cases: list[dict[str, Any]] = metadata["cases"]
        if len(cases) != 36 or decoded.shape != (36, 32) or case_ids != [case["case_id"] for case in cases]:
            raise RuntimeError(f"detector cache shape/order mismatch: {source_id}")
        reference = np.asarray(metadata["reference_bits"], dtype=np.uint8)
        height, width = source.shape[:2]
        index = 0
        for condition in conditions:
            base_image = Image.fromarray(arrays[condition], "RGB")
            for rho in rhos:
                case = cases[index]
                expected_id = f"{condition}|{rho:.3f}"
                if case["case_id"] != expected_id:
                    raise RuntimeError(f"case ID mismatch: {source_id}")
                box = removed_area_box("center", rho, width, height, random.Random(0))
                attacked = base_image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
                if case["crop_box_xyxy"] != list(box) or case["pixel_rgb_sha256"] != raw_rgb_sha256(np.asarray(attacked, dtype=np.uint8)):
                    raise RuntimeError(f"crop reconstruction mismatch: {source_id} {expected_id}")
                matches = int((decoded[index] == reference).sum())
                if matches != int(case["matched_bits"]):
                    raise RuntimeError(f"matched-bit mismatch: {source_id} {expected_id}")
                detected = matches >= int(config["fixed_payload_match_bits"])
                if detected != bool(case["detected"]):
                    raise RuntimeError(f"detection flag mismatch: {source_id} {expected_id}")
                escape_counts[condition] += int(not detected)
                if model is not None:
                    tensor = default_transform(attacked).unsqueeze(0).to(args.device)
                    with torch.inference_mode():
                        predictions = model.detect(tensor)["preds"]
                        spatial = torch.sigmoid(predictions[:, 0])
                        rerun = msg_predict_inference(predictions[:, 1:], spatial).cpu().to(torch.uint8)[0].numpy()
                    if not np.array_equal(rerun, decoded[index]):
                        raise RuntimeError(f"detector rerun mismatch: {source_id} {expected_id}")
                    detector_cases += 1
                    del tensor, predictions, spatial
                cases_checked += 1
                index += 1
        cohort_counts[cohort] += 1
        generator_counts[record["generator"]] += 1
        print(f"[{offset}/{len(rows)}] audited {source_id}", flush=True)

    report = {
        "audit": "v54_spatial_support_grid_v2_audit",
        "status": "pass",
        "sources": len(rows),
        "cases": cases_checked,
        "detector_rerun_cases": detector_cases,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "cohort_counts": dict(sorted(cohort_counts.items())),
        "generator_counts": dict(sorted(generator_counts.items())),
        "escape_counts_all_rho": dict(sorted(escape_counts.items())),
        "registry_subject_matches_standardized_rounding": registry_subject_matches,
        "max_integer_energy_error": max_energy_error,
        "config_sha256": sha256_file(config_path),
        "registry_sha256": sha256_file(registry_path),
        "run_spec_sha256": sha256_file(run_spec_path),
    }
    output_path = args.output.resolve() if args.output else input_root / "audit.json"
    atomic_write_json(output_path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
