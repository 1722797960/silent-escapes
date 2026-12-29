"""Independently audit the v54 paired spatial-support control grid."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from expanded_crop_grid import load_locked_rows, removed_area_box
from spatial_support_grid import (
    WAM_REPO,
    compact_equal_area,
    energy_match_u8,
    mse_u8,
    raw_rgb_sha256,
    stable_seed,
)


DEFAULT_CONFIG = ROOT / "configs/experiments/spatial_support_native.json"
DEFAULT_INPUT = ROOT / "artifacts/spatial_support/native"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rerun-detector", action="store_true")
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
    input_root = args.input_root.resolve()
    run_spec = read_json(input_root / "run_spec.json")
    if run_spec["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("run spec uses another config")
    if run_spec["manifest_sha256"] != sha256_file(manifest_path):
        raise RuntimeError("run spec uses another source manifest")

    model = None
    default_transform = None
    msg_predict_inference = None
    if args.rerun_detector:
        detector = base["detector"]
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
    tolerance = float(config["energy_match_relative_tolerance"])
    cases_checked = 0
    detector_cases_checked = 0
    subject_crosschecks = 0
    state = Counter()
    max_energy_error = 0.0
    for offset, row in enumerate(rows, 1):
        source_id = row["source_id"]
        generator = row["generator"]
        metadata_path = input_root / generator / f"{source_id}.json"
        cache_path = input_root / generator / f"{source_id}.npz"
        metadata = read_json(metadata_path)
        if metadata["cache_sha256"] != sha256_file(cache_path):
            raise RuntimeError(f"cache hash mismatch: {source_id}")
        source_path = (ROOT / base["inputs"]["source_dirs"][generator] / f"{source_id}.png").resolve()
        mask_path = (ROOT / base["inputs"]["mask_dir"] / generator / f"{source_id}.png").resolve()
        wam_dir = (ROOT / base["inputs"]["regional_wam_dir"] / generator).resolve()
        subject_path = wam_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        expected_links = {
            "source_image_sha256": sha256_file(source_path),
            "subject_image_sha256": sha256_file(subject_path),
            "signed_mask_sha256": sha256_file(mask_path),
            "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            "config_sha256": sha256_file(config_path),
        }
        for key, value in expected_links.items():
            if metadata.get(key) != value:
                raise RuntimeError(f"metadata link mismatch: {source_id} {key}")

        source = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8).copy()
        subject = np.asarray(Image.open(subject_path).convert("RGB"), dtype=np.uint8).copy()
        signed_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127
        arrays = {"subject_region": subject}
        for condition in conditions[1:]:
            path = input_root / "images" / condition / generator / f"{source_id}.png"
            record = metadata["condition_images"][condition]
            if record["file_sha256"] != sha256_file(path):
                raise RuntimeError(f"condition image hash mismatch: {source_id} {condition}")
            arrays[condition] = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()
            if record["raw_rgb_sha256"] != raw_rgb_sha256(arrays[condition]):
                raise RuntimeError(f"condition RGB hash mismatch: {source_id} {condition}")
            if abs(float(record["mse"]) - mse_u8(arrays[condition], source)) > 1e-15:
                raise RuntimeError(f"condition MSE mismatch: {source_id} {condition}")

        candidate = arrays["fullframe_native"]
        regenerated_subject = np.where(signed_mask[..., None], candidate, source).astype(np.uint8)
        if not np.array_equal(regenerated_subject, subject):
            raise RuntimeError(f"subject does not derive from common candidate: {source_id}")
        compact_mask, compact_meta = compact_equal_area(
            signed_mask.shape, int(signed_mask.sum()), stable_seed(int(config["random_seed"]), source_id)
        )
        if compact_meta != metadata["compact_support"]:
            raise RuntimeError(f"compact-support metadata mismatch: {source_id}")
        compact_expected = np.where(compact_mask[..., None], candidate, source).astype(np.uint8)
        if not np.array_equal(compact_expected, arrays["compact_equal_area"]):
            raise RuntimeError(f"compact-support pixels mismatch: {source_id}")
        subject_mse = mse_u8(subject, source)
        matched_expected, alpha, matched_mse = energy_match_u8(source, candidate, subject_mse)
        if not np.array_equal(matched_expected, arrays["fullframe_mse_matched"]):
            raise RuntimeError(f"MSE-matched pixels mismatch: {source_id}")
        relative_error = abs(matched_mse - subject_mse) / max(subject_mse, 1e-15)
        max_energy_error = max(max_energy_error, relative_error)
        if relative_error > tolerance or abs(alpha - float(metadata["energy_match_alpha"])) > 1e-12:
            raise RuntimeError(f"energy-match metadata mismatch: {source_id}")

        with np.load(cache_path) as cache:
            cached_ids = cache["case_ids"].astype(str).tolist()
            decoded = cache["decoded_bits"].astype(np.uint8)
        cases = metadata["cases"]
        if len(cases) != 36 or decoded.shape != (36, 32) or cached_ids != [case["case_id"] for case in cases]:
            raise RuntimeError(f"invalid case cache: {source_id}")
        reference = np.asarray(metadata["reference_bits"], dtype=np.uint8)
        expected_index = 0
        crop_metadata = read_json(
            ROOT / "artifacts/edited_images/crop_grid" / generator / f"{source_id}.json"
        )
        crop_by_id = {case["case_id"]: case for case in crop_metadata["cases"]}
        height, width = source.shape[:2]
        for condition in conditions:
            base_image = Image.fromarray(arrays[condition], "RGB")
            for rho in rhos:
                record = cases[expected_index]
                case_id = f"{condition}|{rho:.3f}"
                if record["case_id"] != case_id:
                    raise RuntimeError(f"case order mismatch: {source_id}")
                box = removed_area_box("center", rho, width, height, random.Random(0))
                attacked = base_image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
                if record["crop_box_xyxy"] != list(box):
                    raise RuntimeError(f"crop box mismatch: {source_id} {case_id}")
                if record["pixel_rgb_sha256"] != raw_rgb_sha256(np.asarray(attacked, dtype=np.uint8)):
                    raise RuntimeError(f"attacked RGB mismatch: {source_id} {case_id}")
                matches = int((decoded[expected_index] == reference).sum())
                if matches != int(record["matched_bits"]):
                    raise RuntimeError(f"matched-bit mismatch: {source_id} {case_id}")
                if bool(record["detected"]) != (matches >= int(config["fixed_payload_match_bits"])):
                    raise RuntimeError(f"detection verdict mismatch: {source_id} {case_id}")
                if condition == "subject_region":
                    cross = crop_by_id[f"removed_area|center|{rho:.3f}"]
                    if int(cross["matched_bits"]) != matches:
                        raise RuntimeError(f"subject/crop-grid disagreement: {source_id} {rho}")
                    subject_crosschecks += 1
                if model is not None:
                    tensor = default_transform(attacked).unsqueeze(0).to(args.device)
                    with torch.inference_mode():
                        predictions = model.detect(tensor)["preds"]
                        spatial = torch.sigmoid(predictions[:, 0])
                        rerun = msg_predict_inference(predictions[:, 1:], spatial).cpu().to(torch.uint8)[0].numpy()
                    if not np.array_equal(rerun, decoded[expected_index]):
                        raise RuntimeError(f"detector rerun mismatch: {source_id} {case_id}")
                    detector_cases_checked += 1
                    del tensor, predictions, spatial
                state[condition] += not bool(record["detected"])
                cases_checked += 1
                expected_index += 1
        print(f"[{offset}/{len(rows)}] audited {source_id}", flush=True)

    report = {
        "audit": "v54_spatial_support_grid_audit_v1",
        "status": "pass",
        "sources": len(rows),
        "cases": cases_checked,
        "detector_rerun_cases": detector_cases_checked,
        "subject_crop_grid_crosschecks": subject_crosschecks,
        "escape_counts_all_rho": dict(state),
        "max_energy_match_relative_error": max_energy_error,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "run_spec_sha256": sha256_file(input_root / "run_spec.json"),
    }
    output = args.output or (input_root / "audit.json")
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
