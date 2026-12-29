"""Select v54 verifier thresholds from calibration caches only."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_CACHE = ROOT / "artifacts/detector_outputs/holdout/calibration"
DEFAULT_OUTPUT = ROOT / "results/threshold_calibration/reproduced"
MILD = ("identity_resave", "jpeg_q90", "resize_90", "safe_crop_1pct")
HEAVY = ("honest_centered_crop_20pct_per_side",)
ATTACKS = ("mask_aware_crop_rho_0.40", "exact_mask_lama_inpainting")
ANALYSIS_CONDITIONS = (*MILD, *HEAVY, *ATTACKS)


def unpack_bitmap(encoded: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8))
    if bits.size != 4096:
        raise RuntimeError("invalid signed bitmap")
    mask = bits.reshape(64, 64).astype(np.float32)
    if mask.sum() <= 0:
        raise RuntimeError("empty signed bitmap")
    return mask


def mapped_mask(bitmap: np.ndarray, crop_box: list[int] | None) -> tuple[np.ndarray, float]:
    if crop_box is None:
        return bitmap.copy(), 1.0
    x0, y0, x1, y1 = map(int, crop_box)
    width = height = 1024
    gh, gw = bitmap.shape
    gx0 = max(0, min(gw, int(math.floor(x0 * gw / width))))
    gy0 = max(0, min(gh, int(math.floor(y0 * gh / height))))
    gx1 = max(gx0 + 1, min(gw, int(math.ceil(x1 * gw / width))))
    gy1 = max(gy0 + 1, min(gh, int(math.ceil(y1 * gh / height))))
    kept = bitmap[gy0:gy1, gx0:gx1]
    retention = float(kept.sum() / bitmap.sum())
    mapped = np.asarray(
        Image.fromarray((kept * 255).astype(np.uint8), "L").resize((64, 64), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0
    mapped = (mapped > 0.5).astype(np.float32)
    if mapped.sum() <= 0 and retention > 0:
        raise RuntimeError("positive retained scope vanished during mapping")
    return mapped, retention


def regional_probability(spatial: np.ndarray, mapped: np.ndarray) -> float:
    tensor = torch.from_numpy(spatial.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
    mask = torch.from_numpy(mapped)
    return float((resized * mask).sum().item() / max(mask.sum().item(), 1e-12))


def write_hash_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=sidecar.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(f"{digest}  {path.name}\n")
    os.replace(temporary, sidecar)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    cache_dir = args.cache_dir.resolve()
    output_dir = args.output_dir.resolve()
    threshold_path = output_dir / "selected_thresholds.json"
    if threshold_path.exists() or threshold_path.with_suffix(".json.sha256").exists():
        raise RuntimeError("threshold artifact already exists; calibration is immutable")
    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "calibration"]
    rows.sort(key=lambda row: int(row["global_index"]))
    if len(rows) != 200:
        raise RuntimeError(f"expected 200 calibration sources, found {len(rows)}")
    match_threshold = int(config["detector"]["fixed_payload_match_bits"])

    source_qualified: dict[str, bool] = {}
    records = []
    clean_positive = 0
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_meta = read_json(
            ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json"
        )
        bitmap = unpack_bitmap(wam_meta["bitmap64"])
        source_meta = read_json(cache_dir / "source_regional_wam" / generator / f"{source_id}.json")
        qualified = int(source_meta["matched_bits"]) >= match_threshold
        source_qualified[source_id] = qualified
        clean_meta = read_json(cache_dir / "clean_negative" / generator / f"{source_id}.json")
        clean_positive += int(int(clean_meta["matched_bits"]) >= match_threshold)

        for condition in ANALYSIS_CONDITIONS:
            detector_meta = read_json(cache_dir / condition / generator / f"{source_id}.json")
            with np.load(cache_dir / condition / generator / f"{source_id}.npz") as cached:
                spatial = cached["spatial_probability"]
            if condition in MILD or condition in HEAVY or condition == "mask_aware_crop_rho_0.40":
                edit_meta = read_json(
                    ROOT / "artifacts/edited_images/standard/calibration" / condition / generator / f"{source_id}.json"
                )
                crop = edit_meta["crop_box_xyxy"] if condition in {"safe_crop_1pct", "honest_centered_crop_20pct_per_side", "mask_aware_crop_rho_0.40"} else None
            else:
                crop = None
            mapped, retention = mapped_mask(bitmap, crop)
            probability = regional_probability(spatial, mapped)
            records.append(
                {
                    "source_id": source_id,
                    "generator": generator,
                    "condition": condition,
                    "source_qualified": qualified,
                    "matched_bits": int(detector_meta["matched_bits"]),
                    "baseline_detected": int(detector_meta["matched_bits"]) >= match_threshold,
                    "retention_bitmap64": retention,
                    "regional_probability": probability,
                }
            )

    rows_path = output_dir / "calibration_cases.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=rows_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temporary, rows_path)

    grid = []
    for retention_floor in map(float, config["calibration"]["retention_floor_candidates"]):
        for signal_threshold in map(float, config["calibration"]["regional_probability_candidates"]):
            mild_rows = [record for record in records if record["source_qualified"] and record["condition"] in MILD]
            attack_rows = [
                record
                for record in records
                if record["source_qualified"] and record["condition"] in ATTACKS and not record["baseline_detected"]
            ]
            heavy_rows = [record for record in records if record["source_qualified"] and record["condition"] in HEAVY]

            def diagnosed(record: dict) -> bool:
                return (not record["baseline_detected"]) and (
                    record["retention_bitmap64"] < retention_floor
                    or record["regional_probability"] < signal_threshold
                )

            mild_review = sum(diagnosed(record) for record in mild_rows)
            attack_diagnosed = sum(diagnosed(record) for record in attack_rows)
            heavy_review = sum(diagnosed(record) for record in heavy_rows)
            grid.append(
                {
                    "retention_floor": retention_floor,
                    "regional_probability_threshold": signal_threshold,
                    "mild_review_count": mild_review,
                    "mild_case_count": len(mild_rows),
                    "mild_review_rate": mild_review / max(len(mild_rows), 1),
                    "attack_diagnosed_count": attack_diagnosed,
                    "attack_silent_escape_count": len(attack_rows),
                    "attack_diagnosis_rate": attack_diagnosed / max(len(attack_rows), 1),
                    "heavy_review_count": heavy_review,
                    "heavy_case_count": len(heavy_rows),
                    "heavy_review_rate": heavy_review / max(len(heavy_rows), 1),
                }
            )

    maximum_mild = float(config["calibration"]["constraint"].split("<=")[1].strip())
    feasible = [item for item in grid if item["mild_review_rate"] <= maximum_mild]
    if not feasible:
        raise RuntimeError("no threshold pair satisfies the frozen mild-review constraint")
    selected = sorted(
        feasible,
        key=lambda item: (
            -item["attack_diagnosis_rate"],
            item["mild_review_rate"],
            item["retention_floor"],
            item["regional_probability_threshold"],
        ),
    )[0]

    audit_paths = {
        "regional_wam": ROOT / "audit/integrity_checks/holdout/regional_wam_audit.json",
        "pixel_conditions_calibration": ROOT / "audit/integrity_checks/holdout/pixel_conditions_calibration.json",
        "lama_calibration": ROOT / "audit/integrity_checks/holdout/lama_calibration.json",
        "detector_cache_calibration": ROOT / "audit/integrity_checks/holdout/detector_cache_calibration.json",
    }
    artifact = {
        "artifact": "v54_selected_thresholds_v1",
        "selection_split": "calibration",
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "calibration_case_rows_sha256": sha256_file(rows_path),
        "input_audit_sha256": {key: sha256_file(path) for key, path in audit_paths.items()},
        "source_count": len(rows),
        "source_qualified_count": sum(source_qualified.values()),
        "source_qualified_by_generator": {
            generator: sum(source_qualified[row["source_id"]] for row in rows if row["generator"] == generator)
            for generator in ("sdxl", "pixart_alpha")
        },
        "clean_negative_payload_match_count": clean_positive,
        "clean_negative_count": len(rows),
        "fixed_payload_match_bits": match_threshold,
        "candidate_grid": grid,
        "selection_constraint": config["calibration"]["constraint"],
        "selection_objective": config["calibration"]["objective"],
        "tie_break_order": config["calibration"]["tie_break_order"],
        "selected": selected,
        "locked_test_access": "authorized only after this file and its SHA-256 sidecar exist and match",
    }
    atomic_write_json(threshold_path, artifact)
    digest = write_hash_sidecar(threshold_path)
    print(json.dumps({"threshold_artifact": str(threshold_path), "sha256": digest, **artifact}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
