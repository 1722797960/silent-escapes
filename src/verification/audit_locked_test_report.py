"""Independently audit the immutable v54 locked-test report against raw caches."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_REPORT_DIR = ROOT / "results/generalization/reproduced"
DEFAULT_CACHE = ROOT / "artifacts/detector_outputs/holdout/locked_test"
DEFAULT_AUDIT = ROOT / "audit/integrity_checks/holdout/locked_test_report_audit.json"
MILD = ("identity_resave", "jpeg_q90", "resize_90", "safe_crop_1pct")
HEAVY = ("honest_centered_crop_20pct_per_side",)
ATTACKS = ("mask_aware_crop_rho_0.40", "exact_mask_lama_inpainting")
CONDITIONS = (*MILD, *HEAVY, *ATTACKS)
CROPPED = {"safe_crop_1pct", "honest_centered_crop_20pct_per_side", "mask_aware_crop_rho_0.40"}


def decode_bitmap(encoded: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8))
    if bits.shape != (4096,):
        raise RuntimeError("invalid signed bitmap")
    result = bits.reshape(64, 64).astype(np.float32)
    if result.sum() <= 0:
        raise RuntimeError("empty signed bitmap")
    return result


def project(bitmap: np.ndarray, crop: list[int] | None) -> tuple[np.ndarray, float]:
    if crop is None:
        return bitmap.copy(), 1.0
    x0, y0, x1, y1 = (int(value) for value in crop)
    gx0 = max(0, min(64, math.floor(x0 / 16)))
    gy0 = max(0, min(64, math.floor(y0 / 16)))
    gx1 = max(gx0 + 1, min(64, math.ceil(x1 / 16)))
    gy1 = max(gy0 + 1, min(64, math.ceil(y1 / 16)))
    retained = bitmap[gy0:gy1, gx0:gx1]
    retention = float(retained.sum() / bitmap.sum())
    mapped = np.asarray(
        Image.fromarray((retained * 255).astype(np.uint8), "L").resize((64, 64), Image.Resampling.NEAREST),
        dtype=np.float32,
    )
    return (mapped > 127).astype(np.float32), retention


def score_region(spatial: np.ndarray, region: np.ndarray) -> float:
    resized = F.interpolate(
        torch.from_numpy(spatial.astype(np.float32))[None, None],
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    return float((resized * region).sum(dtype=np.float64) / max(region.sum(dtype=np.float64), 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()

    config = read_json(args.config.resolve())
    report_dir = args.report_dir.resolve()
    cache_dir = args.cache_dir.resolve()
    report_path = report_dir / "locked_test_report.json"
    cases_path = report_dir / "locked_test_cases.jsonl"
    sidecar_path = report_path.with_suffix(".json.sha256")
    recorded_report_hash = sidecar_path.read_text(encoding="ascii").strip().split()[0]
    if sha256_file(report_path) != recorded_report_hash:
        raise RuntimeError("locked-test report sidecar mismatch")
    report = read_json(report_path)
    if report["cases_sha256"] != sha256_file(cases_path):
        raise RuntimeError("locked-test case-row hash mismatch")

    threshold_path = (ROOT / config["calibration"]["threshold_artifact"]).resolve()
    threshold_hash_path = threshold_path.with_suffix(threshold_path.suffix + ".sha256")
    threshold_hash = threshold_hash_path.read_text(encoding="ascii").strip().split()[0]
    if sha256_file(threshold_path) != threshold_hash or report["selected_threshold_sha256"] != threshold_hash:
        raise RuntimeError("threshold hash mismatch")
    selected = read_json(threshold_path)["selected"]
    retention_floor = float(selected["retention_floor"])
    probability_threshold = float(selected["regional_probability_threshold"])
    match_threshold = int(config["detector"]["fixed_payload_match_bits"])

    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        manifest_rows = [row for row in csv.DictReader(handle) if row["split"] == "locked_test"]
    if len(manifest_rows) != 400:
        raise RuntimeError("invalid locked-test manifest")
    manifest_by_id = {row["source_id"]: row for row in manifest_rows}

    case_rows = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line]
    expected_keys = {(source_id, condition) for source_id in manifest_by_id for condition in CONDITIONS}
    actual_keys = {(row["source_id"], row["condition"]) for row in case_rows}
    if len(case_rows) != 2800 or len(actual_keys) != 2800 or actual_keys != expected_keys:
        raise RuntimeError("locked-test case coverage mismatch")

    evidence_counts: dict[str, Counter] = {condition: Counter() for condition in CONDITIONS}
    source_qualified = Counter()
    clean_positive = Counter()
    max_retention_error = 0.0
    max_probability_error = 0.0
    attack_denominator = attack_numerator = 0
    mild_denominator = mild_numerator = 0
    heavy_denominator = heavy_numerator = 0

    for source_id, row in manifest_by_id.items():
        generator = row["generator"]
        source_meta = read_json(cache_dir / "source_regional_wam" / generator / f"{source_id}.json")
        qualified = int(source_meta["matched_bits"]) >= match_threshold
        source_qualified[generator] += int(qualified)
        clean_meta = read_json(cache_dir / "clean_negative" / generator / f"{source_id}.json")
        clean_positive[generator] += int(int(clean_meta["matched_bits"]) >= match_threshold)

    for record in case_rows:
        source_id = record["source_id"]
        generator = record["generator"]
        condition = record["condition"]
        if manifest_by_id[source_id]["generator"] != generator:
            raise RuntimeError(f"generator mismatch: {source_id}")
        wam_meta = read_json(ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json")
        bitmap = decode_bitmap(wam_meta["bitmap64"])
        source_meta = read_json(cache_dir / "source_regional_wam" / generator / f"{source_id}.json")
        qualified = int(source_meta["matched_bits"]) >= match_threshold
        detector_meta = read_json(cache_dir / condition / generator / f"{source_id}.json")
        with np.load(cache_dir / condition / generator / f"{source_id}.npz") as cached:
            spatial = cached["spatial_probability"]
        crop = None
        if condition in CROPPED:
            edit_meta = read_json(
                ROOT
                / "artifacts/edited_images/standard/locked_test"
                / condition
                / generator
                / f"{source_id}.json"
            )
            crop = edit_meta["crop_box_xyxy"]
        mapped, retention = project(bitmap, crop)
        probability = score_region(spatial, mapped)
        max_retention_error = max(max_retention_error, abs(retention - float(record["retention_bitmap64"])))
        max_probability_error = max(max_probability_error, abs(probability - float(record["regional_probability"])))
        baseline_detected = int(detector_meta["matched_bits"]) >= match_threshold
        if not qualified:
            state = "INELIGIBLE-SOURCE"
        elif baseline_detected:
            state = "MESSAGE-DETECTED"
        elif retention < retention_floor:
            state = "REGION-REMOVED"
        elif probability < probability_threshold:
            state = "SIGNAL-SUPPRESSED"
        else:
            state = "SILENT-OTHER"
        if (
            record["source_qualified"] != qualified
            or record["baseline_detected"] != baseline_detected
            or record["matched_bits"] != int(detector_meta["matched_bits"])
            or record["evidence_state"] != state
        ):
            raise RuntimeError(f"case decision mismatch: {source_id}/{condition}")
        reviewed = state in {"REGION-REMOVED", "SIGNAL-SUPPRESSED"}
        if qualified:
            evidence_counts[condition][state] += 1
        if condition in ATTACKS and qualified and not baseline_detected:
            attack_denominator += 1
            attack_numerator += int(reviewed)
        elif condition in MILD and qualified:
            mild_denominator += 1
            mild_numerator += int(reviewed)
        elif condition in HEAVY and qualified:
            heavy_denominator += 1
            heavy_numerator += int(reviewed)

    if max_retention_error > 1e-12 or max_probability_error > 2e-7:
        raise RuntimeError(
            f"raw metric mismatch: retention={max_retention_error} probability={max_probability_error}"
        )
    expected_pools = {
        "attacks": (attack_numerator, attack_denominator),
        "mild": (mild_numerator, mild_denominator),
        "heavy": (heavy_numerator, heavy_denominator),
    }
    for group, (numerator, denominator) in expected_pools.items():
        reported = report["pooled"][group]
        if reported["numerator"] != numerator or reported["denominator"] != denominator:
            raise RuntimeError(f"pooled summary mismatch: {group}")
    for condition, counts in evidence_counts.items():
        if report["condition_summaries"][condition]["evidence_state_counts"] != dict(sorted(counts.items())):
            raise RuntimeError(f"condition summary mismatch: {condition}")
    if report["source_qualified_by_generator"] != dict(source_qualified):
        raise RuntimeError("source qualification summary mismatch")
    if report["clean_negative_payload_match_count"] != sum(clean_positive.values()):
        raise RuntimeError("clean-negative summary mismatch")

    audit = {
        "audit": "v54_locked_test_report_audit_v1",
        "status": "pass",
        "report_sha256": recorded_report_hash,
        "cases_sha256": sha256_file(cases_path),
        "threshold_sha256": threshold_hash,
        "verified_case_rows": len(case_rows),
        "verified_sources": len(manifest_by_id),
        "source_qualified_by_generator": dict(source_qualified),
        "clean_negative_payload_match_by_generator": dict(clean_positive),
        "pooled_counts": {
            group: {"numerator": values[0], "denominator": values[1]}
            for group, values in expected_pools.items()
        },
        "max_abs_retention_error": max_retention_error,
        "max_abs_regional_probability_error": max_probability_error,
    }
    atomic_write_json(args.output.resolve(), audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
