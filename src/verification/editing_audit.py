#!/usr/bin/env python3
"""Finalize and audit the v49 Stage 3 non-exact inpainting evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_common import audit_protocol_v2
from provenance_helpers import atomic_json, logit_mean, mapped_mask_and_retention
from read_actions import inspect_asset


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_json


from src.shared_io import load_jsonl


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z2 / (4 * total)) / total) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def merge_sign_rows(
    experiment: Path, num_shards: int, expected_records: int
) -> list[dict[str, Any]]:
    paths = [experiment / "sign" / f"rows.part-{shard:02d}.jsonl" for shard in range(num_shards)]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("one or more signing shards are missing")
    rows = [row for path in paths for row in load_jsonl(path)]
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique signing rows")
    ordered = sorted(rows, key=lambda item: item["case_id"])
    merged = experiment / "sign/rows.jsonl"
    if merged.exists():
        if load_jsonl(merged) != ordered:
            raise RuntimeError("existing merged signing index differs from its shards")
    else:
        with merged.open("w", encoding="utf-8") as handle:
            for row in ordered:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    return rows


def summarize_condition(condition: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    reviews = sum(row["evidence"] in {"region-removed", "signal-suppressed"} for row in rows)
    escapes = sum(row["match_count"] < 24 for row in rows)
    finite_psnr = [row["psnr_db"] for row in rows if row["psnr_db"] is not None]
    return {
        "condition": condition,
        "n": len(rows),
        "message_escapes": escapes,
        "message_escape_rate": escapes / len(rows),
        "message_escape_wilson95": wilson(escapes, len(rows)),
        "evidence_reviews": reviews,
        "evidence_review_rate": reviews / len(rows),
        "evidence_review_wilson95": wilson(reviews, len(rows)),
        "evidence_states": dict(Counter(row["evidence"] for row in rows)),
        "policy_verdicts": dict(Counter(row["policy_verdict"] for row in rows)),
        "match_count_median": statistics.median(row["match_count"] for row in rows),
        "spatial_probability_median": statistics.median(row["spatial_probability"] for row in rows),
        "mask_iou_median": statistics.median(row["mask_iou"] for row in rows),
        "signed_region_coverage_median": statistics.median(
            row["signed_region_coverage"] for row in rows
        ),
        "psnr_db_finite_median": statistics.median(finite_psnr) if finite_psnr else None,
        "identical_pixel_outputs": len(rows) - len(finite_psnr),
        "ssim_median": statistics.median(row["ssim"] for row in rows),
        "empty_edit_masks": sum(row["edit_mask_area"] == 0 for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--num-sign-shards", type=int, default=6)
    parser.add_argument("--expected-sources", type=int, default=200)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    registry_path = args.registry.resolve(strict=True)
    output_rows = experiment / "audit_rows.jsonl"
    output_summary = experiment / "audit_summary.json"
    output_csv = experiment / "audit_rows.csv"
    if output_rows.exists() or output_summary.exists() or output_csv.exists():
        raise FileExistsError("refusing to overwrite finalized audit artifacts")

    pixels = {row["case_id"]: row for row in load_jsonl(experiment / "rows.jsonl")}
    wam = {row["case_id"]: row for row in load_jsonl(experiment / "wam/rows.jsonl")}
    expected_records = args.expected_sources * 21
    signed = {
        row["case_id"]: row
        for row in merge_sign_rows(experiment, args.num_sign_shards, expected_records)
    }
    registry = {int(row["source_index"]): row for row in load_json(registry_path)}
    if len(pixels) != expected_records or set(pixels) != set(wam) or set(pixels) != set(signed):
        raise RuntimeError("pixel, WAM, and signed cohorts differ")

    rows: list[dict[str, Any]] = []
    for ordinal, case_id in enumerate(sorted(pixels), start=1):
        pixel = pixels[case_id]
        detector = wam[case_id]
        signed_row = signed[case_id]
        asset = experiment / signed_row["signed_relpath"]
        if sha256_file(asset) != signed_row["signed_sha256"]:
            raise RuntimeError(f"signed asset hash changed: {case_id}")
        if decoded_rgb_key(asset)[0] != detector["pixel_key"]:
            raise RuntimeError(f"signed pixels differ from WAM input: {case_id}")
        inspection = inspect_asset(asset)
        signed_reference = inspection["region_assertion"]["reference_bits"]
        if signed_reference is None:
            raise RuntimeError(f"signed reference unavailable: {case_id}")
        if signed_reference != registry[int(pixel["source_index"])]["message_bits"]:
            raise RuntimeError(f"signed reference differs from frozen registry: {case_id}")
        match_count = sum(a == b for a, b in zip(signed_reference, detector["decoded_bits"]))
        if match_count != detector["match_count"]:
            raise RuntimeError(f"integer match count differs from fresh WAM output: {case_id}")
        mapped, retention = mapped_mask_and_retention(inspection["region"], inspection["geometry"])
        probability_path = experiment / detector["probability_relpath"]
        if sha256_file(probability_path) != detector["probability_sha256"]:
            raise RuntimeError(f"probability hash changed: {case_id}")
        with np.load(probability_path, allow_pickle=False) as arrays:
            probability = arrays["spatial_probability"]
        spatial_probability = logit_mean(probability, mapped)
        audit = audit_protocol_v2(
            lineage=inspection["lineage_state"],
            reference_state=inspection["reference_source"],
            semantics=inspection["chain_semantics"],
            reference_bits=signed_reference,
            decoded_bits=detector["decoded_bits"],
            required_matches=int(inspection["region_assertion"]["required_matches"]),
            region_retention=retention,
            logit_in_region=spatial_probability,
        )
        checks = {
            "manifest_valid": inspection["manifest_valid"],
            "lineage_ancestor": inspection["lineage_state"] == "ancestor",
            "reference_ancestor": inspection["reference_source"] == "signed-ancestor",
            "reference_valid": inspection["region_assertion"]["status"] == "valid",
            "parent_validated": inspection["parent_manifest_validated"],
            "one_parent": inspection["parent_of_count"] == 1,
            "opened_then_edited": inspection["opened_action_count"] == 1
            and inspection["cropped_action_count"] == 0,
            "geometry_not_applicable": inspection["geometry"]["status"] == "missing",
            "no_ai_disclosure": inspection["chain_semantics"] == "no-ai-disclosure-in-chain",
            "retention_one": retention == 1.0,
            "match_count_roundtrip": match_count == detector["match_count"],
        }
        if not all(checks.values()):
            raise RuntimeError(f"audit checks failed: {case_id}: {checks}")
        rows.append(
            {
                "case_id": case_id,
                "source_index": int(pixel["source_index"]),
                "condition": pixel["condition"],
                "parameters": pixel["parameters"],
                "edit_mask_area": int(pixel["edit_mask_area"]),
                "edit_area_fraction": float(pixel["edit_area_fraction"]),
                "signed_region_coverage": float(pixel["signed_region_coverage"]),
                "mask_iou": float(pixel["mask_iou"]),
                "psnr_db": None if pixel["psnr_db"] is None else float(pixel["psnr_db"]),
                "ssim": float(pixel["ssim"]),
                "match_count": match_count,
                "decoded_bits": detector["decoded_bits"],
                "region_retention": retention,
                "spatial_probability": spatial_probability,
                "evidence": audit["evidence"],
                "policy_verdict": audit["policy_verdict"],
                "lineage": audit["lineage"],
                "reference": audit["reference"],
                "semantics": audit["semantics"],
                "manifest_sha256": signed_row["signed_sha256"],
                "pixel_key": detector["pixel_key"],
                "checks": checks,
            }
        )
        if ordinal % 50 == 0 or ordinal == len(pixels):
            print(f"audited {ordinal:03d}/{len(pixels):03d}", flush=True)

    exact = [row for row in rows if row["condition"] == "exact"]
    exact_regression = {
        "n": len(exact),
        "match_count_equal": sum(
            row["match_count"] == registry[row["source_index"]]["exact_inpainting_match_count"]
            for row in exact
        ),
        "evidence_equal": sum(
            row["evidence"] == registry[row["source_index"]]["exact_inpainting_evidence"]
            for row in exact
        ),
        "spatial_probability_max_abs_delta": max(
            abs(row["spatial_probability"] - registry[row["source_index"]]["exact_inpainting_spatial_probability"])
            for row in exact
        ),
    }
    if (
        exact_regression["match_count_equal"] != args.expected_sources
        or exact_regression["evidence_equal"] != args.expected_sources
    ):
        raise RuntimeError(f"exact-mask regression failed: {exact_regression}")

    with output_rows.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    csv_fields = [
        "case_id", "source_index", "condition", "edit_mask_area", "edit_area_fraction",
        "signed_region_coverage", "mask_iou", "psnr_db", "ssim", "match_count",
        "region_retention", "spatial_probability", "evidence", "policy_verdict",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    aggregates = [summarize_condition(condition, subset) for condition, subset in sorted(grouped.items())]
    summary = {
        "schema": "v49-stage3-nonexact-inpainting-audit-1",
        "records": len(rows),
        "sources": len({row["source_index"] for row in rows}),
        "conditions": len(grouped),
        "valid_manifests": sum(all(row["checks"].values()) for row in rows),
        "new_gpu_inference_calls_during_audit": 0,
        "thresholds": {"required_matches": 24, "retention_floor": 0.05, "suppression_threshold": 0.5},
        "exact_regression": exact_regression,
        "aggregates": aggregates,
        "artifacts": {
            "registry_sha256": sha256_file(registry_path),
            "pixel_rows_sha256": sha256_file(experiment / "rows.jsonl"),
            "wam_rows_sha256": sha256_file(experiment / "wam/rows.jsonl"),
            "sign_rows_sha256": sha256_file(experiment / "sign/rows.jsonl"),
            "audit_rows_sha256": sha256_file(output_rows),
            "audit_csv_sha256": sha256_file(output_csv),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "acceptance_passed": True,
    }
    atomic_json(output_summary, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
