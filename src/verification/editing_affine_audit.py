#!/usr/bin/env python3
"""Audit truthful affine declarations against direct oracle projection."""
from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_common import audit_protocol_v2
from provenance_helpers import atomic_json, logit_mean
from read_actions import inspect_asset


AFFINE_KEY = "com.example.affine_transform"


from src.shared_io import load_json


from src.shared_io import load_jsonl


def unpack64(value: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(value), dtype=np.uint8))
    if bits.size != 4096:
        raise ValueError("signed bitmap is not 64x64")
    return bits.reshape(64, 64).astype(np.float32)


def parse_csv(value: Any, count: int, field: str) -> list[float]:
    if not isinstance(value, str) or len(value.split(",")) != count:
        raise ValueError(f"invalid {field}")
    parsed = [float(item) for item in value.split(",")]
    if not all(math.isfinite(item) for item in parsed):
        raise ValueError(f"non-finite {field}")
    return parsed


def parse_declaration(inspection: dict[str, Any]) -> dict[str, Any]:
    hits = []
    for action in inspection["actions"]:
        parameters = action.get("parameters")
        if isinstance(parameters, dict) and AFFINE_KEY in parameters:
            hits.append(parameters[AFFINE_KEY])
    if len(hits) != 1 or not isinstance(hits[0], dict):
        raise ValueError("expected one affine declaration")
    raw = hits[0]
    if raw.get("schema_version") != "1" or raw.get("coordinate_system") != "source-pixel-center":
        raise ValueError("unsupported affine schema")
    source_size = [int(value) for value in parse_csv(raw.get("source_size_px"), 2, "source_size_px")]
    output_size = [int(value) for value in parse_csv(raw.get("output_size_px"), 2, "output_size_px")]
    matrix_values = parse_csv(raw.get("forward_matrix_csv"), 6, "forward_matrix_csv")
    if raw.get("resample_filter") != "BICUBIC" or raw.get("fill_rgb") != "0,0,0":
        raise ValueError("unexpected resampling declaration")
    matrix = np.array([matrix_values[:3], matrix_values[3:], [0.0, 0.0, 1.0]], dtype=np.float64)
    if abs(np.linalg.det(matrix[:2, :2])) < 1e-9:
        raise ValueError("singular affine declaration")
    return {"raw": raw, "source_size": source_size, "output_size": output_size, "matrix": matrix}


def grid_matrix(forward: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = np.array([[64.0 / width, 0.0, 0.0], [0.0, 64.0 / height, 0.0], [0.0, 0.0, 1.0]])
    return scale @ forward @ np.linalg.inv(scale)


def project64(mask: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(matrix)
    transformed = Image.fromarray((mask * 255).astype(np.uint8)).transform(
        (64, 64),
        Image.Transform.AFFINE,
        tuple(float(value) for value in inverse[:2].reshape(-1)),
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    return (np.asarray(transformed, dtype=np.uint8) > 127).astype(np.float32)


def center_sampled_visible_fraction(mask: np.ndarray, matrix: np.ndarray, width: int, height: int) -> float:
    ys, xs = np.nonzero(mask > 0.5)
    points = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs)], axis=0)
    mapped = matrix @ points
    return float(
        np.mean(
            (mapped[0] >= 0) & (mapped[0] < width)
            & (mapped[1] >= 0) & (mapped[1] < height)
        )
    )


def polygon_area(polygon: list[tuple[float, float]]) -> float:
    if len(polygon) < 3:
        return 0.0
    return abs(
        sum(
            polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
            - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
            for index in range(len(polygon))
        ) / 2.0
    )


def clip_polygon(
    polygon: list[tuple[float, float]], *, axis: int, boundary: float, keep_greater: bool
) -> list[tuple[float, float]]:
    output: list[tuple[float, float]] = []
    if not polygon:
        return output
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        start_value = start[axis] - boundary
        end_value = end[axis] - boundary
        start_inside = start_value >= 0 if keep_greater else start_value <= 0
        end_inside = end_value >= 0 if keep_greater else end_value <= 0
        if start_inside and end_inside:
            output.append(end)
        elif start_inside != end_inside:
            fraction = start_value / (start_value - end_value)
            crossing = (
                start[0] + fraction * (end[0] - start[0]),
                start[1] + fraction * (end[1] - start[1]),
            )
            output.append(crossing)
            if end_inside:
                output.append(end)
    return output


def area_retention(mask: np.ndarray, matrix: np.ndarray, width: int, height: int) -> float:
    """Exact clipped-area retention for the cell-union encoded by a binary mask."""
    denominator = 0.0
    numerator = 0.0
    ys, xs = np.nonzero(mask > 0.5)
    for y, x in zip(ys, xs):
        polygon = []
        for px, py in ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)):
            mapped = matrix @ np.array([px, py, 1.0], dtype=np.float64)
            polygon.append((float(mapped[0]), float(mapped[1])))
        denominator += polygon_area(polygon)
        clipped = polygon
        for axis, boundary, keep_greater in (
            (0, 0.0, True), (0, float(width), False),
            (1, 0.0, True), (1, float(height), False),
        ):
            clipped = clip_polygon(
                clipped, axis=axis, boundary=boundary, keep_greater=keep_greater
            )
        numerator += polygon_area(clipped)
    if denominator <= 0:
        raise ValueError("transformed signed region has zero area")
    return numerator / denominator


def signed_scope_oracle(
    signed_mask64: np.ndarray, matrix: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, float]:
    source_mask = np.asarray(
        Image.fromarray((signed_mask64 * 255).astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    ) > 127
    inverse = np.linalg.inv(matrix)
    transformed = Image.fromarray(source_mask.astype(np.uint8) * 255).transform(
        (width, height),
        Image.Transform.AFFINE,
        tuple(float(value) for value in inverse[:2].reshape(-1)),
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    projected64 = (
        np.asarray(transformed.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
        > 127
    ).astype(np.float32)
    retention = center_sampled_visible_fraction(source_mask, matrix, width, height)
    return projected64, retention


def merge_sign_rows(
    experiment: Path, count: int, expected_records: int
) -> list[dict[str, Any]]:
    rows = [
        row
        for index in range(count)
        for row in load_jsonl(experiment / "sign" / f"rows.part-{index:02d}.jsonl")
    ]
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique affine sign rows")
    merged = experiment / "sign/rows.jsonl"
    with merged.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["case_id"]):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--num-sign-shards", type=int, default=6)
    parser.add_argument("--expected-sources", type=int, default=200)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    config = load_json(config_path)
    tolerance = float(config["engineering_tolerance"]["retention_absolute_delta_max"])
    output_rows = experiment / "audit_rows.jsonl"
    output_summary = experiment / "audit_summary.json"
    if output_rows.exists() or output_summary.exists():
        raise FileExistsError("refusing to overwrite affine audit")
    pixels = {row["case_id"]: row for row in load_jsonl(experiment / "rows.jsonl")}
    wam = {row["case_id"]: row for row in load_jsonl(experiment / "wam/rows.jsonl")}
    signed = {
        row["case_id"]: row
        for row in merge_sign_rows(
            experiment, args.num_sign_shards, args.expected_sources * 10
        )
    }
    if set(pixels) != set(wam) or set(pixels) != set(signed):
        raise RuntimeError("affine cohorts differ")
    rows = []
    for ordinal, case_id in enumerate(sorted(pixels), start=1):
        pixel, detector, sign = pixels[case_id], wam[case_id], signed[case_id]
        asset = experiment / sign["signed_relpath"]
        if sha256_file(asset) != sign["signed_sha256"] or decoded_rgb_key(asset)[0] != detector["pixel_key"]:
            raise RuntimeError(f"signed artifact changed: {case_id}")
        inspection = inspect_asset(asset)
        declaration = parse_declaration(inspection)
        expected = np.array([pixel["forward_matrix"][:3], pixel["forward_matrix"][3:], [0, 0, 1]], dtype=np.float64)
        matrix_delta = float(np.max(np.abs(declaration["matrix"] - expected)))
        if matrix_delta > 1e-8:
            raise RuntimeError(f"affine matrix roundtrip mismatch: {case_id}: {matrix_delta}")
        if declaration["source_size"] != [pixel["width"], pixel["height"]] or declaration["output_size"] != [pixel["width"], pixel["height"]]:
            raise RuntimeError(f"affine size roundtrip mismatch: {case_id}")
        signed_mask = unpack64(inspection["region"]["bitmap64"])
        declared_grid_matrix = grid_matrix(
            declaration["matrix"], pixel["width"], pixel["height"]
        )
        declared_mask = project64(signed_mask, declared_grid_matrix)
        declared_retention = area_retention(signed_mask, declared_grid_matrix, 64, 64)
        signed_scope_mask, signed_scope_retention = signed_scope_oracle(
            signed_mask, declaration["matrix"], pixel["width"], pixel["height"]
        )
        projection_path = experiment / pixel["projection_relpath"]
        if sha256_file(projection_path) != pixel["projection_sha256"]:
            raise RuntimeError(f"projection changed: {case_id}")
        with np.load(projection_path, allow_pickle=False) as arrays:
            frozen_declared = arrays["declared_projected_mask64"].astype(np.float32)
            oracle_mask = arrays["oracle_projected_mask64"].astype(np.float32)
        if not np.array_equal(declared_mask, frozen_declared):
            raise RuntimeError(f"manifest projection differs from frozen projection: {case_id}")
        with np.load(experiment / detector["probability_relpath"], allow_pickle=False) as arrays:
            probability = arrays["spatial_probability"]
        declared_probability = logit_mean(probability, declared_mask)
        signed_scope_probability = logit_mean(probability, signed_scope_mask)
        source_mask_probability = logit_mean(probability, oracle_mask)
        reference = inspection["region_assertion"]["reference_bits"]
        declared_audit = audit_protocol_v2(
            lineage=inspection["lineage_state"], reference_state=inspection["reference_source"],
            semantics=inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=declared_retention, logit_in_region=declared_probability,
        )
        signed_scope_audit = audit_protocol_v2(
            lineage=inspection["lineage_state"], reference_state=inspection["reference_source"],
            semantics=inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=signed_scope_retention, logit_in_region=signed_scope_probability,
        )
        source_mask_audit = audit_protocol_v2(
            lineage=inspection["lineage_state"], reference_state=inspection["reference_source"],
            semantics=inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=float(pixel["oracle_retention"]), logit_in_region=source_mask_probability,
        )
        same_scope_intersection = int(np.count_nonzero((declared_mask > 0.5) & (signed_scope_mask > 0.5)))
        same_scope_union = int(np.count_nonzero((declared_mask > 0.5) | (signed_scope_mask > 0.5)))
        same_scope_iou = same_scope_intersection / max(same_scope_union, 1)
        checks = {
            "manifest_valid": inspection["manifest_valid"],
            "ancestor_reference": inspection["reference_source"] == "signed-ancestor",
            "reference_valid": inspection["region_assertion"]["status"] == "valid",
            "parent_validated": inspection["parent_manifest_validated"],
            "no_ai_disclosure": inspection["chain_semantics"] == "no-ai-disclosure-in-chain",
            "no_crop_action": inspection["cropped_action_count"] == 0,
            "matrix_roundtrip": matrix_delta <= 1e-8,
            "retention_within_tolerance": abs(declared_retention - signed_scope_retention) <= tolerance,
            "evidence_matches_oracle": declared_audit["evidence"] == signed_scope_audit["evidence"],
        }
        rows.append(
            {
                "case_id": case_id,
                "source_index": pixel["source_index"],
                "condition": pixel["condition"],
                "match_count": declared_audit["match_count"],
                "declared_retention": declared_retention,
                "signed_scope_oracle_retention": signed_scope_retention,
                "signed_scope_retention_abs_delta": abs(declared_retention - signed_scope_retention),
                "source_mask_oracle_retention": float(pixel["oracle_retention"]),
                "source_mask_retention_abs_delta": abs(declared_retention - float(pixel["oracle_retention"])),
                "declared_spatial_probability": declared_probability,
                "signed_scope_oracle_spatial_probability": signed_scope_probability,
                "signed_scope_spatial_probability_abs_delta": abs(declared_probability - signed_scope_probability),
                "source_mask_oracle_spatial_probability": source_mask_probability,
                "source_mask_spatial_probability_abs_delta": abs(declared_probability - source_mask_probability),
                "signed_scope_projection_iou": same_scope_iou,
                "source_mask_projection_iou": float(pixel["projection_iou"]),
                "declared_evidence": declared_audit["evidence"],
                "signed_scope_oracle_evidence": signed_scope_audit["evidence"],
                "source_mask_oracle_evidence": source_mask_audit["evidence"],
                "policy_verdict": declared_audit["policy_verdict"],
                "psnr_db": pixel["psnr_db"],
                "ssim": pixel["ssim"],
                "manifest_sha256": sign["signed_sha256"],
                "checks": checks,
            }
        )
        if ordinal % 200 == 0 or ordinal == len(rows):
            print(f"affine audit {ordinal}/{len(rows)}", flush=True)
    with output_rows.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    engineering_failures = [row for row in rows if not all(row["checks"].values())]
    summary = {
        "schema": "v49-stage3-affine-audit-1",
        "records": len(rows),
        "valid_manifests": sum(row["checks"]["manifest_valid"] for row in rows),
        "engineering_tolerance": config["engineering_tolerance"],
        "engineering_failures": len(engineering_failures),
        "failure_case_ids": [row["case_id"] for row in engineering_failures],
        "same_scope_max_retention_abs_delta": max(row["signed_scope_retention_abs_delta"] for row in rows),
        "same_scope_min_projection_iou": min(row["signed_scope_projection_iou"] for row in rows),
        "same_scope_median_projection_iou": statistics.median(row["signed_scope_projection_iou"] for row in rows),
        "same_scope_evidence_mismatches": sum(
            row["declared_evidence"] != row["signed_scope_oracle_evidence"] for row in rows
        ),
        "source_mask_max_retention_abs_delta": max(row["source_mask_retention_abs_delta"] for row in rows),
        "source_mask_min_projection_iou": min(row["source_mask_projection_iou"] for row in rows),
        "source_mask_median_projection_iou": statistics.median(row["source_mask_projection_iou"] for row in rows),
        "source_mask_evidence_mismatches": sum(
            row["declared_evidence"] != row["source_mask_oracle_evidence"] for row in rows
        ),
        "per_condition": {
            condition: {
                "n": len(subset),
                "message_escapes": sum(row["match_count"] < 24 for row in subset),
                "evidence_states": dict(Counter(row["declared_evidence"] for row in subset)),
                "signed_scope_oracle_evidence_states": dict(
                    Counter(row["signed_scope_oracle_evidence"] for row in subset)
                ),
                "source_mask_oracle_evidence_states": dict(
                    Counter(row["source_mask_oracle_evidence"] for row in subset)
                ),
                "same_scope_median_projection_iou": statistics.median(
                    row["signed_scope_projection_iou"] for row in subset
                ),
                "same_scope_max_retention_abs_delta": max(
                    row["signed_scope_retention_abs_delta"] for row in subset
                ),
                "source_mask_median_projection_iou": statistics.median(
                    row["source_mask_projection_iou"] for row in subset
                ),
                "source_mask_max_retention_abs_delta": max(
                    row["source_mask_retention_abs_delta"] for row in subset
                ),
                "median_psnr_db": statistics.median(row["psnr_db"] for row in subset),
                "median_ssim": statistics.median(row["ssim"] for row in subset),
            }
            for condition, subset in sorted(grouped.items())
        },
        "artifacts": {
            "config_sha256": sha256_file(config_path),
            "pixel_rows_sha256": sha256_file(experiment / "rows.jsonl"),
            "wam_rows_sha256": sha256_file(experiment / "wam/rows.jsonl"),
            "sign_rows_sha256": sha256_file(experiment / "sign/rows.jsonl"),
            "audit_rows_sha256": sha256_file(output_rows),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "acceptance_passed": len(engineering_failures) == 0,
    }
    atomic_json(output_summary, summary)
    print(json.dumps(summary, indent=2), flush=True)
    if engineering_failures:
        raise SystemExit("affine engineering acceptance failed; inspect saved rows")


if __name__ == "__main__":
    main()
