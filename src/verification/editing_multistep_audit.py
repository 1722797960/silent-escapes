#!/usr/bin/env python3
"""Audit composed two-step transforms and their broken-lineage controls."""
from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import c2pa
import numpy as np
from PIL import Image

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_common import action_items, audit_protocol_v2, reachable_manifests
from provenance_helpers import atomic_json, logit_mean
from read_actions import inspect_asset
from editing_affine_audit import area_retention, center_sampled_visible_fraction


CROP_KEY = "com.example.crop_transform"
RESIZE_KEY = "com.example.resize_transform"


from src.shared_io import load_json


from src.shared_io import load_jsonl


def csv_ints(value: Any, count: int, field: str) -> list[int]:
    if not isinstance(value, str) or len(value.split(",")) != count:
        raise ValueError(f"invalid {field}")
    parsed = [int(item) for item in value.split(",")]
    return parsed


def parse_step(action: dict[str, Any], current_size: list[int]) -> dict[str, Any]:
    name = action.get("action")
    parameters = action.get("parameters") if isinstance(action.get("parameters"), dict) else {}
    if name == "c2pa.cropped":
        raw = parameters.get(CROP_KEY)
        if not isinstance(raw, dict) or raw.get("schema_version") != "1":
            raise ValueError("invalid crop declaration")
        step = {
            "type": "crop",
            "source_size_px": csv_ints(raw.get("source_size_px"), 2, "crop source size"),
            "crop_box_px": csv_ints(raw.get("crop_box_px"), 4, "crop box"),
            "output_size_px": csv_ints(raw.get("output_size_px"), 2, "crop output size"),
            "resize_filter": raw.get("resize_filter"),
        }
    elif name == "c2pa.resized":
        raw = parameters.get(RESIZE_KEY)
        if not isinstance(raw, dict) or raw.get("schema_version") != "1":
            raise ValueError("invalid resize declaration")
        step = {
            "type": "resize",
            "source_size_px": csv_ints(raw.get("source_size_px"), 2, "resize source size"),
            "output_size_px": csv_ints(raw.get("output_size_px"), 2, "resize output size"),
            "resize_filter": raw.get("resize_filter"),
        }
    elif name == "c2pa.edited":
        step = {"type": "inpaint", "source_size_px": current_size, "output_size_px": current_size}
    else:
        raise ValueError(f"unexpected multistep action: {name}")
    if step["source_size_px"] != current_size:
        raise ValueError(f"step continuity mismatch: {step['source_size_px']} != {current_size}")
    return step


def chain_steps(asset: Path, source_size: list[int]) -> list[dict[str, Any]]:
    reader = c2pa.Reader(str(asset))
    detailed = json.loads(reader.detailed_json())
    if reader.get_validation_state() != "Valid":
        raise ValueError("manifest chain is invalid")
    graph = reachable_manifests(detailed)
    manifests = detailed["manifests"]
    ordered = sorted(graph["nodes"], key=lambda label: graph["depth"][label], reverse=True)
    steps = []
    current_size = source_size
    for label in ordered[1:]:
        edits = [
            item for item in action_items(manifests[label])
            if item.get("action") != "c2pa.opened"
        ]
        if len(edits) != 1:
            raise ValueError(f"expected one edit action in {label}")
        step = parse_step(edits[0], current_size)
        steps.append(step)
        current_size = step["output_size_px"]
    return steps


def step_matrix(step: dict[str, Any]) -> np.ndarray:
    source_w, source_h = step["source_size_px"]
    output_w, output_h = step["output_size_px"]
    if step["type"] == "crop":
        x0, y0, x1, y1 = step["crop_box_px"]
        sx = output_w / (x1 - x0)
        sy = output_h / (y1 - y0)
        return np.array([[sx, 0.0, -sx * x0], [0.0, sy, -sy * y0], [0.0, 0.0, 1.0]])
    if step["type"] == "resize":
        return np.array([[output_w / source_w, 0.0, 0.0], [0.0, output_h / source_h, 0.0], [0.0, 0.0, 1.0]])
    return np.eye(3, dtype=np.float64)


def compose_steps(steps: list[dict[str, Any]]) -> np.ndarray:
    composed = np.eye(3, dtype=np.float64)
    for step in steps:
        composed = step_matrix(step) @ composed
    return composed


def grid_matrix(matrix: np.ndarray, source_size: list[int], output_size: list[int]) -> np.ndarray:
    source_w, source_h = source_size
    output_w, output_h = output_size
    source_to_grid = np.array([[64 / source_w, 0, 0], [0, 64 / source_h, 0], [0, 0, 1]], dtype=float)
    output_to_grid = np.array([[64 / output_w, 0, 0], [0, 64 / output_h, 0], [0, 0, 1]], dtype=float)
    return output_to_grid @ matrix @ np.linalg.inv(source_to_grid)


def unpack64(value: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(value), dtype=np.uint8))
    if bits.size != 4096:
        raise ValueError("signed bitmap is not 64x64")
    return bits.reshape(64, 64).astype(np.float32)


def apply_steps(mask: np.ndarray, steps: list[dict[str, Any]]) -> np.ndarray:
    current = mask.astype(bool)
    for step in steps:
        if step["type"] == "crop":
            x0, y0, x1, y1 = step["crop_box_px"]
            current = current[y0:y1, x0:x1]
            expected = step["output_size_px"]
            if [current.shape[1], current.shape[0]] != expected:
                current = np.asarray(
                    Image.fromarray(current.astype(np.uint8) * 255).resize(tuple(expected), Image.Resampling.NEAREST),
                    dtype=np.uint8,
                ) > 127
        elif step["type"] == "resize":
            current = np.asarray(
                Image.fromarray(current.astype(np.uint8) * 255).resize(
                    tuple(step["output_size_px"]), Image.Resampling.NEAREST
                ),
                dtype=np.uint8,
            ) > 127
        elif step["type"] != "inpaint":
            raise ValueError(f"unknown step: {step}")
    return current


def downsample64(mask: np.ndarray) -> np.ndarray:
    return (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize((64, 64), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        ) > 127
    ).astype(np.float32)


def project64(mask: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(matrix)
    transformed = Image.fromarray((mask * 255).astype(np.uint8)).transform(
        (64, 64), Image.Transform.AFFINE,
        tuple(float(value) for value in inverse[:2].reshape(-1)),
        resample=Image.Resampling.NEAREST, fillcolor=0,
    )
    return (np.asarray(transformed, dtype=np.uint8) > 127).astype(np.float32)


def merge_sign_rows(
    experiment: Path, count: int, expected_records: int
) -> list[dict[str, Any]]:
    rows = [
        row
        for index in range(count)
        for row in load_jsonl(experiment / "sign" / f"rows.part-{index:02d}.jsonl")
    ]
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique multistep sign rows")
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
        raise FileExistsError("refusing to overwrite multistep audit")
    pixels = {row["case_id"]: row for row in load_jsonl(experiment / "rows.jsonl")}
    wam = {row["case_id"]: row for row in load_jsonl(experiment / "wam/rows.jsonl")}
    signed = {
        row["case_id"]: row
        for row in merge_sign_rows(
            experiment, args.num_sign_shards, args.expected_sources * 4
        )
    }
    if set(pixels) != set(wam) or set(pixels) != set(signed):
        raise RuntimeError("multistep cohorts differ")
    metadata = {
        int(row["index"]): row
        for row in load_json(Path(__file__).resolve().parents[2] / "results/centered_cropping/sdxl_signed/embed_meta.json")["images"]
    }
    root = Path(__file__).resolve().parents[2]
    rows = []
    for ordinal, case_id in enumerate(sorted(pixels), start=1):
        pixel, detector, sign = pixels[case_id], wam[case_id], signed[case_id]
        full = experiment / sign["full_relpath"]
        broken = experiment / sign["broken_relpath"]
        if sha256_file(full) != sign["full_sha256"] or sha256_file(broken) != sign["broken_sha256"]:
            raise RuntimeError(f"signed multistep artifact changed: {case_id}")
        if decoded_rgb_key(full)[0] != detector["pixel_key"] or decoded_rgb_key(broken)[0] != detector["pixel_key"]:
            raise RuntimeError(f"signed pixels differ from WAM input: {case_id}")
        full_inspection = inspect_asset(full)
        broken_inspection = inspect_asset(broken)
        parsed_steps = chain_steps(full, pixel["source_size_px"])
        if parsed_steps != pixel["steps"]:
            raise RuntimeError(f"manifest steps differ from frozen steps: {case_id}: {parsed_steps}")
        composed = compose_steps(parsed_steps)
        signed_mask = unpack64(full_inspection["region"]["bitmap64"])
        matrix64 = grid_matrix(composed, pixel["source_size_px"], pixel["output_size_px"])
        declared_mask = project64(signed_mask, matrix64)
        declared_retention = area_retention(signed_mask, matrix64, 64, 64)
        signed_scope_source = np.asarray(
            Image.fromarray((signed_mask * 255).astype(np.uint8)).resize(
                tuple(pixel["source_size_px"]), Image.Resampling.NEAREST
            ), dtype=np.uint8,
        ) > 127
        signed_scope_final = apply_steps(signed_scope_source, parsed_steps)
        signed_scope_mask = downsample64(signed_scope_final)
        signed_scope_retention = center_sampled_visible_fraction(
            signed_scope_source, composed, pixel["output_size_px"][0], pixel["output_size_px"][1]
        )
        meta = metadata[int(pixel["source_index"])]
        source_mask = np.asarray(
            Image.open(root / "datasets/masks/sdxl" / f"{Path(meta['input_image']).stem}_mask.png").convert("L"),
            dtype=np.uint8,
        ) > 127
        source_mask_final = apply_steps(source_mask, parsed_steps)
        source_oracle_mask = downsample64(source_mask_final)
        source_oracle_retention = center_sampled_visible_fraction(
            source_mask, composed, pixel["output_size_px"][0], pixel["output_size_px"][1]
        )
        probability_path = experiment / detector["probability_relpath"]
        if sha256_file(probability_path) != detector["probability_sha256"]:
            raise RuntimeError(f"probability changed: {case_id}")
        with np.load(probability_path, allow_pickle=False) as arrays:
            probability = arrays["spatial_probability"]
        declared_probability = logit_mean(probability, declared_mask)
        signed_scope_probability = logit_mean(probability, signed_scope_mask)
        source_oracle_probability = logit_mean(probability, source_oracle_mask)
        reference = full_inspection["region_assertion"]["reference_bits"]
        full_audit = audit_protocol_v2(
            lineage=full_inspection["lineage_state"], reference_state=full_inspection["reference_source"],
            semantics=full_inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=declared_retention, logit_in_region=declared_probability,
        )
        signed_scope_audit = audit_protocol_v2(
            lineage=full_inspection["lineage_state"], reference_state=full_inspection["reference_source"],
            semantics=full_inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=signed_scope_retention, logit_in_region=signed_scope_probability,
        )
        source_oracle_audit = audit_protocol_v2(
            lineage=full_inspection["lineage_state"], reference_state=full_inspection["reference_source"],
            semantics=full_inspection["chain_semantics"], reference_bits=reference,
            decoded_bits=detector["decoded_bits"], required_matches=24,
            region_retention=source_oracle_retention, logit_in_region=source_oracle_probability,
        )
        broken_audit = audit_protocol_v2(
            lineage=broken_inspection["lineage_state"], reference_state=broken_inspection["reference_source"],
            semantics=broken_inspection["chain_semantics"], reference_bits=None, decoded_bits=None,
            required_matches=24, region_retention=None, logit_in_region=None,
        )
        same_intersection = int(np.count_nonzero((declared_mask > 0.5) & (signed_scope_mask > 0.5)))
        same_union = int(np.count_nonzero((declared_mask > 0.5) | (signed_scope_mask > 0.5)))
        checks = {
            "full_manifest_valid": full_inspection["manifest_valid"],
            "three_manifest_chain": full_inspection["manifest_count"] == 3,
            "ancestor_depth_two": full_inspection["reference_source"] == "signed-ancestor" and full_inspection["reference_depth"] == 2,
            "parent_validated": full_inspection["parent_manifest_validated"],
            "parsed_two_steps": len(parsed_steps) == 2,
            "retention_within_tolerance": abs(declared_retention - signed_scope_retention) <= tolerance,
            "evidence_matches_oracle": full_audit["evidence"] == signed_scope_audit["evidence"],
            "broken_manifest_valid": broken_inspection["manifest_valid"],
            "broken_no_reference": broken_inspection["reference_source"] == "no-reference",
            "broken_discontinuity": broken_audit["lineage"] == "discontinuity" and broken_audit["policy_verdict"] == "discontinuity",
        }
        rows.append(
            {
                "case_id": case_id,
                "source_index": pixel["source_index"],
                "condition": pixel["condition"],
                "match_count": full_audit["match_count"],
                "declared_retention": declared_retention,
                "signed_scope_oracle_retention": signed_scope_retention,
                "source_mask_oracle_retention": source_oracle_retention,
                "same_scope_retention_abs_delta": abs(declared_retention - signed_scope_retention),
                "declared_spatial_probability": declared_probability,
                "signed_scope_oracle_spatial_probability": signed_scope_probability,
                "source_mask_oracle_spatial_probability": source_oracle_probability,
                "same_scope_projection_iou": same_intersection / max(same_union, 1),
                "full_evidence": full_audit["evidence"],
                "signed_scope_oracle_evidence": signed_scope_audit["evidence"],
                "source_mask_oracle_evidence": source_oracle_audit["evidence"],
                "full_policy_verdict": full_audit["policy_verdict"],
                "broken_lineage": broken_audit["lineage"],
                "broken_evidence": broken_audit["evidence"],
                "broken_policy_verdict": broken_audit["policy_verdict"],
                "full_manifest_sha256": sign["full_sha256"],
                "broken_manifest_sha256": sign["broken_sha256"],
                "checks": checks,
            }
        )
        if ordinal % 100 == 0 or ordinal == len(rows):
            print(f"multistep audit {ordinal}/{len(rows)}", flush=True)
    with output_rows.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    failures = [row for row in rows if not all(row["checks"].values())]
    summary = {
        "schema": "v49-stage3-multistep-audit-1",
        "records": len(rows),
        "full_valid_manifests": sum(row["checks"]["full_manifest_valid"] for row in rows),
        "broken_valid_manifests": sum(row["checks"]["broken_manifest_valid"] for row in rows),
        "engineering_failures": len(failures),
        "failure_case_ids": [row["case_id"] for row in failures],
        "same_scope_max_retention_abs_delta": max(row["same_scope_retention_abs_delta"] for row in rows),
        "same_scope_min_projection_iou": min(row["same_scope_projection_iou"] for row in rows),
        "same_scope_evidence_mismatches": sum(row["full_evidence"] != row["signed_scope_oracle_evidence"] for row in rows),
        "source_mask_evidence_mismatches": sum(row["full_evidence"] != row["source_mask_oracle_evidence"] for row in rows),
        "broken_discontinuity": sum(row["broken_policy_verdict"] == "discontinuity" for row in rows),
        "per_condition": {
            condition: {
                "n": len(subset),
                "message_escapes": sum(row["match_count"] < 24 for row in subset),
                "evidence_states": dict(Counter(row["full_evidence"] for row in subset)),
                "full_policy_verdicts": dict(Counter(row["full_policy_verdict"] for row in subset)),
                "broken_policy_verdicts": dict(Counter(row["broken_policy_verdict"] for row in subset)),
                "same_scope_max_retention_abs_delta": max(row["same_scope_retention_abs_delta"] for row in subset),
                "same_scope_median_projection_iou": statistics.median(row["same_scope_projection_iou"] for row in subset),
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
        "acceptance_passed": len(failures) == 0,
    }
    atomic_json(output_summary, summary)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit("multistep engineering acceptance failed; inspect rows")


if __name__ == "__main__":
    main()
