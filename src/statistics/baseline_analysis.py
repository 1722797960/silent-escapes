#!/usr/bin/env python3
"""CPU-only stage-1 analyses for Silent Escapes v49.

This script never signs assets and never invokes the detector. It consumes the
accepted protocol-v2 rows, source-resolution SAM masks, and frozen pixel-cache
outputs. The 64x64 branch is an executable compatibility check: every regenerated
mask, retention value, spatial probability, and evidence state must reproduce the
accepted protocol-v2 result before any resolution ablation is reported.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from provenance_cache import PixelCache


ROOT = Path(__file__).resolve().parents[2]
REVIEW = {"region-removed", "signal-suppressed"}


from src.shared_io import load_json


from src.shared_io import load_jsonl


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


from src.shared_io import sha256_file


def classify(match_count: int, retention: float, probability: float) -> str:
    if match_count >= 24:
        return "message-detected"
    if retention < 0.05:
        return "region-removed"
    if probability < 0.50:
        return "signal-suppressed"
    return "silent-other"


def unpack_bitmap(encoded: str, grid: int = 64) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8))
    if bits.size != grid * grid:
        raise ValueError(f"expected {grid * grid} bits, observed {bits.size}")
    return bits.reshape(grid, grid).astype(np.uint8)


def regenerate_grid(mask: np.ndarray, grid: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = image.resize((grid, grid), Image.Resampling.BILINEAR)
    return (np.asarray(resized) > 127).astype(np.uint8)


def map_grid(grid_mask: np.ndarray, crop_frac: float, source_width: int,
             source_height: int) -> tuple[np.ndarray, float]:
    grid_h, grid_w = grid_mask.shape
    if crop_frac == 0:
        return grid_mask.astype(np.float32), 1.0
    margin_x = int(round(source_width * crop_frac))
    margin_y = int(round(source_height * crop_frac))
    x0, y0 = margin_x, margin_y
    x1, y1 = source_width - margin_x, source_height - margin_y
    gx0 = max(0, min(grid_w, int(math.floor(x0 * grid_w / source_width))))
    gy0 = max(0, min(grid_h, int(math.floor(y0 * grid_h / source_height))))
    gx1 = max(gx0 + 1, min(grid_w, int(math.ceil(x1 * grid_w / source_width))))
    gy1 = max(gy0 + 1, min(grid_h, int(math.ceil(y1 * grid_h / source_height))))
    kept = grid_mask[gy0:gy1, gx0:gx1]
    # Match provenance_helpers exactly: the signed bitmap is unpacked as
    # float32, and both sums/division therefore retain float32 arithmetic.
    kept_sum = kept.astype(np.float32, copy=False).sum(dtype=np.float32)
    original_sum = grid_mask.astype(np.float32, copy=False).sum(dtype=np.float32)
    retention = float(np.float32(kept_sum / max(float(original_sum), 1e-12)))
    mapped = np.asarray(
        Image.fromarray(kept.astype(np.uint8) * 255).resize(
            (grid_w, grid_h), Image.Resampling.NEAREST
        )
    )
    return (mapped > 127).astype(np.float32), retention


def spatial_probability(probability_map: np.ndarray, mapped: np.ndarray) -> float:
    tensor = torch.from_numpy(probability_map.astype(np.float32))[None, None]
    resized = functional.interpolate(
        tensor, size=mapped.shape, mode="bilinear", align_corners=False
    )[0, 0]
    mask = torch.from_numpy(mapped.astype(np.float32))
    return float((resized * mask).sum().item() / max(mask.sum().item(), 1e-12))


def mask_shape(mask: np.ndarray) -> dict[str, float]:
    area = int(mask.sum())
    total = mask.size
    if area == 0:
        return {"area_fraction": 0.0, "compactness": 0.0}
    padded = np.pad(mask.astype(bool), 1, constant_values=False)
    vertical = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    horizontal = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    perimeter = float(vertical + horizontal)
    compactness = 4.0 * math.pi * area / max(perimeter * perimeter, 1e-12)
    return {"area_fraction": area / total, "compactness": compactness}


def quartile_edges(values: Iterable[float]) -> list[float]:
    array = np.asarray(list(values), dtype=np.float64)
    return [float(value) for value in np.quantile(array, [0.25, 0.50, 0.75])]


def quartile_label(value: float, edges: list[float]) -> str:
    if value <= edges[0]:
        return "Q1"
    if value <= edges[1]:
        return "Q2"
    if value <= edges[2]:
        return "Q3"
    return "Q4"


def interval_label(value: float, edges: list[float], labels: list[str]) -> str:
    for upper, label in zip(edges, labels):
        if value < upper:
            return label
    return labels[-1]


def aggregate_bins(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row[field])].append(row)
    output = []
    for name, subset in sorted(buckets.items()):
        evidence = Counter(row["evidence"] for row in subset)
        reviewed = sum(evidence[name] for name in REVIEW)
        output.append({
            "bin": name,
            "escapes": len(subset),
            "reviewed": reviewed,
            "silent_other": evidence["silent-other"],
            "review_rate_pct": 100.0 * reviewed / len(subset),
            "evidence": dict(sorted(evidence.items())),
        })
    return output


def cohort_rows(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]],
                                     dict[str, np.ndarray]]:
    specifications = [
        {
            "generator": "SDXL",
            "rows": root / "results/centered_cropping/verified_sdxl/rows.jsonl",
            "meta": root / "results/centered_cropping/sdxl_signed/embed_meta.json",
            "masks": root / "datasets/masks/sdxl",
            "evidence": "trusted_evidence",
            "pixel_key": "pixel_cache_key",
        },
        {
            "generator": "PixArt-alpha",
            "rows": root / "results/centered_cropping/verified_pixart/audit_rows.jsonl",
            "meta": root / "results/centered_cropping/pixart_signed/embed_meta.json",
            "masks": root / "datasets/masks/pixart_alpha",
            "evidence": "evidence",
            "pixel_key": "pixel_key",
        },
    ]
    combined: list[dict[str, Any]] = []
    metadata: dict[str, dict[str, Any]] = {}
    masks: dict[str, np.ndarray] = {}
    for spec in specifications:
        rows = load_jsonl(spec["rows"])
        meta_rows = load_json(spec["meta"])["images"]
        meta_by_index = {int(row["index"]): row for row in meta_rows}
        if len(rows) != 1800 or len(meta_by_index) != 200:
            raise RuntimeError(f"incomplete cohort: {spec['generator']}")
        for index, meta in meta_by_index.items():
            key = f"{spec['generator']}::{index:04d}"
            mask_path = spec["masks"] / f"{Path(meta['input_image']).stem}_mask.png"
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            masks[key] = mask.astype(np.uint8)
            metadata[key] = {**meta, "mask_path": str(mask_path)}
        for row in rows:
            index = int(row["image_index"])
            source_key = f"{spec['generator']}::{index:04d}"
            combined.append({
                "generator": spec["generator"],
                "source_key": source_key,
                "case_id": row["case_id"],
                "image_index": index,
                "crop_frac": float(row["crop_frac"]),
                "match_count": int(row["match_count"]),
                "region_retention": float(row["region_retention"]),
                "spatial_probability": float(row["logit_in_region"]),
                "evidence": row[spec["evidence"]],
                "pixel_key": row[spec["pixel_key"]],
            })
    if len(combined) != 3600 or len({row["case_id"] for row in combined}) != 3600:
        raise RuntimeError("expected 3,600 unique protocol-v2 cases")
    return combined, metadata, masks


def error_characterization(rows: list[dict[str, Any]], masks: dict[str, np.ndarray],
                           output: Path) -> dict[str, Any]:
    shapes = {key: mask_shape(mask) for key, mask in masks.items()}
    area_edges = quartile_edges(value["area_fraction"] for value in shapes.values())
    compact_edges = quartile_edges(value["compactness"] for value in shapes.values())
    escaped: list[dict[str, Any]] = []
    for original in rows:
        if original["match_count"] >= 24:
            continue
        row = dict(original)
        shape = shapes[row["source_key"]]
        row.update(shape)
        row["area_quartile"] = quartile_label(shape["area_fraction"], area_edges)
        row["compactness_quartile"] = quartile_label(shape["compactness"], compact_edges)
        row["retention_bin"] = interval_label(
            row["region_retention"], [0.05, 0.25, 0.50, 0.75, float("inf")],
            ["[0,.05)", "[.05,.25)", "[.25,.50)", "[.50,.75)", "[.75,1]"],
        )
        row["probability_bin"] = interval_label(
            row["spatial_probability"], [0.25, 0.50, 0.75, float("inf")],
            ["[0,.25)", "[.25,.50)", "[.50,.75)", "[.75,1]"],
        )
        row["match_bin"] = interval_label(
            row["match_count"], [16, 20, float("inf")], ["0-15", "16-19", "20-23"]
        )
        escaped.append(row)

    with (output / "escape_characterization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(escaped[0]))
        writer.writeheader()
        writer.writerows(escaped)

    by_generator = {}
    for generator in sorted({row["generator"] for row in escaped}):
        subset = [row for row in escaped if row["generator"] == generator]
        evidence = Counter(row["evidence"] for row in subset)
        by_generator[generator] = {
            "escapes": len(subset),
            "reviewed": sum(evidence[name] for name in REVIEW),
            "silent_other": evidence["silent-other"],
            "evidence": dict(sorted(evidence.items())),
        }
    return {
        "schema": "v49-stage1-error-characterization-1",
        "scope": "protocol-v2 escapes only (match_count < 24)",
        "area_quartile_edges": area_edges,
        "compactness_quartile_edges": compact_edges,
        "by_generator": by_generator,
        "strata": {
            field: aggregate_bins(escaped, field)
            for field in (
                "generator", "crop_frac", "retention_bin", "probability_bin",
                "match_bin", "area_quartile", "compactness_quartile",
            )
        },
    }


def paired_policy_matrix(root: Path, output: Path) -> dict[str, Any]:
    path = root / "results/source_claims/manifest_matrix/rows.jsonl"
    rows = load_jsonl(path)
    if len(rows) != 8000:
        raise RuntimeError("expected 8,000 manifest-matrix rows")
    preserving = {
        "honest-ancestor-ai-child-omits", "honest-current-ai",
        "issuer-claims-digital-capture", "issuer-claims-digital-creation",
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["base_case_id"]].append(row)
    if len(groups) != 1600 or any(len(group) != 5 for group in groups.values()):
        raise RuntimeError("manifest matrix is not a complete 1,600 x 5 design")

    invariant = 0
    metric_mismatches = 0
    for group in groups.values():
        kept = [row for row in group if row["condition"] in preserving]
        evidence = {row["evidence"] for row in kept}
        metrics = {
            (row["match_count"], row["region_retention"], row["logit_in_region"])
            for row in kept
        }
        invariant += len(evidence) == 1
        metric_mismatches += len(metrics) != 1

    matrix = Counter(
        (row["dataset"], row["condition"], row["evidence"], row["policy_verdict"])
        for row in rows
    )
    matrix_rows = [
        {"dataset": key[0], "condition": key[1], "evidence": key[2],
         "policy_verdict": key[3], "count": count}
        for key, count in sorted(matrix.items())
    ]
    with (output / "evidence_policy_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix_rows[0]))
        writer.writeheader()
        writer.writerows(matrix_rows)
    return {
        "schema": "v49-stage1-evidence-policy-matrix-1",
        "rows": len(rows),
        "base_assets": len(groups),
        "lineage_preserving_conditions": sorted(preserving),
        "evidence_invariant_assets": invariant,
        "evidence_invariance_rate_pct": 100.0 * invariant / len(groups),
        "metric_mismatch_assets": metric_mismatches,
        "matrix": matrix_rows,
        "source_sha256": sha256_file(path),
    }


def grid_resolution_ablation(rows: list[dict[str, Any]], metadata: dict[str, dict[str, Any]],
                             masks: dict[str, np.ndarray], root: Path, output: Path,
                             grids: list[int]) -> dict[str, Any]:
    cache = PixelCache(root / "results/source_claims/detector_cache/cache")
    source_grids: dict[tuple[str, int], np.ndarray] = {}
    source_shapes: dict[str, tuple[int, int]] = {}
    for source_key, mask in masks.items():
        source_shapes[source_key] = (mask.shape[1], mask.shape[0])
        for grid in grids:
            source_grids[(source_key, grid)] = regenerate_grid(mask, grid)
        regenerated64 = source_grids[(source_key, 64)]
        signed64 = unpack_bitmap(metadata[source_key]["bitmap64"])
        if not np.array_equal(regenerated64, signed64):
            changed = int(np.count_nonzero(regenerated64 != signed64))
            raise RuntimeError(
                f"source-resolution regeneration differs from signed bitmap64: "
                f"{source_key} ({changed} cells)"
            )

    detailed: list[dict[str, Any]] = []
    durations: dict[int, list[float]] = defaultdict(list)
    for ordinal, row in enumerate(rows, 1):
        entry = cache.get(row["pixel_key"])
        if entry is None:
            raise RuntimeError(f"pixel cache miss: {row['case_id']}")
        probability_map = entry["mask_logits"]
        width, height = source_shapes[row["source_key"]]
        for grid in grids:
            start = time.perf_counter()
            mapped, retention = map_grid(
                source_grids[(row["source_key"], grid)], row["crop_frac"], width, height
            )
            probability = spatial_probability(probability_map, mapped)
            elapsed = time.perf_counter() - start
            durations[grid].append(elapsed)
            evidence = classify(row["match_count"], retention, probability)
            if grid == 64:
                if not math.isclose(retention, row["region_retention"], abs_tol=1e-12, rel_tol=0):
                    raise RuntimeError(f"G=64 retention mismatch: {row['case_id']}")
                if not math.isclose(probability, row["spatial_probability"], abs_tol=1e-12, rel_tol=0):
                    raise RuntimeError(
                        f"G=64 probability mismatch: {row['case_id']} "
                        f"{probability} != {row['spatial_probability']}"
                    )
                if evidence != row["evidence"]:
                    raise RuntimeError(f"G=64 evidence mismatch: {row['case_id']}")
            detailed.append({
                "generator": row["generator"], "case_id": row["case_id"],
                "crop_frac": row["crop_frac"], "match_count": row["match_count"],
                "grid": grid, "storage_bytes": math.ceil(grid * grid / 8),
                "region_retention": retention,
                "spatial_probability": probability,
                "evidence": evidence,
            })
        if ordinal % 200 == 0:
            print(f"grid ablation {ordinal}/{len(rows)}", flush=True)

    with (output / "grid_resolution_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed[0]))
        writer.writeheader()
        writer.writerows(detailed)

    baseline = {
        row["case_id"]: row for row in detailed if row["grid"] == 64
    }
    summaries = []
    for grid in grids:
        subset = [row for row in detailed if row["grid"] == grid]
        escapes = [row for row in subset if row["match_count"] < 24]
        evidence = Counter(row["evidence"] for row in subset)
        reviewed = sum(row["evidence"] in REVIEW for row in escapes)
        transitions = Counter(
            (baseline[row["case_id"]]["evidence"], row["evidence"]) for row in subset
        )

        def grouped(field: str) -> list[dict[str, Any]]:
            result = []
            for value in sorted({row[field] for row in subset}, key=str):
                group = [row for row in subset if row[field] == value]
                group_escapes = [row for row in group if row["match_count"] < 24]
                group_evidence = Counter(row["evidence"] for row in group)
                group_reviewed = sum(row["evidence"] in REVIEW for row in group_escapes)
                result.append({
                    field: value,
                    "cases": len(group),
                    "escapes": len(group_escapes),
                    "reviewed_escapes": group_reviewed,
                    "review_rate_pct": (
                        100.0 * group_reviewed / len(group_escapes) if group_escapes else None
                    ),
                    "evidence": dict(sorted(group_evidence.items())),
                })
            return result

        summaries.append({
            "grid": grid,
            "storage_bytes_per_mask": math.ceil(grid * grid / 8),
            "cases": len(subset),
            "escapes": len(escapes),
            "reviewed_escapes": reviewed,
            "review_rate_pct": 100.0 * reviewed / len(escapes),
            "evidence": dict(sorted(evidence.items())),
            "changed_from_64": sum(n for (a, b), n in transitions.items() if a != b),
            "transitions_from_64": [
                {"from": key[0], "to": key[1], "count": count}
                for key, count in sorted(transitions.items())
            ],
            "projection_time_ms_mean": 1000.0 * statistics.fmean(durations[grid]),
            "projection_time_ms_median": 1000.0 * statistics.median(durations[grid]),
            "by_generator": grouped("generator"),
            "by_crop_frac": grouped("crop_frac"),
        })
    return {
        "schema": "v49-stage1-grid-resolution-1",
        "mask_rasterization": "source mask -> bilinear GxG -> threshold >127",
        "crop_mapping": "source-pixel crop -> floor/ceil grid cells -> nearest GxG",
        "spatial_output": "cached detector probability -> bilinear GxG align_corners=False",
        "operating_point": {"required_matches": 24, "retention_floor": 0.05,
                            "suppression_threshold": 0.50},
        "g64_compatibility_cases": len(rows),
        "g64_compatibility_passed": True,
        "summaries": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64, 128, 256])
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if 64 not in args.grids or any(grid <= 0 for grid in args.grids):
        raise ValueError("grids must be positive and include compatibility grid 64")

    rows, metadata, masks = cohort_rows(root)
    error = error_characterization(rows, masks, output)
    policy = paired_policy_matrix(root, output)
    grid = grid_resolution_ablation(rows, metadata, masks, root, output, sorted(set(args.grids)))
    provenance = {
        "script_sha256": sha256_file(Path(__file__)),
        "inputs": {
            str(path.relative_to(root)): sha256_file(path)
            for path in (
                root / "results/centered_cropping/verified_sdxl/rows.jsonl",
                root / "results/centered_cropping/verified_pixart/audit_rows.jsonl",
                root / "results/source_claims/manifest_matrix/rows.jsonl",
                root / "results/centered_cropping/sdxl_signed/embed_meta.json",
                root / "results/centered_cropping/pixart_signed/embed_meta.json",
            )
        },
        "gpu_inference_calls": 0,
        "signing_calls": 0,
    }
    summary = {"error_characterization": error, "paired_policy_matrix": policy,
               "grid_resolution_ablation": grid, "provenance": provenance}
    atomic_json(output / "summary.json", summary)
    artifacts = {
        path.name: sha256_file(path)
        for path in sorted(output.iterdir()) if path.is_file()
    }
    atomic_json(output / "artifact_hashes.json", artifacts)
    print(json.dumps({
        "output": str(output),
        "by_generator": error["by_generator"],
        "policy_invariance_pct": policy["evidence_invariance_rate_pct"],
        "grid_summaries": grid["summaries"],
        "artifacts": artifacts,
    }, indent=2))


if __name__ == "__main__":
    main()
