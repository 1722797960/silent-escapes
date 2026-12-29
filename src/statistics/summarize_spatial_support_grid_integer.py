"""Summarize the audited pooled v54 spatial-support experiment.

The reporting unit is the source image.  Strict escape rates condition on a
successful zero-crop decode for the same spatial-support construction.  The
script reports the original cohort, the prompt-disjoint extension, and their
pooled rerun separately so that the post-hoc breadth extension remains
traceable.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from spatial_support_grid_integer import load_registry


DEFAULT_CONFIG = ROOT / "configs/experiments/spatial_support_integer.json"
DEFAULT_INPUT = ROOT / "artifacts/spatial_support/integer"


def bootstrap_ci(values: Iterable[float], repeats: int, seed: int) -> list[float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, array.size, size=(repeats, array.size))
    return [float(value) for value in np.percentile(array[sampled].mean(axis=1), [2.5, 97.5])]


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups = {
        "original_200": [row for row in rows if row["cohort"] == "original_benchmark"],
        "extension_400": [row for row in rows if row["cohort"] == "prompt_disjoint_extension"],
        "pooled_600": list(rows),
        "pooled_sdxl_400": [row for row in rows if row["generator"] == "sdxl"],
        "pooled_pixart_alpha_200": [row for row in rows if row["generator"] == "pixart_alpha"],
        "extension_sdxl_200": [
            row for row in rows
            if row["cohort"] == "prompt_disjoint_extension" and row["generator"] == "sdxl"
        ],
        "extension_pixart_alpha_200": [
            row for row in rows
            if row["cohort"] == "prompt_disjoint_extension" and row["generator"] == "pixart_alpha"
        ],
    }
    expected = {
        "original_200": 200,
        "extension_400": 400,
        "pooled_600": 600,
        "pooled_sdxl_400": 400,
        "pooled_pixart_alpha_200": 200,
        "extension_sdxl_200": 200,
        "extension_pixart_alpha_200": 200,
    }
    for name, members in groups.items():
        if len(members) != expected[name]:
            raise RuntimeError(f"unexpected group size for {name}: {len(members)}")
    return groups


def verify_audits(paths: list[Path], expected_sources: int, expected_cases: int) -> dict[str, Any]:
    if not paths:
        raise RuntimeError("at least one independent audit report is required")
    reports = [read_json(path.resolve()) for path in paths]
    if any(report.get("status") != "pass" for report in reports):
        raise RuntimeError("not all independent audit reports passed")
    shard_pairs = {(int(report["num_shards"]), int(report["shard_index"])) for report in reports}
    shard_counts = {pair[0] for pair in shard_pairs}
    if len(shard_counts) != 1:
        raise RuntimeError("audit reports disagree on shard count")
    num_shards = shard_counts.pop()
    if shard_pairs != {(num_shards, index) for index in range(num_shards)}:
        raise RuntimeError("audit shard set is incomplete")
    sources = sum(int(report["sources"]) for report in reports)
    cases = sum(int(report["cases"]) for report in reports)
    reruns = sum(int(report["detector_rerun_cases"]) for report in reports)
    if (sources, cases, reruns) != (expected_sources, expected_cases, expected_cases):
        raise RuntimeError(f"audit totals mismatch: sources={sources}, cases={cases}, reruns={reruns}")
    return {
        "reports": [str(path.resolve()) for path in paths],
        "report_sha256": [sha256_file(path.resolve()) for path in paths],
        "sources": sources,
        "cases": cases,
        "detector_rerun_cases": reruns,
        "max_integer_energy_error": max(int(report["max_integer_energy_error"]) for report in reports),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--audit", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    registry_path, registry_rows = load_registry(config, None, None)
    input_root = args.input_root.resolve()
    expected_sources = int(config["source_count"])
    expected_cases = expected_sources * len(config["conditions"]) * len(config["removed_area_fractions"])
    audit = verify_audits(args.audit, expected_sources, expected_cases)
    groups = group_rows(registry_rows)

    source_cases: dict[str, dict[tuple[str, float], dict[str, Any]]] = {}
    source_info: dict[str, dict[str, Any]] = {}
    for record in registry_rows:
        source_id = record["source_id"]
        metadata_path = input_root / "metadata" / record["cohort"] / f"{source_id}.json"
        metadata = read_json(metadata_path)
        cases = {(case["condition"], float(case["rho_requested"])): case for case in metadata["cases"]}
        if len(cases) != len(config["conditions"]) * len(config["removed_area_fractions"]):
            raise RuntimeError(f"incomplete case matrix: {source_id}")
        source_cases[source_id] = cases
        source_info[source_id] = record

    repeats = int(config["statistics"]["bootstrap_resamples"])
    curves: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    subject_condition = "subject_region"
    for group_offset, (group_name, members) in enumerate(groups.items()):
        member_ids = [row["source_id"] for row in members]
        for condition_offset, condition in enumerate(config["conditions"]):
            eligible_ids = [
                source_id for source_id in member_ids
                if bool(source_cases[source_id][(condition, 0.0)]["detected"])
            ]
            for rho_offset, rho_value in enumerate(config["removed_area_fractions"]):
                rho = float(rho_value)
                raw_escape = [not bool(source_cases[source_id][(condition, rho)]["detected"]) for source_id in member_ids]
                strict_escape = [not bool(source_cases[source_id][(condition, rho)]["detected"]) for source_id in eligible_ids]
                bit_accuracy = [float(source_cases[source_id][(condition, rho)]["bit_accuracy"]) for source_id in eligible_ids]
                seed = 541100 + group_offset * 1000 + condition_offset * 100 + rho_offset
                curves.append({
                    "group": group_name,
                    "condition": condition,
                    "rho": rho,
                    "all_n": len(member_ids),
                    "raw_escape_n": int(sum(raw_escape)),
                    "raw_escape_rate_pct": 100.0 * float(np.mean(raw_escape)),
                    "eligible_n": len(eligible_ids),
                    "strict_escape_n": int(sum(strict_escape)),
                    "strict_escape_rate_pct": 100.0 * float(np.mean(strict_escape)),
                    "strict_escape_ci95_pct": [100.0 * value for value in bootstrap_ci(strict_escape, repeats, seed)],
                    "eligible_bit_accuracy_mean": float(np.mean(bit_accuracy)),
                    "eligible_bit_accuracy_ci95": bootstrap_ci(bit_accuracy, repeats, seed + 50000),
                })

                if condition == subject_condition:
                    continue
                joint_eligible = [
                    source_id for source_id in member_ids
                    if bool(source_cases[source_id][(condition, 0.0)]["detected"])
                    and bool(source_cases[source_id][(subject_condition, 0.0)]["detected"])
                ]
                differences = [
                    float(not source_cases[source_id][(condition, rho)]["detected"])
                    - float(not source_cases[source_id][(subject_condition, rho)]["detected"])
                    for source_id in joint_eligible
                ]
                paired.append({
                    "group": group_name,
                    "condition": condition,
                    "reference_condition": subject_condition,
                    "rho": rho,
                    "joint_eligible_n": len(joint_eligible),
                    "paired_escape_difference_pp": 100.0 * float(np.mean(differences)),
                    "paired_difference_ci95_pp": [
                        100.0 * value for value in bootstrap_ci(differences, repeats, seed + 90000)
                    ],
                })

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_fields = list(curves[0].keys())
    with (output_dir / "curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=curve_fields)
        writer.writeheader()
        writer.writerows(curves)
    paired_fields = list(paired[0].keys())
    with (output_dir / "paired_differences.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=paired_fields)
        writer.writeheader()
        writer.writerows(paired)

    payload = {
        "schema": "v54-spatial-support-summary-2",
        "analysis_status": config["analysis_status"],
        "strict_escape_definition": "same-condition zero-crop decode succeeds, edited decode fails",
        "independent_unit": "source_image",
        "bootstrap_resamples": repeats,
        "calibration_sources_excluded": int(config["calibration_sources_excluded"]),
        "config_sha256": sha256_file(config_path),
        "registry_sha256": sha256_file(registry_path),
        "audit": audit,
        "groups": {name: len(members) for name, members in groups.items()},
        "curves": curves,
        "paired_differences": paired,
    }
    atomic_write_json(output_dir / "summary.json", payload)
    print(json.dumps({
        "status": "pass",
        "groups": payload["groups"],
        "curve_rows": len(curves),
        "paired_rows": len(paired),
        "summary": str(output_dir / "summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
