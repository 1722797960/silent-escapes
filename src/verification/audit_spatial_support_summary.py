"""Independently verify counts and point estimates in the v54 spatial summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from spatial_support_grid_integer import load_registry


def members(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "original_200": [row for row in rows if row["cohort"] == "original_benchmark"],
        "extension_400": [row for row in rows if row["cohort"] == "prompt_disjoint_extension"],
        "pooled_600": rows,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    registry_path, registry_rows = load_registry(config, None, None)
    summary_path = args.summary.resolve()
    summary = read_json(summary_path)
    if summary["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("summary/config hash mismatch")
    if summary["registry_sha256"] != sha256_file(registry_path):
        raise RuntimeError("summary/registry hash mismatch")

    cases: dict[str, dict[tuple[str, float], dict[str, Any]]] = {}
    input_root = args.input_root.resolve()
    for record in registry_rows:
        metadata = read_json(input_root / "metadata" / record["cohort"] / f"{record['source_id']}.json")
        cases[record["source_id"]] = {
            (case["condition"], float(case["rho_requested"])): case for case in metadata["cases"]
        }

    curve_lookup = {
        (row["group"], row["condition"], float(row["rho"])): row for row in summary["curves"]
    }
    paired_lookup = {
        (row["group"], row["condition"], float(row["rho"])): row
        for row in summary["paired_differences"]
    }
    checks = 0
    for group_name, records in members(registry_rows).items():
        source_ids = [record["source_id"] for record in records]
        if int(summary["groups"][group_name]) != len(source_ids):
            raise RuntimeError(f"group size mismatch: {group_name}")
        for condition in config["conditions"]:
            eligible = [source_id for source_id in source_ids if cases[source_id][(condition, 0.0)]["detected"]]
            for rho_value in config["removed_area_fractions"]:
                rho = float(rho_value)
                raw_escape_n = sum(not cases[source_id][(condition, rho)]["detected"] for source_id in source_ids)
                strict_escape_n = sum(not cases[source_id][(condition, rho)]["detected"] for source_id in eligible)
                row = curve_lookup[(group_name, condition, rho)]
                expected_rate = 100.0 * strict_escape_n / len(eligible)
                if (
                    int(row["all_n"]) != len(source_ids)
                    or int(row["raw_escape_n"]) != raw_escape_n
                    or int(row["eligible_n"]) != len(eligible)
                    or int(row["strict_escape_n"]) != strict_escape_n
                    or abs(float(row["strict_escape_rate_pct"]) - expected_rate) > 1e-12
                ):
                    raise RuntimeError(f"curve count mismatch: {group_name} {condition} {rho}")
                checks += 1

                if condition == "subject_region":
                    continue
                joint = [
                    source_id for source_id in source_ids
                    if cases[source_id][(condition, 0.0)]["detected"]
                    and cases[source_id][("subject_region", 0.0)]["detected"]
                ]
                difference_sum = sum(
                    int(not cases[source_id][(condition, rho)]["detected"])
                    - int(not cases[source_id][("subject_region", rho)]["detected"])
                    for source_id in joint
                )
                expected_difference = 100.0 * difference_sum / len(joint)
                paired_row = paired_lookup[(group_name, condition, rho)]
                if (
                    int(paired_row["joint_eligible_n"]) != len(joint)
                    or abs(float(paired_row["paired_escape_difference_pp"]) - expected_difference) > 1e-12
                ):
                    raise RuntimeError(f"paired count mismatch: {group_name} {condition} {rho}")
                checks += 1

    if checks != 441:
        raise RuntimeError(f"unexpected audit check count: {checks}")
    report = {
        "audit": "v54_spatial_support_summary_v2_audit",
        "status": "pass",
        "source_count": len(registry_rows),
        "curve_and_paired_checks": checks,
        "config_sha256": sha256_file(config_path),
        "registry_sha256": sha256_file(registry_path),
        "summary_sha256": sha256_file(summary_path),
    }
    atomic_write_json(args.output.resolve(), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
