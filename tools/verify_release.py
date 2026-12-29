#!/usr/bin/env python3
"""Validate the compact release and recompute headline paper values."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_experiment_results


ROOT = Path(__file__).resolve().parents[1]

# Frozen provenance digests recorded inside archived summary JSONs when those runs executed.
FROZEN_HISTORICAL_SCRIPT_SHA256 = {
    "sdxl_analysis": "af86864bd495f9282175bd532439dd28b5902cf05783ec5381b2932303441231",
    "pixart_audit": "1e00a432fcd37df00f100dfe507df7d3ac478d2a4f43b90cb996f6a9b3279f53",
    "pixart_analysis": "7fac1791dbc0eb636e8f4d80ece9606261fef9903476c9ae3a1aa5816cf8eb24",
    "placement_audit": "16e7cb13e9231a6bb9f467ce693715ebef56f7cd9d190e20afa47b8338dc3b0f",
    "placement_analysis": "57137d2e00883b6599d3232b1e3e471990c165471d674a4d155c8e2be5cdd155",
}


def load(relative: str):
    with (ROOT / relative).open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(relative: str) -> str:
    digest = hashlib.sha256()
    with (ROOT / relative).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(actual: float, expected: float, tolerance: float = 1e-3) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"expected {expected}, observed {actual}")


def curve_value(rows: list[dict], crop: float, field: str) -> float:
    row = next(item for item in rows if item["crop_frac"] == crop)
    return float(row[field])


def c1_value(rows: list[dict], method: str, rho: float, field: str) -> float:
    row = next(
        item for item in rows if item["method"] == method and item["rho"] == rho
    )
    return float(row[field])


def granularity_value(rows: list[dict], condition: str, rho: float, field: str) -> float:
    row = next(
        item
        for item in rows
        if item["condition"] == condition and float(item["rho"]) == rho
    )
    return float(row[field])


def main() -> int:
    files = verify_experiment_results.verify_checksums()
    required = [
        "README.md",
        "DATA.md",
        "DESIGN.md",
        "LICENSE",
        "REPRODUCIBILITY.md",
        "SECURITY.md",
        "run.py",
        "setup_env.sh",
        "src/image_editing/inpainting_common.py",
        "src/image_editing/inpainting_lama.py",
        "src/provenance/inpainting_resign.py",
        "src/verification/inpainting_audit.py",
        "src/statistics/summarize_inpainting.py",
        "src/watermarking/benign_controls_common.py",
        "src/watermarking/benign_controls_generate.py",
        "src/provenance/benign_controls_resign.py",
        "src/verification/benign_controls_audit.py",
        "src/statistics/summarize_benign_controls.py",
        "src/image_editing/benign_centered_crops.py",
        "src/provenance/lineage_ablation.py",
        "src/provenance/lineage_common.py",
        "src/provenance/resign_with_lineage.py",
        "src/provenance/read_region_lineage.py",
        "src/provenance/provenance_cache_finalize.py",
        "src/provenance/provenance_cache_inventory.py",
        "src/provenance/provenance_cache_warm.py",
        "src/provenance/provenance_manifest_matrix_cohort.py",
        "src/provenance/provenance_manifest_matrix.py",
        "src/provenance/provenance_centered_cache.py",
        "src/provenance/provenance_centered_verified.py",
        "src/provenance/provenance_sdxl_analysis.py",
        "src/provenance/provenance_pixart_cohort.py",
        "src/provenance/provenance_pixart_cohort_audit.py",
        "src/provenance/provenance_pixart_analysis.py",
        "src/provenance/provenance_placement_cohort.py",
        "src/provenance/provenance_placement_cohort_audit.py",
        "src/provenance/provenance_placement_cohort_verify.py",
        "src/provenance/provenance_placement_cohort_analysis.py",
        "src/provenance/provenance_geometry_lie_cohort.py",
        "src/provenance/provenance_geometry_trust_ablation.py",
        "src/provenance/benchmark_provenance.py",
        "src/watermarking/embed_region.py",
        "src/verification/audit_region.py",
        "src/watermarking/run_region_pipeline.py",
        "src/watermarking/granularity_control_common.py",
        "src/watermarking/granularity_control_embed.py",
        "src/verification/granularity_control_detect.py",
        "src/statistics/granularity_control_summarize.py",
        "src/verification/verify_support_native.py",
        "tests/test_inpainting_common.py",
        "tests/test_benign_controls_common.py",
        "tests/test_lineage_common.py",
        "tests/test_provenance_benchmark.py",
        "tests/test_provenance_cache_warm.py",
        "tests/test_provenance_manifest_matrix.py",
        "tests/test_provenance_manifest_matrix_cohort.py",
        "tests/test_provenance_sdxl_analysis.py",
        "tests/test_support_native.py",
        "configs/datasets.json",
        "configs/provenance.json",
        "configs/verification.json",
        "configs/watermarking.json",
        "configs/experiments/support_energy.json",
        "configs/experiments/provenance_manifest_matrix.json",
        "configs/experiments/provenance_centered_verified.json",
        "configs/experiments/provenance_pixart_cohort.json",
        "configs/experiments/provenance_placement_cohort.json",
        "configs/experiments/provenance_geometry_lie_cohort.json",
        "configs/experiments/provenance_geometry_trust_ablation.json",
        "configs/experiments/provenance_benchmark.json",
        "configs/reproduction/expanded_grid.json",
        "configs/reproduction/pooled_crop.json",
        "configs/reproduction/pooled_crop_verified.json",
        "configs/reproduction/spatial_support_integer.json",
        "configs/reproduction/spatial_support_native.json",
        "manifests/manifest_ai_edited.json",
        "results/baseline_replication/summary_500.json",
        "results/centered_cropping/sdxl/summary.json",
        "results/centered_cropping/pixart_alpha/summary.json",
        "results/crop_placement/original/attack_manifest.jsonl",
        "results/crop_placement/original/audit_rows.jsonl",
        "results/crop_placement/original/summary.json",
        "results/spatial_support/original/config_effective.json",
        "results/spatial_support/original/embed_rows.jsonl",
        "results/spatial_support/original/detection_subject_region.jsonl",
        "results/spatial_support/original/detection_random_compact_equal_area.jsonl",
        "results/spatial_support/original/detection_fullframe_native.jsonl",
        "results/spatial_support/original/detection_fullframe_energy_matched.jsonl",
        "results/spatial_support/original/detection_clean_reference.jsonl",
        "results/spatial_support/original/summary.json",
        "results/spatial_support/original/summary.csv",
        "results/spatial_support/original/verification.json",
        "results/inpainting/exact/audit.csv",
        "results/inpainting/exact/summary.json",
        "results/benign_editing/mild/audit.csv",
        "results/benign_editing/mild/audit.json",
        "results/benign_editing/mild/summary.json",
        "results/benign_editing/centered/audit_honest.csv",
        "results/benign_editing/centered/audit_honest.json",
        "results/benign_editing/centered/summary.json",
        "results/benign_editing/centered/environment.json",
        "results/provenance_lineage/rows.jsonl",
        "results/provenance_lineage/summary.json",
        "results/provenance_lineage/summary.md",
        "results/source_claims/manifest_matrix/rows.jsonl",
        "results/source_claims/manifest_matrix/summary.json",
        "results/source_claims/manifest_matrix/selected_cases.json",
        "results/source_claims/manifest_matrix/parent_index.json",
        "results/source_claims/detector_cache/rows.jsonl",
        "results/source_claims/detector_cache/summary.json",
        "results/region_aware_audit/sdxl/rows.jsonl",
        "results/region_aware_audit/sdxl/summary.json",
        "results/region_aware_audit/sdxl/report.md",
        "results/region_aware_audit/sdxl_analysis/rows.json",
        "results/region_aware_audit/sdxl_analysis/summary.json",
        "results/region_aware_audit/pixart/audit_rows.jsonl",
        "results/region_aware_audit/pixart/audit_summary.json",
        "results/region_aware_audit/pixart/verification_rows.jsonl",
        "results/region_aware_audit/pixart_analysis/rows.json",
        "results/region_aware_audit/pixart_analysis/summary.json",
        "results/region_aware_audit/placement/audit_summary.json",
        "results/region_aware_audit/placement/analysis/mask_aware_rows.json",
        "results/region_aware_audit/placement/analysis/summary.json",
        "results/calibration/calibration_cases.jsonl",
        "results/calibration/selected_thresholds.json",
        "results/calibration/without_overlap.json",
        "results/locked_test/locked_test_cases.jsonl",
        "results/locked_test/locked_test_report.json",
        "results/locked_test/locked_test_report_audit.json",
        "results/geometry_declaration/stress_test/rows.jsonl",
        "results/geometry_declaration/stress_test/summary.json",
        "results/geometry_declaration/editor_trust/rows.jsonl",
        "results/geometry_declaration/editor_trust/summary.json",
        "results/runtime_benchmark/rows.jsonl",
        "results/runtime_benchmark/summary.json",
        "results/runtime_benchmark/summary.csv",
        "results/runtime_benchmark/environment.json",
        "results/runtime_benchmark/report.md",
    ]
    missing = [path for path in required if not (ROOT / path).is_file()]
    if missing:
        raise AssertionError(f"missing release files: {missing}")

    # Verify all 14 experiment command registries point to valid src/ executables
    cmd_files = sorted((ROOT / "experiments").glob("*/commands.json"))
    if len(cmd_files) != 14:
        raise AssertionError(f"expected 14 experiment groups, observed {len(cmd_files)}")
    cmd_count = 0
    for cmd_file in cmd_files:
        registry = json.loads(cmd_file.read_text(encoding="utf-8"))
        for name, target in registry.items():
            if not target.startswith("src/") or not (ROOT / target).is_file():
                raise AssertionError(f"{cmd_file.parent.name}.{name} points to missing target {target}")
            cmd_count += 1
    if cmd_count != 132:
        raise AssertionError(f"expected 132 registered commands, observed {cmd_count}")

    baseline = load("results/baseline_replication/summary_500.json")
    close(float(baseline["wam_audit"]["metrics"]["TPR"]), 1.0)
    close(float(baseline["wam_audit"]["metrics"]["FPR"]), 0.0)

    sdxl = load("results/centered_cropping/sdxl/summary.json")
    pixart = load("results/centered_cropping/pixart_alpha/summary.json")
    close(curve_value(sdxl, 0.0, "detection_rate_pct"), 99.0)
    close(curve_value(sdxl, 0.2, "detection_rate_pct"), 62.5)
    close(curve_value(sdxl, 0.4, "detection_rate_pct"), 0.5)
    close(curve_value(pixart, 0.0, "detection_rate_pct"), 98.0)
    close(curve_value(pixart, 0.2, "detection_rate_pct"), 51.0)
    close(curve_value(pixart, 0.4, "detection_rate_pct"), 0.5)

    c1 = load("results/crop_placement/original/summary.json")["summary"]
    close(c1_value(c1, "center", 0.4, "escape_rate_pct"), 17.0)
    close(c1_value(c1, "mask_aware", 0.4, "escape_rate_pct"), 55.0)

    granularity = load("results/spatial_support/original/summary.json")
    granularity_rows = granularity["summary"]
    close(granularity_value(granularity_rows, "subject_region", 0.8, "escape_rate_pct"), 55.0)
    close(granularity_value(granularity_rows, "random_compact_equal_area", 0.8, "escape_rate_pct"), 18.5)
    close(granularity_value(granularity_rows, "fullframe_native", 0.8, "escape_rate_pct"), 0.5)
    close(granularity_value(granularity_rows, "fullframe_energy_matched", 0.8, "escape_rate_pct"), 27.0)
    close(float(granularity["quality"]["subject_region"]["mean_psnr_db"]), 42.4615, 1e-4)
    close(float(granularity["quality"]["fullframe_energy_matched"]["mean_psnr_db"]), 42.4615, 1e-4)
    if int(granularity["embedding_validation"]["subject_rgb_hash_matches"]) != 200:
        raise AssertionError("granularity control must match all 200 subject hashes")
    if int(granularity["embedding_validation"]["random_area_matches"]) != 200:
        raise AssertionError("granularity control must match all 200 random-region areas")
    if int(granularity["embedding_validation"]["random_wrap_count"]) != 0:
        raise AssertionError("granularity control random regions must not wrap")

    granularity_verification = load("results/spatial_support/original/verification.json")
    failed_checks = [
        key for key, value in granularity_verification["checks"].items() if value is not True
    ]
    if failed_checks:
        raise AssertionError(f"granularity verification failed: {failed_checks}")

    expected_jsonl_rows = {
        "results/crop_placement/original/attack_manifest.jsonl": 10_800,
        "results/crop_placement/original/audit_rows.jsonl": 10_800,
        "results/spatial_support/original/embed_rows.jsonl": 200,
        "results/spatial_support/original/detection_subject_region.jsonl": 1_800,
        "results/spatial_support/original/detection_random_compact_equal_area.jsonl": 1_800,
        "results/spatial_support/original/detection_fullframe_native.jsonl": 1_800,
        "results/spatial_support/original/detection_fullframe_energy_matched.jsonl": 1_800,
        "results/spatial_support/original/detection_clean_reference.jsonl": 200,
        "results/source_claims/manifest_matrix/rows.jsonl": 8_000,
        "results/source_claims/detector_cache/rows.jsonl": 1_600,
        "results/region_aware_audit/sdxl/rows.jsonl": 1_800,
        "results/region_aware_audit/pixart/audit_rows.jsonl": 1_800,
        "results/region_aware_audit/pixart/verification_rows.jsonl": 1_800,
        "results/geometry_declaration/stress_test/rows.jsonl": 2_400,
        "results/geometry_declaration/editor_trust/rows.jsonl": 4_800,
        "results/runtime_benchmark/rows.jsonl": 1_200,
    }
    for relative, expected in expected_jsonl_rows.items():
        with (ROOT / relative).open(encoding="utf-8") as handle:
            observed = sum(1 for line in handle if line.strip())
        if observed != expected:
            raise AssertionError(f"{relative}: expected {expected} rows, observed {observed}")

    inpainting = load("results/inpainting/exact/summary.json")
    if int(inpainting["n"]) != 200:
        raise AssertionError("inpainting summary must contain 200 assets")
    for invariant, observed in inpainting["invariants"].items():
        if int(observed) != 200:
            raise AssertionError(
                f"inpainting invariant {invariant}: expected 200, observed {observed}"
            )
    if int(inpainting["baseline_silent_escape"]["count"]) != 199:
        raise AssertionError("expected 199 baseline inpainting escapes")
    if int(inpainting["region_aware_recovery_among_escapes"]["count"]) != 199:
        raise AssertionError("expected all 199 inpainting escapes to be recovered")
    close(float(inpainting["median_bit_accuracy_before"]), 1.0)
    close(float(inpainting["median_bit_accuracy_after"]), 0.5)
    close(float(inpainting["median_logit_before"]), 0.96075)
    close(float(inpainting["median_logit_after"]), 0.0006)

    with (ROOT / "results/inpainting/exact/audit.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        inpainting_rows = list(csv.DictReader(handle))
    if len(inpainting_rows) != 200:
        raise AssertionError(
            f"inpainting audit: expected 200 rows, observed {len(inpainting_rows)}"
        )
    escaped = [row for row in inpainting_rows if row["baseline_audit"] == "SILENT_ESCAPE"]
    recovered = [
        row for row in escaped if row["region_aware_audit"] == "WATERMARK_SUPPRESSED"
    ]
    if len(escaped) != 199 or len(recovered) != 199:
        raise AssertionError(
            f"inpainting audit: expected 199/199 recovered escapes, observed "
            f"{len(recovered)}/{len(escaped)}"
        )

    benign = load("results/benign_editing/mild/summary.json")
    benign_by_condition = {row["condition"]: row for row in benign["conditions"]}
    expected_benign_flags = {
        "identity_resave": 1,
        "jpeg_q90": 1,
        "resize_90": 1,
        "safe_crop_1pct": 2,
    }
    for condition, expected_flags in expected_benign_flags.items():
        row = benign_by_condition[condition]
        if int(row["n"]) != 200:
            raise AssertionError(f"{condition}: expected 200 benign assets")
        if int(row["manifest_valid"]) != 200:
            raise AssertionError(f"{condition}: all manifests must validate")
        if int(row["region_assertion_present"]) != 200:
            raise AssertionError(f"{condition}: all region assertions must be present")
        if int(row["payload_hash_ok"]) != 200:
            raise AssertionError(f"{condition}: all payload hashes must match")
        observed_flags = int(row["benign_region_false_flag"]["count"])
        if observed_flags != expected_flags:
            raise AssertionError(
                f"{condition}: expected {expected_flags} strict false flags, "
                f"observed {observed_flags}"
            )
    clean = benign_by_condition["clean_negative"]
    if int(clean["n"]) != 200:
        raise AssertionError("clean-negative summary must contain 200 assets")
    if int(clean["clean_detector_false_positive"]["count"]) != 1:
        raise AssertionError("expected one clean detector false positive")
    if clean["verdict_counts"] != {"NO_REGION_CLAIM": 200}:
        raise AssertionError("all clean negatives must end as NO_REGION_CLAIM")

    with (ROOT / "results/benign_editing/mild/audit.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        benign_rows = list(csv.DictReader(handle))
    if len(benign_rows) != 1_000:
        raise AssertionError(
            f"benign audit: expected 1,000 rows, observed {len(benign_rows)}"
        )

    centered = load("results/benign_editing/centered/summary.json")
    centered_by_crop = {
        float(row["crop_frac_per_side"]): row for row in centered["conditions"]
    }
    expected_centered = {
        0.1: (15, 14),
        0.2: (68, 67),
    }
    for crop, (strict_flags, qualified_flags) in expected_centered.items():
        row = centered_by_crop[crop]
        if int(row["n"]) != 200:
            raise AssertionError(f"centered {crop}: expected 200 assets")
        for invariant in ("manifest_valid", "region_assertion_present", "payload_hash_ok"):
            if int(row[invariant]) != 200:
                raise AssertionError(f"centered {crop}: invariant {invariant} failed")
        if int(row["strict_false_flag"]["count"]) != strict_flags:
            raise AssertionError(f"centered {crop}: unexpected strict flag count")
        if int(row["baseline_qualified_false_flag"]["count"]) != qualified_flags:
            raise AssertionError(f"centered {crop}: unexpected qualified flag count")

    with (ROOT / "results/benign_editing/centered/audit_honest.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        centered_rows = list(csv.DictReader(handle))
    if len(centered_rows) != 400:
        raise AssertionError(
            f"centered-crop audit: expected 400 rows, observed {len(centered_rows)}"
        )

    environment = load("results/benign_editing/centered/environment.json")
    if environment["software"]["pytorch"] != "2.6.0+cu124":
        raise AssertionError("unexpected reference PyTorch version")
    if int(environment["host"]["gpu_host_total"]) != 8:
        raise AssertionError("unexpected shared-host GPU count")
    if int(environment["host"]["gpu_allocated"]) != 3:
        raise AssertionError("unexpected instance GPU allocation")
    close(float(environment["execution"]["prepare_and_honest_resign_seconds"]), 452.532)
    close(float(environment["execution"]["region_aware_audit_seconds"]), 108.497)

    lineage = load("results/provenance_lineage/summary.json")["conditions"]
    expected_lineage = {
        "propagated": (200, 200, "CURRENT_ASSERTION"),
        "ancestor-only": (200, 200, "ANCESTOR_ASSERTION"),
        "cut-chain": (200, 0, "PROVENANCE_DISCONTINUITY"),
    }
    for condition, (valid, parent_validated, status) in expected_lineage.items():
        row = lineage[condition]
        if int(row["n"]) != 200 or int(row["manifest_valid"]) != valid:
            raise AssertionError(f"{condition}: expected 200 valid manifests")
        if int(row["pixel_identical"]) != 200:
            raise AssertionError(f"{condition}: decoded pixels must remain identical")
        if int(row["parent_manifest_validated"]) != parent_validated:
            raise AssertionError(f"{condition}: unexpected parent-validation count")
        if row["lineage_status"] != {status: 200}:
            raise AssertionError(f"{condition}: unexpected lineage status")
    if lineage["propagated"]["audit_v3"] != lineage["ancestor-only"]["audit_v3"]:
        raise AssertionError("propagated and ancestor-only verdicts must match")

    lineage_rows_path = ROOT / "results/provenance_lineage/rows.jsonl"
    with lineage_rows_path.open(encoding="utf-8") as handle:
        lineage_rows = [json.loads(line) for line in handle if line.strip()]
    if len(lineage_rows) != 600:
        raise AssertionError(
            f"lineage ablation: expected 600 rows, observed {len(lineage_rows)}"
        )

    protocol_full = load("results/source_claims/manifest_matrix/summary.json")
    if int(protocol_full["case_count"]) != 1_600 or int(protocol_full["row_count"]) != 8_000:
        raise AssertionError("manifest matrix must contain 1,600 cases and 8,000 rows")
    for field in (
        "manifest_valid", "pixel_cache_hits", "expected_state_matches",
        "expected_policy_matches",
    ):
        if int(protocol_full[field]) != 8_000:
            raise AssertionError(f"manifest matrix acceptance failed: {field}")
    if int(protocol_full["gpu_inference_calls"]) != 0:
        raise AssertionError("manifest matrix must not invoke the detector")
    if int(protocol_full["evidence_invariant_cases"]) != 1_600:
        raise AssertionError("manifest matrix evidence must be invariant in all 1,600 cases")
    for condition, counts in protocol_full["evidence_states_by_condition"].items():
        if condition == "cut-chain-fresh-root":
            if counts != {"no-reference": 1_600}:
                raise AssertionError("all cut-chain cases must lose the signed reference")
        elif counts != {
            "message-detected": 1_167,
            "region-removed": 159,
            "signal-suppressed": 230,
            "silent-other": 44,
        }:
            raise AssertionError(f"unexpected evidence split: {condition}")
    if len(protocol_full["datasets"]) != 8:
        raise AssertionError("manifest matrix must contain eight datasets")
    for dataset, counts in protocol_full["datasets"].items():
        if counts != {"cases": 200, "rows": 1_000}:
            raise AssertionError(f"unexpected dataset coverage: {dataset}")
    if not all(protocol_full["acceptance"].values()):
        raise AssertionError("manifest matrix acceptance flags must all pass")

    cache_summary = load("results/source_claims/detector_cache/summary.json")
    if int(cache_summary["expected_records"]) != 1_600:
        raise AssertionError("detector cache must expect 1,600 records")
    if int(cache_summary["verified_records"]) != 1_600:
        raise AssertionError("detector cache must verify 1,600 records")
    if not all(cache_summary["acceptance"].values()):
        raise AssertionError("detector cache acceptance flags must all pass")

    sdxl_v2 = load("results/region_aware_audit/sdxl/summary.json")
    if int(sdxl_v2["case_count"]) != 1_800 or int(sdxl_v2["manifest_valid"]) != 1_800:
        raise AssertionError("SDXL region-aware curve must contain 1,800 valid manifests")
    if int(sdxl_v2["escapes"]) != 752:
        raise AssertionError("SDXL region-aware curve must preserve 752 decoder escapes")
    if int(sdxl_v2["reviewed_escapes_trusted_editor"]) != 684:
        raise AssertionError("SDXL region-aware curve must review 684 escapes")
    close(float(sdxl_v2["escape_review_rate_trusted_editor"]), 684 / 752)
    if int(sdxl_v2["gpu_inference_calls"]) != 0 or not all(
        sdxl_v2["acceptance"].values()
    ):
        raise AssertionError("SDXL region-aware acceptance gates must all pass")

    sdxl_rows = load("results/region_aware_audit/sdxl_analysis/rows.json")
    sdxl_derived = load("results/region_aware_audit/sdxl_analysis/summary.json")
    if len(sdxl_rows) != 1_800:
        raise AssertionError("SDXL analysis release must contain 1,800 rows")
    if sdxl_derived["source_rows_sha256"] != sha256("results/region_aware_audit/sdxl/rows.jsonl"):
        raise AssertionError("SDXL analysis rows are not bound to the released full curve")
    if sdxl_derived["script_sha256"] != FROZEN_HISTORICAL_SCRIPT_SHA256["sdxl_analysis"]:
        raise AssertionError("SDXL analysis frozen provenance script hash mismatch")
    if int(sdxl_derived["default"]["reviewed_escapes"]) != 684:
        raise AssertionError("SDXL analysis reference point must review 684 escapes")

    sdxl_sources = {
        row["case_id"].rsplit("__", 1)[-1]: int(row["match_count"]) >= 24
        for row in sdxl_rows
        if float(row["crop_frac"]) == 0.0
    }
    sdxl_strict = [
        row
        for row in sdxl_rows
        if float(row["crop_frac"]) > 0.0
        and sdxl_sources[row["case_id"].rsplit("__", 1)[-1]]
        and int(row["match_count"]) < 24
    ]
    sdxl_strict_reviews = sum(
        float(row["region_retention"]) < 0.05 or float(row["logit_in_region"]) < 0.5
        for row in sdxl_strict
    )
    if len(sdxl_strict) != 734 or sdxl_strict_reviews != 670:
        raise AssertionError("unexpected SDXL strict paired count")

    pixart_v2 = load("results/region_aware_audit/pixart/audit_summary.json")
    if int(pixart_v2["cases"]) != 1_800 or int(pixart_v2["valid_manifests"]) != 1_800:
        raise AssertionError("PixArt region-aware curve must contain 1,800 valid manifests")
    if int(pixart_v2["escapes"]) != 940 or int(pixart_v2["trusted_editor_reviews"]) != 869:
        raise AssertionError("PixArt region-aware curve must preserve 940 escapes and 869 reviews")
    close(float(pixart_v2["trusted_editor_review_rate"]), 869 / 940)
    if pixart_v2["audit_rows_sha256"] != sha256("results/region_aware_audit/pixart/audit_rows.jsonl"):
        raise AssertionError("PixArt audit summary is not bound to the released rows")
    if pixart_v2["script_sha256"] != FROZEN_HISTORICAL_SCRIPT_SHA256["pixart_audit"]:
        raise AssertionError("PixArt audit frozen provenance script hash mismatch")
    if int(pixart_v2["gpu_inference_calls"]) != 0 or not pixart_v2["acceptance_passed"]:
        raise AssertionError("PixArt region-aware acceptance gates must all pass")

    pixart_rows = load("results/region_aware_audit/pixart_analysis/rows.json")
    pixart_derived = load("results/region_aware_audit/pixart_analysis/summary.json")
    if len(pixart_rows) != 1_800:
        raise AssertionError("PixArt analysis release must contain 1,800 rows")
    if pixart_derived["source_rows_sha256"] != pixart_v2["audit_rows_sha256"]:
        raise AssertionError("PixArt analysis rows are not bound to the released audit")
    if pixart_derived["script_sha256"] != FROZEN_HISTORICAL_SCRIPT_SHA256["pixart_analysis"]:
        raise AssertionError("PixArt analysis frozen provenance script hash mismatch")
    if int(pixart_derived["default"]["reviewed_escapes"]) != 869:
        raise AssertionError("PixArt analysis reference point must review 869 escapes")

    pixart_sources = {
        row["case_id"].rsplit("__", 1)[-1]: int(row["match_count"]) >= 24
        for row in pixart_rows
        if float(row["crop_frac"]) == 0.0
    }
    pixart_strict = [
        row
        for row in pixart_rows
        if float(row["crop_frac"]) > 0.0
        and pixart_sources[row["case_id"].rsplit("__", 1)[-1]]
        and int(row["match_count"]) < 24
    ]
    pixart_strict_reviews = sum(
        float(row["region_retention"]) < 0.05 or float(row["logit_in_region"]) < 0.5
        for row in pixart_strict
    )
    if len(pixart_strict) != 904 or pixart_strict_reviews != 836:
        raise AssertionError("unexpected PixArt strict paired count")

    c1_v2 = load("results/region_aware_audit/placement/audit_summary.json")
    c1_derived = load("results/region_aware_audit/placement/analysis/summary.json")
    if int(c1_v2["records"]) != 10_800 or int(c1_v2["valid_manifests"]) != 10_800:
        raise AssertionError("placement audit must cover 10,800 valid manifests")
    if int(c1_v2["escapes"]) != 2_774 or int(c1_v2["reviews"]) != 2_017:
        raise AssertionError("placement headline counts changed")
    if len(load("results/region_aware_audit/placement/analysis/mask_aware_rows.json")) != 1_800:
        raise AssertionError("placement release must contain 1,800 derived mask-aware rows")
    if not c1_v2["acceptance_passed"] or not c1_derived["acceptance_passed"]:
        raise AssertionError("placement acceptance gates must pass")
    if (
        c1_v2["script_sha256"] != FROZEN_HISTORICAL_SCRIPT_SHA256["placement_audit"]
        or c1_derived["script_sha256"] != FROZEN_HISTORICAL_SCRIPT_SHA256["placement_analysis"]
    ):
        raise AssertionError("placement frozen provenance script hash mismatch")

    geometry = load("results/geometry_declaration/stress_test/summary.json")
    if int(geometry["case_count"]) != 400 or int(geometry["row_count"]) != 2_400:
        raise AssertionError("geometry stress test must contain 400 cases and 2,400 rows")
    if int(geometry["manifest_valid"]) != 2_400 or int(geometry["pixel_cache_hits"]) != 2_400:
        raise AssertionError("geometry stress rows must all validate and hit the exact cache")
    if int(geometry["gpu_inference_calls"]) != 0 or not all(
        geometry["acceptance"].values()
    ):
        raise AssertionError("geometry stress acceptance gates must all pass")

    trust = load("results/geometry_declaration/editor_trust/summary.json")
    if int(trust["input_row_count"]) != 2_400 or int(trust["output_row_count"]) != 4_800:
        raise AssertionError("editor-trust ablation must contain 2,400 inputs and 4,800 outputs")
    if trust["input_rows_sha256"] != sha256("results/geometry_declaration/stress_test/rows.jsonl"):
        raise AssertionError("editor-trust ablation is not bound to the geometry rows")
    if not all(trust["acceptance"].values()):
        raise AssertionError("editor-trust acceptance gates must all pass")
    trusted = trust["trust_conditions"]["trusted-editor"]
    untrusted = trust["trust_conditions"]["untrusted-editor"]
    if int(trusted["raw_review_evasions"]["successes"]) != 4:
        raise AssertionError("trusted-editor boundary must retain four adaptive evasions")
    if int(untrusted["trust_gated_review_evasions"]["successes"]) != 0:
        raise AssertionError("untrusted-editor trust gate must close all measured review evasions")
    if untrusted["geometry_trust_gates"] != {
        "review-untrusted": 1_600,
        "schema-rejected": 800,
    }:
        raise AssertionError("unexpected untrusted-editor geometry gate split")

    benchmark = load("results/runtime_benchmark/summary.json")
    if int(benchmark["measurement_rows"]) != 1_200:
        raise AssertionError("verifier benchmark must contain 1,200 timed rows")
    if int(benchmark["unique_cases"]) != 400 or int(benchmark["steady_state_rows"]) != 800:
        raise AssertionError("verifier benchmark must contain 400 cases and 800 repeat-pass rows")
    if int(benchmark["verdict_matches"]) != 1_200:
        raise AssertionError("all verifier benchmark verdicts must match the frozen evaluation")
    if benchmark["datasets"] != {"pixart": 600, "sdxl": 600}:
        raise AssertionError("verifier benchmark must balance SDXL and PixArt rows")
    close(float(benchmark["first_pass_images_per_second"]), 4.456, 0.001)
    close(float(benchmark["steady_state_images_per_second"]), 7.604, 0.001)
    steady = benchmark["stage_ms"]["end_to_end_ms"]
    close(float(steady["median_p50"]), 132.261, 0.001)
    close(float(steady["p95"]), 153.275, 0.001)

    blocked_suffixes = {".pth", ".pt", ".ckpt", ".safetensors", ".pem", ".key", ".p12"}
    blocked = [
        str(path.relative_to(ROOT))
        for path in files
        if path.is_file() and path.suffix.lower() in blocked_suffixes
    ]
    if blocked:
        raise AssertionError(f"model weights or private keys must not be committed: {blocked}")

    oversized = [
        str(path.relative_to(ROOT))
        for path in files
        if path.is_file() and path.stat().st_size > 50 * 1024 * 1024
    ]
    if oversized:
        raise AssertionError(f"files larger than 50 MiB found: {oversized}")

    verify_experiment_results.main()
    print("Release verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
