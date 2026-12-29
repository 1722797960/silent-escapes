"""Analyze the frozen v54 locked test without tuning any parameter."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from select_thresholds import (
    ATTACKS,
    HEAVY,
    MILD,
    mapped_mask,
    regional_probability,
    unpack_bitmap,
)


DEFAULT_CONFIG = ROOT / "configs/verification.json"
DEFAULT_CACHE = ROOT / "artifacts/detector_outputs/holdout/locked_test"
DEFAULT_OUTPUT = ROOT / "results/generalization/reproduced"
ANALYSIS_CONDITIONS = (*MILD, *HEAVY, *ATTACKS)


def write_hash_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=sidecar.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(f"{digest}  {path.name}\n")
    os.replace(temporary, sidecar)
    return digest


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float | None]:
    if total <= 0:
        return [None, None]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def clustered_interval(
    records: list[dict],
    outcome_key: str,
    denominator_key: str,
    resamples: int,
    seed: int,
) -> list[float | None]:
    by_source: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        by_source[record["source_id"]][0] += int(record[outcome_key])
        by_source[record["source_id"]][1] += int(record[denominator_key])
    source_ids = sorted(by_source)
    if not source_ids or sum(by_source[source_id][1] for source_id in source_ids) == 0:
        return [None, None]
    numerators = np.asarray([by_source[source_id][0] for source_id in source_ids], dtype=np.float64)
    denominators = np.asarray([by_source[source_id][1] for source_id in source_ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(source_ids), size=len(source_ids))
        denominator = denominators[sample].sum()
        estimates[index] = numerators[sample].sum() / denominator if denominator else np.nan
    estimates = estimates[np.isfinite(estimates)]
    if estimates.size == 0:
        return [None, None]
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [float(low), float(high)]


def summarize_condition(records: list[dict]) -> dict:
    eligible = [record for record in records if record["source_qualified"]]
    baseline_detected = sum(record["baseline_detected"] for record in eligible)
    reviewed = sum(record["reviewed"] for record in eligible)
    return {
        "eligible_cases": len(eligible),
        "baseline_detected_count": baseline_detected,
        "baseline_detected_rate": baseline_detected / len(eligible) if eligible else None,
        "baseline_detected_wilson95": wilson_interval(baseline_detected, len(eligible)),
        "reviewed_count": reviewed,
        "reviewed_rate": reviewed / len(eligible) if eligible else None,
        "reviewed_wilson95": wilson_interval(reviewed, len(eligible)),
        "evidence_state_counts": dict(sorted(Counter(record["evidence_state"] for record in eligible).items())),
    }


def summarize_pool(records: list[dict], resamples: int, seed: int) -> dict:
    numerator = sum(record["pool_numerator"] for record in records)
    denominator = sum(record["pool_denominator"] for record in records)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
        "source_cluster_bootstrap95": clustered_interval(
            records, "pool_numerator", "pool_denominator", resamples, seed
        ),
        "source_cluster_count": len({record["source_id"] for record in records if record["pool_denominator"]}),
    }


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
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "locked_test_report.json"
    cases_path = output_dir / "locked_test_cases.jsonl"
    if report_path.exists() or report_path.with_suffix(".json.sha256").exists() or cases_path.exists():
        raise RuntimeError("locked-test report already exists; the frozen analysis is immutable")

    threshold_path = (ROOT / config["calibration"]["threshold_artifact"]).resolve()
    threshold_sidecar = threshold_path.with_suffix(threshold_path.suffix + ".sha256")
    recorded_threshold_hash = threshold_sidecar.read_text(encoding="ascii").strip().split()[0]
    if sha256_file(threshold_path) != recorded_threshold_hash:
        raise RuntimeError("selected-threshold artifact hash mismatch")
    threshold_artifact = read_json(threshold_path)
    retention_floor = float(threshold_artifact["selected"]["retention_floor"])
    probability_threshold = float(threshold_artifact["selected"]["regional_probability_threshold"])

    required_audits = {
        "regional_wam": ROOT / "audit/integrity_checks/holdout/regional_wam_audit.json",
        "pixel_conditions_locked_test": ROOT / "audit/integrity_checks/holdout/pixel_conditions_locked_test.json",
        "lama_locked_test": ROOT / "audit/integrity_checks/holdout/lama_locked_test.json",
        "detector_cache_locked_test": ROOT / "audit/integrity_checks/holdout/detector_cache_locked_test.json",
    }
    for name, path in required_audits.items():
        if not path.exists() or read_json(path).get("status") != "pass":
            raise RuntimeError(f"required audit is absent or failed: {name}")

    manifest_path = (ROOT / config["inputs"]["source_manifest"]).resolve()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "locked_test"]
    rows.sort(key=lambda row: int(row["global_index"]))
    if len(rows) != 400 or len({row["source_id"] for row in rows}) != 400:
        raise RuntimeError("invalid locked-test cohort")

    match_threshold = int(config["detector"]["fixed_payload_match_bits"])
    bootstrap_resamples = int(config["statistics"]["bootstrap_resamples"])
    bootstrap_seed = int(config["statistics"]["random_seed"])

    coverages = []
    source_data: dict[str, dict] = {}
    clean_positive = Counter()
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_meta = read_json(ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json")
        source_meta = read_json(cache_dir / "source_regional_wam" / generator / f"{source_id}.json")
        clean_meta = read_json(cache_dir / "clean_negative" / generator / f"{source_id}.json")
        coverage = float(wam_meta["mask_coverage"])
        coverages.append((coverage, source_id))
        source_data[source_id] = {
            "generator": generator,
            "bitmap": unpack_bitmap(wam_meta["bitmap64"]),
            "coverage": coverage,
            "qualified": int(source_meta["matched_bits"]) >= match_threshold,
            "source_matched_bits": int(source_meta["matched_bits"]),
        }
        clean_positive[generator] += int(int(clean_meta["matched_bits"]) >= match_threshold)

    # Rank-based quartiles keep the predeclared 400-source test balanced at 100 sources per bin.
    for rank, (_, source_id) in enumerate(sorted(coverages)):
        source_data[source_id]["mask_area_quartile"] = f"Q{rank // 100 + 1}"

    records: list[dict] = []
    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        source = source_data[source_id]
        for condition in ANALYSIS_CONDITIONS:
            detector_meta = read_json(cache_dir / condition / generator / f"{source_id}.json")
            with np.load(cache_dir / condition / generator / f"{source_id}.npz") as cached:
                spatial = cached["spatial_probability"]
            if condition in MILD or condition in HEAVY or condition == "mask_aware_crop_rho_0.40":
                edit_meta = read_json(
                    ROOT
                    / "artifacts/edited_images/standard/locked_test"
                    / condition
                    / generator
                    / f"{source_id}.json"
                )
                crop = (
                    edit_meta["crop_box_xyxy"]
                    if condition
                    in {"safe_crop_1pct", "honest_centered_crop_20pct_per_side", "mask_aware_crop_rho_0.40"}
                    else None
                )
            else:
                crop = None
            mapped, retention = mapped_mask(source["bitmap"], crop)
            probability = regional_probability(spatial, mapped)
            baseline_detected = int(detector_meta["matched_bits"]) >= match_threshold
            if not source["qualified"]:
                evidence_state = "INELIGIBLE-SOURCE"
            elif baseline_detected:
                evidence_state = "MESSAGE-DETECTED"
            elif retention < retention_floor:
                evidence_state = "REGION-REMOVED"
            elif probability < probability_threshold:
                evidence_state = "SIGNAL-SUPPRESSED"
            else:
                evidence_state = "SILENT-OTHER"
            records.append(
                {
                    "source_id": source_id,
                    "generator": generator,
                    "mask_area_quartile": source["mask_area_quartile"],
                    "condition": condition,
                    "source_qualified": source["qualified"],
                    "source_matched_bits": source["source_matched_bits"],
                    "matched_bits": int(detector_meta["matched_bits"]),
                    "baseline_detected": baseline_detected,
                    "retention_bitmap64": retention,
                    "regional_probability": probability,
                    "evidence_state": evidence_state,
                    "reviewed": evidence_state in {"REGION-REMOVED", "SIGNAL-SUPPRESSED"},
                }
            )

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as handle:
        temporary = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temporary, cases_path)

    def pool_rows(selected: list[dict], group: str) -> list[dict]:
        pooled = []
        for record in selected:
            eligible = bool(record["source_qualified"])
            if group == "attacks":
                denominator = eligible and not record["baseline_detected"]
            else:
                denominator = eligible
            pooled.append(
                {
                    **record,
                    "pool_denominator": int(denominator),
                    "pool_numerator": int(denominator and record["reviewed"]),
                }
            )
        return pooled

    condition_summaries = {
        condition: summarize_condition([record for record in records if record["condition"] == condition])
        for condition in ANALYSIS_CONDITIONS
    }
    pool_conditions = {"mild": set(MILD), "heavy": set(HEAVY), "attacks": set(ATTACKS)}
    pooled = {}
    by_generator = {}
    for group, conditions in pool_conditions.items():
        selected = [record for record in records if record["condition"] in conditions]
        pooled[group] = summarize_pool(pool_rows(selected, group), bootstrap_resamples, bootstrap_seed)
        by_generator[group] = {
            generator: summarize_pool(
                pool_rows([record for record in selected if record["generator"] == generator], group),
                bootstrap_resamples,
                bootstrap_seed + generator_index + 1,
            )
            for generator_index, generator in enumerate(("sdxl", "pixart_alpha"))
        }

    attack_records = [record for record in records if record["condition"] in ATTACKS]
    by_quartile = {}
    for quartile_index, quartile in enumerate(("Q1", "Q2", "Q3", "Q4")):
        selected = [record for record in attack_records if record["mask_area_quartile"] == quartile]
        by_quartile[quartile] = summarize_pool(
            pool_rows(selected, "attacks"),
            bootstrap_resamples,
            bootstrap_seed + 100 + quartile_index,
        )

    source_qualified_by_generator = {
        generator: sum(
            source_data[row["source_id"]]["qualified"] for row in rows if row["generator"] == generator
        )
        for generator in ("sdxl", "pixart_alpha")
    }
    report = {
        "artifact": "v54_locked_test_report_v1",
        "analysis_split": "locked_test",
        "status": "pass",
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "selected_threshold_sha256": recorded_threshold_hash,
        "input_audit_sha256": {name: sha256_file(path) for name, path in required_audits.items()},
        "cases_sha256": sha256_file(cases_path),
        "source_count": len(rows),
        "source_qualified_count": sum(source["qualified"] for source in source_data.values()),
        "source_qualified_by_generator": source_qualified_by_generator,
        "clean_negative_payload_match_count": sum(clean_positive.values()),
        "clean_negative_payload_match_by_generator": dict(clean_positive),
        "fixed_payload_match_bits": match_threshold,
        "retention_floor": retention_floor,
        "regional_probability_threshold": probability_threshold,
        "condition_summaries": condition_summaries,
        "pooled": pooled,
        "pooled_by_generator": by_generator,
        "attack_diagnosis_by_mask_area_quartile": by_quartile,
        "statistics": {
            "independent_unit": "source_image",
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "single_condition_intervals": "Wilson 95%",
            "pooled_intervals": "source-cluster bootstrap percentile 95%",
            "quartile_assignment": "rank-based, 100 locked-test sources per quartile",
        },
    }
    atomic_write_json(report_path, report)
    digest = write_hash_sidecar(report_path)
    print(json.dumps({"report": str(report_path), "sha256": digest, **report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
