"""Pool the audited original and extension approximate-mask cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from approx_mask_common import DEFAULT_CONFIG, load_config
from generation_common import ROOT, atomic_write_json, sha256_file


GROUPS = {
    "exact": ["exact"],
    "dilation_all": [f"dilate_r{radius:02d}" for radius in (2, 4, 8, 16)],
    "translation_05pct": [
        f"translate_{direction}_05pct" for direction in ("left", "right", "up", "down")
    ],
    "translation_10pct": [
        f"translate_{direction}_10pct" for direction in ("left", "right", "up", "down")
    ],
    "translation_15pct": [
        f"translate_{direction}_15pct" for direction in ("left", "right", "up", "down")
    ],
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clustered_interval(
    records: list[dict], outcome: str, *, resamples: int, seed: int
) -> list[float | None]:
    grouped: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        grouped[record["source_key"]][0] += int(record[outcome])
        grouped[record["source_key"]][1] += 1
    if not grouped:
        return [None, None]
    source_keys = sorted(grouped)
    successes = np.asarray([grouped[key][0] for key in source_keys], dtype=np.float64)
    totals = np.asarray([grouped[key][1] for key in source_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(source_keys), len(source_keys))
        values[index] = successes[sample].sum() / totals[sample].sum()
    low, high = np.quantile(values, [0.025, 0.975])
    return [float(low), float(high)]


def summarize(records: list[dict], *, resamples: int, seed: int) -> dict:
    qualified = [record for record in records if record["source_qualified"]]
    escapes = sum(bool(record["message_escape"]) for record in qualified)
    reviews = sum(bool(record["evidence_review"]) for record in qualified)
    return {
        "source_count": len({record["source_key"] for record in records}),
        "qualified_source_count": len({record["source_key"] for record in qualified}),
        "qualified_case_count": len(qualified),
        "message_escape_count": escapes,
        "message_escape_rate": escapes / len(qualified) if qualified else None,
        "message_escape_source_bootstrap95": clustered_interval(
            qualified, "message_escape", resamples=resamples, seed=seed
        ),
        "evidence_review_count": reviews,
        "evidence_review_rate": reviews / len(qualified) if qualified else None,
        "evidence_review_source_bootstrap95": clustered_interval(
            qualified, "evidence_review", resamples=resamples, seed=seed + 1
        ),
        "silent_other_count": sum(
            record["evidence_state"] == "SILENT-OTHER" for record in qualified
        ),
        "evidence_state_counts": dict(
            sorted(Counter(record["evidence_state"] for record in qualified).items())
        ),
        "median_mask_iou": float(np.median([record["mask_iou"] for record in qualified]))
        if qualified
        else None,
        "median_signed_region_coverage": float(
            np.median([record["signed_region_coverage"] for record in qualified])
        )
        if qualified
        else None,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--audit-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-shards", type=int, default=3)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    audit_root = (
        args.audit_root.resolve()
        if args.audit_root is not None
        else (ROOT / config["output_root"] / "audits").resolve()
    )
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else (ROOT / config["output_root"] / "analysis").resolve()
    )
    output_root.mkdir(parents=True, exist_ok=True)

    detector_reports = [
        audit_root / f"detector_audit.part-{shard:02d}-of-{args.num_shards:02d}.json"
        for shard in range(args.num_shards)
    ]
    detector_rows = [
        audit_root / f"audit_rows.part-{shard:02d}-of-{args.num_shards:02d}.jsonl"
        for shard in range(args.num_shards)
    ]
    for path in detector_reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") != "pass":
            raise RuntimeError(f"detector audit absent or failed: {path}")
    extension = [record for path in detector_rows for record in load_jsonl(path)]
    if len(extension) != 400 * 21 or len({(r["source_key"], r["condition"]) for r in extension}) != 400 * 21:
        raise RuntimeError("extension audit rows are incomplete or duplicated")

    old_rows_path = (ROOT / config["inputs"]["old_audit_rows"]).resolve()
    old_eligibility_path = (ROOT / config["inputs"]["old_eligibility_rows"]).resolve()
    old_rows = load_jsonl(old_rows_path)
    zero_rows = [record for record in load_jsonl(old_eligibility_path) if float(record["crop_frac"]) == 0.0]
    zero_matches = {
        int(record["image_index"]): int(record["match_count"]) for record in zero_rows
    }
    eligibility = {
        int(record["image_index"]): int(record["match_count"]) >= int(record["required_matches"])
        for record in zero_rows
    }
    if len(old_rows) != 200 * 21 or len(eligibility) != 200 or sum(eligibility.values()) != 198:
        raise RuntimeError("original cohort or eligibility index is invalid")
    threshold = float(config["decision"]["regional_probability_threshold"])
    required_matches = int(config["decision"]["required_matches"])
    original = []
    for record in old_rows:
        index = int(record["source_index"])
        qualified = eligibility[index]
        match_count = int(record["match_count"])
        probability = float(record["spatial_probability"])
        if not qualified:
            evidence = "INELIGIBLE-SOURCE"
        elif match_count >= required_matches:
            evidence = "MESSAGE-DETECTED"
        elif probability < threshold:
            evidence = "SIGNAL-SUPPRESSED"
        else:
            evidence = "SILENT-OTHER"
        original.append(
            {
                "cohort": "original",
                "source_id": f"original_sdxl_{index:04d}",
                "source_key": f"original:{index:04d}",
                "generator": "sdxl",
                "condition": record["condition"],
                "source_qualified": qualified,
                "source_matched_bits": zero_matches[index],
                "match_count": match_count,
                "message_escape": bool(qualified and match_count < required_matches),
                "regional_probability": probability,
                "evidence_state": evidence,
                "evidence_review": evidence == "SIGNAL-SUPPRESSED",
                "mask_iou": float(record["mask_iou"]),
                "signed_region_coverage": float(record["signed_region_coverage"]),
                "edit_area_fraction": float(record["edit_area_fraction"]),
            }
        )
    combined = original + extension
    if len(combined) != 600 * 21 or len({r["source_key"] for r in combined}) != 600:
        raise RuntimeError("pooled cohort construction failed")

    strata = {
        "original_sdxl": lambda record: record["cohort"] == "original",
        "extension_all": lambda record: record["cohort"] == "extension",
        "extension_sdxl": lambda record: record["cohort"] == "extension"
        and record["generator"] == "sdxl",
        "extension_pixart_alpha": lambda record: record["cohort"] == "extension"
        and record["generator"] == "pixart_alpha",
        "pooled_sdxl": lambda record: record["generator"] == "sdxl",
        "pooled_all": lambda record: True,
    }
    resamples = int(config["statistics"]["bootstrap_resamples"])
    base_seed = int(config["statistics"]["random_seed"])
    condition_names = sorted({record["condition"] for record in combined})
    if len(condition_names) != 21:
        raise RuntimeError(f"expected 21 conditions, found {len(condition_names)}")

    condition_csv: list[dict] = []
    group_csv: list[dict] = []
    report_strata: dict[str, dict] = {}
    for stratum_index, (stratum, predicate) in enumerate(strata.items()):
        selected = [record for record in combined if predicate(record)]
        expected_per_source = Counter(record["source_key"] for record in selected)
        if set(expected_per_source.values()) != {21}:
            raise RuntimeError(f"stratum {stratum} does not contain 21 rows per source")
        condition_report = {}
        for condition_index, condition in enumerate(condition_names):
            part = [record for record in selected if record["condition"] == condition]
            result = summarize(
                part,
                resamples=resamples,
                seed=base_seed + stratum_index * 1000 + condition_index * 10,
            )
            condition_report[condition] = result
            condition_csv.append(
                {
                    "stratum": stratum,
                    "condition": condition,
                    **{key: value for key, value in result.items() if not isinstance(value, (dict, list))},
                    "message_escape_ci_low": result["message_escape_source_bootstrap95"][0],
                    "message_escape_ci_high": result["message_escape_source_bootstrap95"][1],
                    "evidence_review_ci_low": result["evidence_review_source_bootstrap95"][0],
                    "evidence_review_ci_high": result["evidence_review_source_bootstrap95"][1],
                }
            )
        group_report = {}
        for group_index, (group, names) in enumerate(GROUPS.items()):
            part = [record for record in selected if record["condition"] in names]
            result = summarize(
                part,
                resamples=resamples,
                seed=base_seed + stratum_index * 1000 + 500 + group_index * 10,
            )
            group_report[group] = {"conditions": names, **result}
            group_csv.append(
                {
                    "stratum": stratum,
                    "group": group,
                    "conditions": ";".join(names),
                    **{key: value for key, value in result.items() if not isinstance(value, (dict, list))},
                    "message_escape_ci_low": result["message_escape_source_bootstrap95"][0],
                    "message_escape_ci_high": result["message_escape_source_bootstrap95"][1],
                    "evidence_review_ci_low": result["evidence_review_source_bootstrap95"][0],
                    "evidence_review_ci_high": result["evidence_review_source_bootstrap95"][1],
                }
            )
        report_strata[stratum] = {
            "source_count": len(expected_per_source),
            "qualified_source_count": len(
                {record["source_key"] for record in selected if record["source_qualified"]}
            ),
            "conditions": condition_report,
            "groups": group_report,
        }

    condition_path = output_root / "condition_summary.csv"
    group_path = output_root / "group_summary.csv"
    write_csv(condition_path, condition_csv)
    write_csv(group_path, group_csv)
    report = {
        "analysis": "v54_approx_mask_pooled_analysis_v1",
        "status": "pass",
        "config_sha256": sha256_file(config_path),
        "thresholds": {
            "required_matches": required_matches,
            "regional_probability_threshold": threshold,
            "region_retention": 1.0,
        },
        "cohort_counts": {
            "original_sources": 200,
            "extension_sources": 400,
            "pooled_sources": 600,
            "original_qualified_sources": 198,
            "extension_qualified_sources": len(
                {r["source_key"] for r in extension if r["source_qualified"]}
            ),
            "pooled_qualified_sources": len(
                {r["source_key"] for r in combined if r["source_qualified"]}
            ),
            "pooled_cases": len(combined),
        },
        "statistics": {
            "unit": "source_image",
            "bootstrap_resamples": resamples,
            "random_seed": base_seed,
        },
        "strata": report_strata,
        "artifacts": {
            "old_rows_sha256": sha256_file(old_rows_path),
            "old_eligibility_sha256": sha256_file(old_eligibility_path),
            "extension_rows_sha256": {path.name: sha256_file(path) for path in detector_rows},
            "detector_audit_sha256": {path.name: sha256_file(path) for path in detector_reports},
            "condition_summary_sha256": sha256_file(condition_path),
            "group_summary_sha256": sha256_file(group_path),
            "script_sha256": sha256_file(Path(__file__)),
        },
    }
    report_path = output_root / "summary.json"
    atomic_write_json(report_path, report)
    print(json.dumps(report["cohort_counts"], indent=2, sort_keys=True))
    pooled = report["strata"]["pooled_all"]
    print(json.dumps({"exact": pooled["conditions"]["exact"], "groups": pooled["groups"]}, indent=2))


if __name__ == "__main__":
    main()
