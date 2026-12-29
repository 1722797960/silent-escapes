"""Independently audit v54 approximate-mask pooled counts and point estimates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from approx_mask_common import DEFAULT_CONFIG, load_config
from generation_common import ROOT, atomic_write_json, sha256_file


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--audit-root", type=Path)
    parser.add_argument("--analysis-root", type=Path)
    parser.add_argument("--num-shards", type=int, default=3)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    audit_root = (
        args.audit_root.resolve()
        if args.audit_root is not None
        else (ROOT / config["output_root"] / "audits").resolve()
    )
    analysis_root = (
        args.analysis_root.resolve()
        if args.analysis_root is not None
        else (ROOT / config["output_root"] / "analysis").resolve()
    )
    summary_path = analysis_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    extension = [
        record
        for shard in range(args.num_shards)
        for record in load_jsonl(
            audit_root / f"audit_rows.part-{shard:02d}-of-{args.num_shards:02d}.jsonl"
        )
    ]
    old_rows = load_jsonl((ROOT / config["inputs"]["old_audit_rows"]).resolve())
    eligibility_rows = [
        record
        for record in load_jsonl((ROOT / config["inputs"]["old_eligibility_rows"]).resolve())
        if float(record["crop_frac"]) == 0.0
    ]
    eligible_old = {
        int(record["image_index"])
        for record in eligibility_rows
        if int(record["match_count"]) >= int(record["required_matches"])
    }
    required = int(config["decision"]["required_matches"])
    threshold = float(config["decision"]["regional_probability_threshold"])
    original = []
    for row in old_rows:
        index = int(row["source_index"])
        qualified = index in eligible_old
        match = int(row["match_count"])
        probability = float(row["spatial_probability"])
        state = (
            "INELIGIBLE-SOURCE"
            if not qualified
            else "MESSAGE-DETECTED"
            if match >= required
            else "SIGNAL-SUPPRESSED"
            if probability < threshold
            else "SILENT-OTHER"
        )
        original.append(
            {
                "cohort": "original",
                "source_key": f"original:{index:04d}",
                "generator": "sdxl",
                "condition": row["condition"],
                "source_qualified": qualified,
                "message_escape": qualified and match < required,
                "evidence_review": state == "SIGNAL-SUPPRESSED",
                "evidence_state": state,
            }
        )
    combined = original + extension
    predicates = {
        "original_sdxl": lambda r: r["cohort"] == "original",
        "extension_all": lambda r: r["cohort"] == "extension",
        "extension_sdxl": lambda r: r["cohort"] == "extension" and r["generator"] == "sdxl",
        "extension_pixart_alpha": lambda r: r["cohort"] == "extension"
        and r["generator"] == "pixart_alpha",
        "pooled_sdxl": lambda r: r["generator"] == "sdxl",
        "pooled_all": lambda r: True,
    }
    checks = 0
    for stratum, predicate in predicates.items():
        selected = [record for record in combined if predicate(record)]
        reported = summary["strata"][stratum]
        source_count = len({record["source_key"] for record in selected})
        qualified_sources = len(
            {record["source_key"] for record in selected if record["source_qualified"]}
        )
        if source_count != int(reported["source_count"]):
            raise RuntimeError(f"{stratum}: source-count mismatch")
        if qualified_sources != int(reported["qualified_source_count"]):
            raise RuntimeError(f"{stratum}: qualified-source mismatch")
        checks += 2
        for condition, result in reported["conditions"].items():
            part = [
                record
                for record in selected
                if record["condition"] == condition and record["source_qualified"]
            ]
            escapes = sum(record["message_escape"] for record in part)
            reviews = sum(record["evidence_review"] for record in part)
            states = dict(sorted(Counter(record["evidence_state"] for record in part).items()))
            expected = (
                len(part),
                escapes,
                escapes / len(part),
                reviews,
                reviews / len(part),
                states,
            )
            observed = (
                int(result["qualified_case_count"]),
                int(result["message_escape_count"]),
                float(result["message_escape_rate"]),
                int(result["evidence_review_count"]),
                float(result["evidence_review_rate"]),
                result["evidence_state_counts"],
            )
            if expected != observed:
                raise RuntimeError(f"{stratum}/{condition}: point-estimate mismatch")
            checks += 6
        for group, result in reported["groups"].items():
            names = set(result["conditions"])
            part = [
                record
                for record in selected
                if record["condition"] in names and record["source_qualified"]
            ]
            escapes = sum(record["message_escape"] for record in part)
            reviews = sum(record["evidence_review"] for record in part)
            if (
                len(part) != int(result["qualified_case_count"])
                or escapes != int(result["message_escape_count"])
                or escapes / len(part) != float(result["message_escape_rate"])
                or reviews != int(result["evidence_review_count"])
                or reviews / len(part) != float(result["evidence_review_rate"])
            ):
                raise RuntimeError(f"{stratum}/{group}: grouped point-estimate mismatch")
            checks += 5

    payload = {
        "audit": "v54_approx_mask_summary_audit_v1",
        "status": "pass",
        "check_count": checks,
        "source_count": len({record["source_key"] for record in combined}),
        "case_count": len(combined),
        "qualified_source_count": len(
            {record["source_key"] for record in combined if record["source_qualified"]}
        ),
        "summary_sha256": sha256_file(summary_path),
        "script_sha256": sha256_file(Path(__file__)),
    }
    output = analysis_root / "summary_audit.json"
    atomic_write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
