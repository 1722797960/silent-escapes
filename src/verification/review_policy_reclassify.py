"""CPU-only replay of immutable, previously validated audit records.

This command loads JSON/JSONL only. It neither revalidates signed images nor
constructs a detector or signer. Saved chain-wide semantics are not recomputed
from current-manifest wording or inferred from filenames.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from review_policy import LOSS_STATES, decide_review_policy

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "matrix": ("results/source_claims/manifest_matrix/rows.jsonl", 8000, "d09f6da97c0152e1e0bfd764c9c16b8777e34eeceb8dd9846a67549fdac812b6"),
    "sdxl": ("results/centered_cropping/verified_sdxl/rows.jsonl", 1800, "2766f727d6e3822589de7f22aed8f66b9c40a66e70f8f3a6d1d457d2548c48e0"),
    "pixart": ("results/centered_cropping/verified_pixart/audit_rows.jsonl", 1800, "c492aa4a657189e34a48572abf31834198fc342ce12b60c0603a497709dfa5a0"),
    "position": ("results/position_aware_cropping/verified/audit_rows.jsonl", 10800, "224d8ea3ff070c32f413f72cdef126b5dac8f7ca0e0a454570459955537939e3"),
    "mask-aware": ("results/position_aware_cropping/verified/derived/mask_aware_rows.json", 1800, "c4410598e2d2600924769dfcbfc62983c6c50a158d4a10a228add4d35811452e"),
    "geometry": ("results/geometry_declaration/reported_geometry/rows.jsonl", 2400, "375f502a336ea3f0378126515d935e44e74775112b7e079e83cbae9d8713fa08"),
    "trust": ("results/geometry_declaration/editor_trust/rows.jsonl", 4800, "5fa91629e3b0307453e22ab6b4198a5b7df4154b74fe9241f8fbecaf064f8911"),
}


def sha256(path):
    with path.open("rb") as stream:
        result = hashlib.file_digest(stream, "sha256") if hasattr(hashlib, "file_digest") else None
        if result is None:
            result = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(block)
    return result.hexdigest()


def record_hash(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def reserve_output(root, relative):
    allowed = (root / "results/source_claims/policy").resolve()
    if not allowed.is_relative_to(root.resolve()):
        raise ValueError("review_policy root must not resolve outside the repository")
    output = (root / relative).resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("output must be a new directory strictly below results/source_claims/policy")
    output.mkdir(parents=True, exist_ok=False)
    return output


def read_sources(root):
    rows, bindings = {}, {}
    for source, (relative, expected_count, expected_hash) in SOURCES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"input outside repository: {relative}")
        actual = sha256(path)
        if actual != expected_hash:
            raise RuntimeError(f"frozen input mismatch: {source}")
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                items = [json.loads(line) for line in stream if line.strip()]
        else:
            items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or len(items) != expected_count:
            raise RuntimeError(f"cohort size mismatch: {source}")
        rows[source] = items
        bindings[source] = dict(path=relative, sha256=actual, rows=len(items))
    return rows, bindings


def contexts(source, row, geometry_lookup):
    """Normalize distinct recorded trust views without mutating a source row."""
    if source == "trust":
        parent = geometry_lookup[(row["base_case_id"], row["geometry_condition"])]
        if (row["manifest_sha256"] != parent["manifest_sha256"]
                or row["dataset"] != parent["dataset"]
                or row["raw_evidence"] != parent["evidence"]
                or row["raw_policy_verdict"] != parent["policy_verdict"]):
            raise RuntimeError("trust-to-geometry signed-record join mismatch")
        enriched = dict(parent)
        enriched.update(row)
        yield row["editor_trust"], enriched
    elif "conditions" in row:
        for view, values in row["conditions"].items():
            enriched = dict(row)
            enriched.update(values)
            yield view, enriched
    elif source == "sdxl":
        for view, prefix in (("trusted-editor", "trusted"), ("untrusted-editor", "untrusted")):
            enriched = dict(row)
            enriched.update(evidence=row[f"{prefix}_evidence"],
                            policy_verdict=row[f"{prefix}_policy_verdict"],
                            geometry_trust_gate=row[f"{prefix}_geometry_gate"])
            yield view, enriched
    else:
        yield "validated", dict(row)


def policy_inputs(row):
    return dict(lineage=row["lineage"], reference=row["reference"],
                evidence=row["evidence"], semantics=row["semantics"],
                manifest_valid=row["manifest_valid"],
                geometry_gate=row.get("geometry_gate", "not-applicable"),
                geometry_trust_gate=row.get("geometry_trust_gate", "not-applicable"))


def evaluate_context(source, original, view, row):
    if row.get("gpu_inference_calls", 0) != 0 or row.get("manifest_signing_calls", 0) != 0:
        raise RuntimeError("input record is not a detector-free audit row")
    if row["manifest_valid"] is not True:
        raise RuntimeError("empirical source must contain validated records")
    checks = row.get("state_checks", {})
    if any(value is not True for value in checks.values()):
        raise RuntimeError("saved validation checks did not all pass")
    inputs = policy_inputs(row)
    strict = decide_review_policy(mode="strict", **inputs)
    default = decide_review_policy(**inputs)
    if strict["policy_verdict"] != row["policy_verdict"]:
        raise RuntimeError(f"strict replay mismatch in {source}: {row.get('case_id', row.get('run_id'))}")
    if (row["semantics"] == "no-ai-disclosure-in-chain"
            and default["policy_verdict"] != strict["policy_verdict"]):
        raise RuntimeError("no-AI-disclosure verdict unexpectedly changed")
    if strict["evidence"] != row["evidence"] or default["evidence"] != row["evidence"]:
        raise RuntimeError("pixel-evidence state changed")
    required = row.get("required_matches", 24)
    if required != 24:
        raise RuntimeError("integer detector threshold changed")
    count = row.get("match_count")
    if count is not None and (type(count) is not int or not 0 <= count <= 32):
        raise RuntimeError("invalid cached integer match count")
    severity = (f"c={row['crop_frac']:g}" if "crop_frac" in row else
                f"rho={row['rho_requested']:g}" if "rho_requested" in row else "all")
    return dict(
        source=source, case_id=row.get("run_id", row.get("case_id")), view=view,
        condition=row.get("condition", row.get("geometry_condition", "all")),
        dataset=row.get("dataset", row.get("derived_method", row.get("method", source))),
        severity=severity, source_record_sha256=record_hash(original),
        manifest_sha256=row["manifest_sha256"],
        pixel_cache_key=row.get("pixel_cache_key", row.get("pixel_key")),
        **inputs, match_count=count, required_matches=required,
        region_retention=row.get("region_retention"), logit_in_region=row.get("logit_in_region"),
        pixel_evidence_consumed=row.get("pixel_evidence_consumed", row["evidence"] not in {
            "no-reference", "not-evaluated-untrusted-geometry", "not-evaluated-invalid-geometry"}),
        evidence_anomaly=strict["evidence_anomaly"],
        baseline_escape=count is not None and count < required,
        strict_policy_verdict=strict["policy_verdict"],
        default_policy_verdict=default["policy_verdict"],
        strict_requires_review=strict["requires_review"],
        default_requires_review=default["requires_review"],
        strict_source_conflict=strict["source_conflict"],
        default_source_conflict=default["source_conflict"],
        gpu_inference_calls=0, manifest_signing_calls=0,
    )


def wilson(count, total):
    if not total:
        return None
    z = 1.959963984540054
    rate = count / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return dict(count=count, total=total, rate=rate,
                wilson95=[max(0, center - radius), min(1, center + radius)])


def metrics(rows):
    result = dict(rows=len(rows), evidence_states=dict(sorted(Counter(r["evidence"] for r in rows).items())),
                  evidence_anomalies=sum(r["evidence_anomaly"] for r in rows),
                  escapes=sum(r["baseline_escape"] for r in rows))
    for mode in ("strict", "default"):
        reviews = sum(r[f"{mode}_requires_review"] for r in rows)
        reviewed_escapes = sum(r[f"{mode}_requires_review"] and r["baseline_escape"] for r in rows)
        result[mode] = dict(
            reviews=reviews, review_rate=reviews / len(rows),
            reviewed_escapes=reviewed_escapes,
            escape_review_rate=reviewed_escapes / result["escapes"] if result["escapes"] else None,
            source_conflicts=sum(r[f"{mode}_source_conflict"] for r in rows),
            policy_verdicts=dict(sorted(Counter(r[f"{mode}_policy_verdict"] for r in rows).items())),
        )
    result["policy_changes"] = sum(r["strict_policy_verdict"] != r["default_policy_verdict"] for r in rows)
    return result


def build_summary(records, bindings):
    by_source_view, groups = defaultdict(list), defaultdict(list)
    for row in records:
        by_source_view[(row["source"], row["view"])].append(row)
        key = tuple(row[field] for field in ("source", "view", "condition", "dataset", "severity"))
        groups[key].append(row)
    summary = dict(
        schema="review-policy-replay-1", policy_default="disclosure-conditioned",
        execution="server CPU only; immutable saved audit replay, not fresh C2PA validation",
        gpu_inference_calls=0, manifest_signing_calls=0,
        source_record_count=sum(item["rows"] for item in bindings.values()),
        policy_view_count=len(records), inputs=bindings,
        source_views={f"{key[0]}::{key[1]}": metrics(rows) for key, rows in sorted(by_source_view.items())},
        groups=[],
        notes=["Views and experiments reuse pixels/sources; totals are not independent assets.",
               "Mask-aware is derived from existing edge crops, not an extra cohort.",
               "Zero default review under verified AI disclosure follows from policy, not measured specificity.",
               "Unknown disclosure and untrusted/malformed geometry remain separate fail-closed outcomes.",
               "Aggregate multi-severity rates have no row-independent Wilson CI; retain source-cluster intervals."])
    for key, rows in sorted(groups.items()):
        group = dict(zip(("source", "view", "condition", "dataset", "severity"), key))
        group.update(metrics(rows))
        if key[0] == "matrix":
            group["strict_review_wilson"] = wilson(group["strict"]["reviews"], len(rows))
            group["default_review_wilson"] = wilson(group["default"]["reviews"], len(rows))
        summary["groups"].append(group)
    summary["acceptance"] = dict(
        strict_reproduces_saved_policy=True, evidence_states_unchanged=True,
        missing_disclosure_results_unchanged=True, signed_geometry_and_reference_not_recomputed=True,
        original_input_hashes_unchanged=True, zero_gpu_inference=True, zero_signing=True,
        ai_exemption_does_not_apply_to_input_failures=True,
    )
    return summary


def render_report(summary):
    lines = ["# Disclosure-conditioned versus strict review policy", "",
             "Saved validated records replayed on the server CPU; no inference, signing or fresh C2PA validation.",
             "Default policy changes only evidence-loss escalation under verified chain-wide AI disclosure.",
             "Evidence, reference, transform and detector measurements remain unchanged.", "",
             "## Headline attack results (trusted geometry, no AI disclosure)", "",
             "| Cohort | Escapes | Strict reviewed | Default reviewed |", "|---|---:|---:|---:|"]
    for source in ("sdxl", "pixart", "position", "mask-aware"):
        values = summary["source_views"][f"{source}::trusted-editor"]
        lines.append(f"| {source} | {values['escapes']} | {values['strict']['reviewed_escapes']} | {values['default']['reviewed_escapes']} |")
    lines += ["", "## Matrix: edit type x signed disclosure condition", "",
              "| Edit | Disclosure condition | Evidence anomalies | Strict review | Default review |", "|---|---|---:|---:|---:|"]
    for group in summary["groups"]:
        if group["source"] == "matrix":
            n = group["rows"]
            lines.append(f"| {group['dataset']} | {group['condition']} | {group['evidence_anomalies']}/{n} | {group['strict']['reviews']}/{n} | {group['default']['reviews']}/{n} |")
    lines += ["", "## Interpretation and boundaries", ""] + [f"- {note}" for note in summary["notes"]]
    lines += ["- Missing reference, discontinuity and malformed geometry are not auto-accepted under either mode.",
              "- The strict mode remains a continuity-monitoring cost control; review does not prove malicious intent.",
              "- No clean-negative specificity claim is derived from absent signed references.", "",
              "## Acceptance", ""] + [f"- {name}: {value}" for name, value in summary["acceptance"].items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/source_claims/policy/initial")
    args = parser.parse_args()
    started = time.monotonic()
    source_rows, bindings = read_sources(ROOT)
    output = reserve_output(ROOT, args.output)
    code_paths = [Path(__file__).resolve(), ROOT / "src/verification/review_policy.py",
                  ROOT / "src/provenance/provenance_common.py", ROOT / "tests/test_review_policy.py"]
    code_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in code_paths}
    try:
        geometry_lookup = {(r["base_case_id"], r["condition"]): r for r in source_rows["geometry"]}
        records = []
        with (output / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for source, rows in source_rows.items():
                seen = set()
                for original in rows:
                    before = record_hash(original)
                    for view, row in contexts(source, original, geometry_lookup):
                        result = evaluate_context(source, original, view, row)
                        identity = (result["case_id"], view)
                        if identity in seen:
                            raise RuntimeError(f"duplicate record/view: {source} {identity}")
                        seen.add(identity)
                        records.append(result)
                        stream.write(json.dumps(result, sort_keys=True, ensure_ascii=False) + "\n")
                    if before != record_hash(original):
                        raise RuntimeError("in-memory source mutated")
        for item in bindings.values():
            if sha256(ROOT / item["path"]) != item["sha256"]:
                raise RuntimeError("source changed during replay")
        if any(sha256(ROOT / path) != digest for path, digest in code_hashes.items()):
            raise RuntimeError("code changed during replay")
        summary = build_summary(records, bindings)
        summary.update(code_sha256=code_hashes, python=sys.version, platform=platform.platform(),
                       elapsed_seconds=time.monotonic() - started)
        with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        with (output / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(render_report(summary))
        with (output / "table_matrix.csv").open("x", encoding="utf-8", newline="") as stream:
            fields = ["dataset", "condition", "rows", "evidence_anomalies", "strict_reviews", "default_reviews"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for group in summary["groups"]:
                if group["source"] == "matrix":
                    writer.writerow({**{field: group[field] for field in fields[:4]},
                                     "strict_reviews": group["strict"]["reviews"],
                                     "default_reviews": group["default"]["reviews"]})
        print(json.dumps(dict(acceptance=summary["acceptance"], source_records=summary["source_record_count"],
                              policy_views=len(records), output=str(output), elapsed_seconds=summary["elapsed_seconds"])))
    except Exception as error:
        with (output / "FAILED.json").open("x", encoding="utf-8") as stream:
            json.dump({"error_type": type(error).__name__, "error": str(error)}, stream, indent=2)
        raise


if __name__ == "__main__":
    main()
