"""Server-only, CPU-only comparison over immutable accepted audit records.

The metadata baseline assumes the issuing tool uses this regional watermark
as an AI-use marker. That is an application assumption, NOT an assertion field
or a generic inference about arbitrary watermarks. No saved verdict is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROWS = "results/source_claims/policy/reclassified/rows.jsonl"
SUMMARY = "results/source_claims/policy/reclassified/summary.json"
ROWS_HASH = "510a202ba522855120f66fbbcdcc6312f2dbc5f31d93a7f0b2cab3d5204727ce"
SUMMARY_HASH = "cc08bf158aa645ec3da3f10fa97fd2dd9dc3024dbfa6b7f1d6d0790237f809e0"
META_FIELDS = (
    "lineage", "reference", "semantics", "manifest_valid",
    "geometry_gate", "geometry_trust_gate",
)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def shared_gate(meta):
    """Same recorded input gates; no evidence, bits, logits, or pixels read."""
    if meta["lineage"] == "discontinuity":
        return "discontinuity"
    if meta["lineage"] == "no-manifest":
        return "no-reference"
    if meta["lineage"] == "invalid-chain" or not meta["manifest_valid"]:
        return "invalid-chain"
    if (meta["geometry_gate"] in {"reject-invalid", "reject-missing"}
            or meta["geometry_trust_gate"] == "schema-rejected"):
        return "geometry-rejected"
    if meta["reference"] == "no-reference":
        return "no-reference"
    if meta["geometry_trust_gate"] == "review-untrusted":
        return "review-untrusted-geometry"
    if meta["geometry_trust_gate"] == "not-reached":
        raise ValueError("accepted reference unexpectedly precedes trust gate")
    if meta["semantics"] == "unknown":
        return "review-unknown-disclosure"
    return None


def metadata_policy(meta):
    failure = shared_gate(meta)
    if failure:
        return failure
    if meta["reference"] not in {"signed-current", "signed-ancestor"}:
        raise ValueError("baseline requires a resolved signed regional assertion")
    if meta["semantics"] == "no-ai-disclosure-in-chain":
        return "review-assertion-without-ai-disclosure"
    if meta["semantics"] == "ai-disclosed-in-chain":
        return "ai-disclosed-no-source-reminder"
    raise ValueError("unrecognized chain-wide disclosure state")


def unit_checks():
    meta = dict(lineage="ancestor", reference="signed-ancestor",
                semantics="no-ai-disclosure-in-chain", manifest_valid=True,
                geometry_gate="accepted", geometry_trust_gate="trusted")
    assert metadata_policy(meta) == "review-assertion-without-ai-disclosure"
    assert metadata_policy(dict(meta, semantics="ai-disclosed-in-chain")) == "ai-disclosed-no-source-reminder"
    assert metadata_policy(dict(meta, lineage="discontinuity", reference="no-reference")) == "discontinuity"
    assert metadata_policy(dict(meta, manifest_valid=False)) == "invalid-chain"
    assert metadata_policy(dict(meta, geometry_gate="reject-missing")) == "geometry-rejected"
    assert metadata_policy(dict(meta, reference="no-reference")) == "no-reference"
    assert metadata_policy(dict(meta, geometry_trust_gate="review-untrusted")) == "review-untrusted-geometry"
    assert metadata_policy(dict(meta, semantics="unknown")) == "review-unknown-disclosure"
    return 8


def update(counter, row, baseline, gate):
    counter["rows"] += 1
    counter["gate:" + (gate or "passed")] += 1
    counter["metadata_verdict:" + baseline] += 1
    counter["evidence:" + row["evidence"]] += 1
    if gate:
        if baseline != row["default_policy_verdict"]:
            raise ValueError("shared gate differs from accepted default verdict")
        return
    counter["eligible"] += 1
    baseline_prompt = baseline == "review-assertion-without-ai-disclosure"
    full_prompt = row["default_requires_review"] or row["default_source_conflict"]
    counter["metadata_source_prompts"] += baseline_prompt
    counter["full_source_prompts"] += full_prompt
    counter["metadata_only_prompts"] += baseline_prompt and not full_prompt
    counter["full_only_prompts"] += full_prompt and not baseline_prompt
    counter["default_evidence_reviews"] += row["default_requires_review"]
    counter["strict_reviews"] += row["strict_requires_review"]
    counter["source_conflicts"] += row["default_source_conflict"]
    counter["evidence_anomalies"] += row["evidence_anomaly"]
    if row["baseline_escape"]:
        counter["escapes"] += 1
        counter["metadata_escape_prompts"] += baseline_prompt
        counter["full_escape_prompts"] += full_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if sys.platform != "linux" or str(root) != ".":
        raise RuntimeError("this evaluation is authorized on the experiment server only")
    output = (root / args.output).resolve()
    allowed = (root / "results/source_claims/baseline").resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("output must be a new child of results/source_claims/baseline")
    if output.exists():
        raise FileExistsError("refusing to overwrite an earlier result")
    started = time.monotonic()
    unit_tests = unit_checks()
    inputs = {}
    for relative, expected in ((ROWS, ROWS_HASH), (SUMMARY, SUMMARY_HASH)):
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("source must remain in the experiment repository")
        observed = sha256(path)
        if observed != expected:
            raise ValueError("accepted replay input fingerprint changed: " + relative)
        inputs[relative] = observed
    summary = json.loads((root / SUMMARY).read_text(encoding="utf-8"))
    for entry in summary["inputs"].values():
        source = (root / entry["path"]).resolve(strict=True)
        if not source.is_relative_to(root) or sha256(source) != entry["sha256"]:
            raise ValueError("underlying accepted audit source fingerprint changed")
    groups = defaultdict(Counter)
    count = 0
    with (root / ROWS).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["gpu_inference_calls"] or row["manifest_signing_calls"]:
                raise ValueError("replay row unexpectedly records new inference/signing")
            meta = {name: row[name] for name in META_FIELDS}
            baseline = metadata_policy(meta)
            gate = shared_gate(meta)
            key = (row["source"], row["view"], "all", "all")
            update(groups[key], row, baseline, gate)
            if row["source"] == "matrix":
                update(groups[(row["source"], row["view"], row["condition"], "all")], row, baseline, gate)
                update(groups[(row["source"], row["view"], row["condition"], row["dataset"])], row, baseline, gate)
            count += 1
    if count != summary["policy_view_count"] or count != 47600:
        raise ValueError("accepted replay size changed")
    if any(stats["full_only_prompts"] for stats in groups.values()):
        raise ValueError("unexpected pixel-only source prompt requires manual review")
    for relative, expected in inputs.items():
        if sha256(root / relative) != expected:
            raise ValueError("input changed during replay")
    report = dict(
        schema="assertion-baseline-comparison-1", execution="server CPU; accepted-cache replay",
        fresh_c2pa_validation=False, gpu_inference_calls=0, signing_calls=0,
        shared_gates=True, saved_reference_as_assertion_presence=True,
        application_assumption="the known issuing tool uses this watermark as an AI-use marker",
        assertion_explicit_ai_source_field=False,
        baseline_uses=META_FIELDS, baseline_reads_pixel_evidence=False,
        unit_checks=unit_tests, input_hashes=inputs, underlying_inputs=summary["inputs"],
        checked_policy_views=count, elapsed_seconds=round(time.monotonic() - started, 3),
        python=platform.python_version(), script_sha256=sha256(Path(__file__)),
        groups=[dict(source=key[0], view=key[1], condition=key[2], dataset=key[3],
                     **dict(sorted(stats.items()))) for key, stats in sorted(groups.items())],
        limitations=[
            "Source prompts include conflicts or review, not an assertion that every prompt proves maliciousness.",
            "The baseline uses accepted resolved-reference status as a proxy for a parsed signed assertion.",
            "There is no explicit AI-source field in that assertion; arbitrary watermark presence alone does not imply AI.",
            "AI-disclosed zero source prompts follow the definition, not empirical specificity.",
            "Experiments and trust views reuse assets and are not independent sources.",
            "Pixel states measure current evidence; they cannot distinguish never-embedded from previously removed without additional evidence.",
            "All gates are retained for the matched comparison even though metadata-only assessment need not require crop geometry.",
        ],
        passed=True,
    )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
