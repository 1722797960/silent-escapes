"""Independently verify policy replay against immutable accepted source rows.

Uses standard-library JSON only; does not import the new policy or replay
implementation and cannot invoke a signer or detector.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_rows(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def canonical_hash(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def original_context(source, row, originals):
    if source == "sdxl":
        for view, prefix in (("trusted-editor", "trusted"), ("untrusted-editor", "untrusted")):
            yield view, {**row, "evidence": row[prefix + "_evidence"],
                         "policy_verdict": row[prefix + "_policy_verdict"],
                         "geometry_trust_gate": row[prefix + "_geometry_gate"]}
    elif source == "trust":
        matches = originals["geometry_index"][(row["base_case_id"], row["geometry_condition"])]
        assert row["manifest_sha256"] == matches["manifest_sha256"]
        yield row["editor_trust"], {**matches, **row}
    elif "conditions" in row:
        for view, state in row["conditions"].items():
            yield view, {**row, **state}
    else:
        yield "validated", row


def verify_record(observed, original, context):
    assert observed["source_record_sha256"] == canonical_hash(original)
    for field in ("manifest_sha256", "lineage", "reference", "semantics", "manifest_valid", "evidence",
                  "match_count", "region_retention", "logit_in_region"):
        assert observed[field] == context.get(field), field
    for field, fallback in (("geometry_gate", "not-applicable"), ("geometry_trust_gate", "not-applicable")):
        assert observed[field] == context.get(field, fallback), field
    assert observed["pixel_cache_key"] == context.get("pixel_cache_key", context.get("pixel_key"))
    old = context["policy_verdict"]
    assert observed["strict_policy_verdict"] == old
    exempted = (old in {"review-evidence-removal", "review-signal-suppression"}
                and context["semantics"] == "ai-disclosed-in-chain")
    expected = "ai-disclosed-evidence-loss" if exempted else old
    assert observed["default_policy_verdict"] == expected
    assert observed["evidence_anomaly"] == (context["evidence"] in {"region-removed", "signal-suppressed"})
    assert observed["baseline_escape"] == (context.get("match_count") is not None and context["match_count"] < 24)
    assert observed["required_matches"] == context.get("required_matches", 24) == 24
    for mode, verdict in (("default", expected), ("strict", old)):
        assert observed[mode + "_requires_review"] == verdict.startswith("review-")
        assert observed[mode + "_source_conflict"] == (verdict == "integrity-clash")
    assert observed["gpu_inference_calls"] == observed["manifest_signing_calls"] == 0
    if old in {"geometry-rejected", "review-untrusted-geometry", "discontinuity", "no-reference", "invalid-chain"}:
        assert expected == old
    return exempted


def verify_aggregates(summary, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"] + "::" + row["view"]].append(row)
    assert set(groups) == set(summary["source_views"])
    for key, values in groups.items():
        saved = summary["source_views"][key]
        assert saved["rows"] == len(values)
        assert saved["evidence_states"] == dict(Counter(r["evidence"] for r in values))
        escapes = sum(r["baseline_escape"] for r in values)
        assert saved["escapes"] == escapes
        assert saved["evidence_anomalies"] == sum(r["evidence_anomaly"] for r in values)
        for mode in ("strict", "default"):
            verdicts = Counter(r[mode + "_policy_verdict"] for r in values)
            reviews = sum(r[mode + "_requires_review"] for r in values)
            reviewed_escapes = sum(r["baseline_escape"] and r[mode + "_requires_review"] for r in values)
            assert saved[mode]["policy_verdicts"] == dict(verdicts)
            assert saved[mode]["reviews"] == reviews
            assert saved[mode]["reviewed_escapes"] == reviewed_escapes
            assert saved[mode]["review_rate"] == reviews / len(values)
            assert saved[mode]["escape_review_rate"] == (reviewed_escapes / escapes if escapes else None)
    return groups


def verify_matrix(output, rows, summary):
    groups = defaultdict(list)
    for row in rows:
        if row["source"] == "matrix":
            groups[(row["dataset"], row["condition"])].append(row)
    saved = {(g["dataset"], g["condition"]): g for g in summary["groups"] if g["source"] == "matrix"}
    assert set(groups) == set(saved)
    with (output / "table_matrix.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = {(r["dataset"], r["condition"]): r for r in csv.DictReader(stream)}
    assert set(groups) == set(csv_rows)
    for key, values in groups.items():
        assert len(values) == 200
        numbers = dict(rows=len(values), evidence_anomalies=sum(r["evidence_anomaly"] for r in values),
                       strict_reviews=sum(r["strict_requires_review"] for r in values),
                       default_reviews=sum(r["default_requires_review"] for r in values))
        for field, count in numbers.items():
            assert int(csv_rows[key][field]) == count
        assert saved[key]["strict"]["reviews"] == numbers["strict_reviews"]
        assert saved[key]["default"]["reviews"] == numbers["default_reviews"]
    return len(groups)


def run_verification(output):
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    originals = {}
    for name, binding in summary["inputs"].items():
        path = (ROOT / binding["path"]).resolve(strict=True)
        assert path.is_relative_to(ROOT)
        assert digest(path) == binding["sha256"]
        originals[name] = read_rows(path)
        assert len(originals[name]) == binding["rows"]
    originals["geometry_index"] = {(r["base_case_id"], r["condition"]): r for r in originals["geometry"]}
    rows = read_rows(output / "rows.jsonl")
    lookup = {(r["source"], r["case_id"], r["view"]): r for r in rows}
    assert len(lookup) == len(rows) == summary["policy_view_count"]
    checked, changed = set(), 0
    for source in summary["inputs"]:
        for original in originals[source]:
            for view, context in original_context(source, original, originals):
                case_id = context.get("run_id", context.get("case_id"))
                key = (source, case_id, view)
                assert key not in checked
                changed += verify_record(lookup[key], original, context)
                checked.add(key)
    assert checked == set(lookup)
    verify_aggregates(summary, rows)
    cells = verify_matrix(output, rows, summary)
    for path, expected in summary["code_sha256"].items():
        assert digest(ROOT / path) == expected
    return dict(passed=True, checked_policy_views=len(checked), expected_policy_changes=changed,
                empirical_matrix_cells=cells, mismatches=0, gpu_inference_calls=0, manifest_signing_calls=0,
                fresh_c2pa_validation=False, verifier_sha256=digest(Path(__file__).resolve()),
                source_summary_sha256=digest(output / "summary.json"),
                source_rows_sha256=digest(output / "rows.jsonl"))


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions; do not use python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/source_claims/policy/initial")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve(strict=True)
    if not output.is_relative_to(ROOT) or not output.is_relative_to((ROOT / "results/source_claims/policy").resolve()):
        raise ValueError("verification must stay within review_policy results")
    report = run_verification(output)
    with (output / "verification.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
