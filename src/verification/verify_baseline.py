"""Independent server-only verification of metadata-baseline replay counters."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(".")
OUTPUT = ROOT / "results/source_claims/baseline/complete"
BLOCKED = {
    "discontinuity", "invalid-chain", "geometry-rejected", "no-reference",
    "review-untrusted-geometry", "review-unknown-disclosure",
}


def main():
    if sys.platform != "linux" or not ROOT.is_dir():
        raise RuntimeError("server-only independent verification")
    summary = json.loads((OUTPUT / "summary.json").read_text())
    totals = defaultdict(Counter)
    gates = Counter()
    count = 0
    errors = []
    for relative, expected in summary["input_hashes"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("accepted input changed")
    with (ROOT / "results/source_claims/policy/reclassified/rows.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            saved = row["default_policy_verdict"]
            gates[saved] += 1
            if saved in BLOCKED:
                continue
            if row["reference"] not in {"signed-current", "signed-ancestor"}:
                errors.append("eligible row without signed assertion/reference")
            undisclosed = row["semantics"] == "no-ai-disclosure-in-chain"
            expected_full = undisclosed and row["evidence"] in {
                "message-detected", "region-removed", "signal-suppressed",
            }
            recorded_full = row["default_requires_review"] or row["default_source_conflict"]
            if recorded_full != expected_full:
                errors.append("saved default source-prompt rule mismatch")
            escape = row["match_count"] is not None and row["match_count"] < 24
            if escape != row["baseline_escape"]:
                errors.append("escape definition mismatch")
            keys = [(row["source"], row["view"], "all", "all")]
            if row["source"] == "matrix":
                keys.extend([
                    (row["source"], row["view"], row["condition"], "all"),
                    (row["source"], row["view"], row["condition"], row["dataset"]),
                ])
            for key in keys:
                counter = totals[key]
                counter["eligible"] += 1
                counter["metadata_source_prompts"] += undisclosed
                counter["full_source_prompts"] += expected_full
                counter["metadata_only_prompts"] += undisclosed and not expected_full
                counter["full_only_prompts"] += expected_full and not undisclosed
                if escape:
                    counter["escapes"] += 1
                    counter["metadata_escape_prompts"] += undisclosed
                    counter["full_escape_prompts"] += expected_full
    for group in summary["groups"]:
        key = tuple(group[name] for name in ("source", "view", "condition", "dataset"))
        for field in (
            "eligible", "metadata_source_prompts", "full_source_prompts",
            "metadata_only_prompts", "full_only_prompts", "escapes",
            "metadata_escape_prompts", "full_escape_prompts",
        ):
            if group.get(field, 0) != totals[key][field]:
                errors.append("counter mismatch: " + str(key) + " " + field)
    expected_headlines = {
        "sdxl": (752, 684, 68), "pixart": (940, 869, 71),
        "position": (2774, 2017, 757), "mask-aware": (914, 854, 60),
    }
    for source, expected in expected_headlines.items():
        stats = totals[(source, "trusted-editor", "all", "all")]
        observed = tuple(stats[name] for name in ("metadata_escape_prompts", "full_escape_prompts", "metadata_only_prompts"))
        if observed != expected:
            errors.append("headline mismatch: " + source)
    if count != 47600:
        errors.append("wrong replay view count")
    report = dict(
        passed=not errors, mismatches=len(errors), errors=errors,
        checked_policy_views=count, independent_formula="signed assertion AND no chain-wide AI disclosure",
        summary_sha256=hashlib.sha256((OUTPUT / "summary.json").read_bytes()).hexdigest(),
        input_hashes_unchanged=True, gpu_inference_calls=0, signing_calls=0,
        fresh_c2pa_validation=False,
    )
    with (OUTPUT / "verification.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
