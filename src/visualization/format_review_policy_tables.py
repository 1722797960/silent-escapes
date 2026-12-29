"""Make manuscript-oriented tables without disguising blocked cases as zero risk."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIXEL_EVIDENCE = {"message-detected", "region-removed", "signal-suppressed", "silent-other"}
EDIT_NAMES = {
    "identity_resave": "PNG re-save", "jpeg_q90": "JPEG Q90", "resize_90": "Resize 90%",
    "safe_crop_1pct": "Mask-preserving crop 1%",
    "centered_crop_10pct_per_side": "Centered crop 10% per side (36% area removed)",
    "centered_crop_20pct_per_side": "Centered crop 20% per side (64% area removed)",
    "mask_aware_crop_rho_0.4": "Mask-aware crop (40% area removed)",
    "lama_inpainting": "Exact-mask LaMa inpainting",
}


def table_row(group):
    total = group["rows"]
    evaluated = sum(count for label, count in group["evidence_states"].items() if label in PIXEL_EVIDENCE)
    if evaluated == total:
        anomaly = f"{group['evidence_anomalies']}/{total}"
        strict = f"{group['strict']['reviews']}/{total}"
        default = f"{group['default']['reviews']}/{total}"
        disposition = "Evidence evaluated"
    else:
        anomaly = "Not evaluated: no signed reference"
        strict = "Blocked: discontinuity"
        default = "Blocked: discontinuity"
        disposition = f"{group['strict']['policy_verdicts'].get('discontinuity', 0)}/{total} discontinuity"
        if evaluated != 0 or group["strict"]["policy_verdicts"] != {"discontinuity": total}:
            raise RuntimeError("unrecognized non-evaluated matrix cell")
    return dict(edit=EDIT_NAMES[group["dataset"]], disclosure=group["condition"],
                evidence_anomalies=anomaly, strict_review=strict, default_review=default,
                disposition=disposition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/source_claims/policy/initial")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve(strict=True)
    if not output.is_relative_to(ROOT) or not output.is_relative_to((ROOT / "results/source_claims/policy").resolve()):
        raise ValueError("output must stay within review_policy results")
    data = (output / "summary.json").read_bytes()
    summary = json.loads(data)
    rows = [table_row(group) for group in summary["groups"] if group["source"] == "matrix"]
    lines = ["# Policy comparison for manuscript preparation", "",
             "These tables replay accepted evidence; they are not new detector experiments.",
             "Zero honest-disclosure escalation is a policy definition, not measured specificity.",
             "Cut-chain outcomes are blocked, not successful zero-review observations.", "",
             "| Edit | Disclosure | Evidence anomalies | Strict review | Default review | Gate disposition |",
             "|---|---|---|---|---|---|"]
    fields = ["edit", "disclosure", "evidence_anomalies", "strict_review", "default_review", "disposition"]
    lines.extend("| " + " | ".join(row[field] for field in fields) + " |" for row in rows)
    lines += ["", "AI disclosure only in a verified ancestor has the same policy as current disclosure.",
              "Silent-other remains unresolved in both modes; no-review is not proof of intact evidence.",
              "Untrusted or malformed geometry remains subject to separate review/rejection gates.", "",
              "Summary SHA-256: " + hashlib.sha256(data).hexdigest()]
    with (output / "publication_tables.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    with (output / "publication_matrix.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"cells": len(rows), "blocked_cells": sum(r["disposition"] != "Evidence evaluated" for r in rows)}))


if __name__ == "__main__":
    main()
