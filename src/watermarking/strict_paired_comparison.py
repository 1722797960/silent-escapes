"""Strict-paired metadata baseline over immutable protocol-v2 rows.

This server-only CPU analysis aligns the assertion-aware metadata policy with
the exact source eligibility rule used by the paper: a source must be detected
at zero crop before any later non-detection can count as a strict escape.

The metadata policy assumes that the known issuing tool uses the resolved
regional-watermark assertion as an AI-use marker. The assertion itself has no
explicit AI-source field, so the result is an application-policy comparison,
not a generic inference from arbitrary watermark metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path


SERVER_ROOT = Path(".")
OUTPUT_ROOT = Path("results/source_claims/baseline")
INPUTS = {
    "sdxl": {
        "path": Path("results/centered_cropping/verified_sdxl/rows.jsonl"),
        "sha256": "2766f727d6e3822589de7f22aed8f66b9c40a66e70f8f3a6d1d457d2548c48e0",
        "evidence_field": "raw_evidence",
    },
    "pixart": {
        "path": Path("results/centered_cropping/verified_pixart/audit_rows.jsonl"),
        "sha256": "c492aa4a657189e34a48572abf31834198fc342ce12b60c0603a497709dfa5a0",
        "evidence_field": "evidence",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [round(center - radius, 8), round(center + radius, 8)]


def load_rows(root: Path, spec: dict[str, object]) -> list[dict[str, object]]:
    relative = spec["path"]
    if not isinstance(relative, Path):
        raise TypeError("input path must be a Path")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("input escaped the experiment root")
    observed = sha256(path)
    if observed != spec["sha256"]:
        raise ValueError(f"input fingerprint changed: {relative}")
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("gpu_inference_calls") != 0:
                raise ValueError("accepted row unexpectedly records GPU inference")
            rows.append(row)
    if len(rows) != 1800:
        raise ValueError(f"expected 1800 accepted rows in {relative}, got {len(rows)}")
    return rows


def analyze(name: str, rows: list[dict[str, object]], evidence_field: str) -> dict[str, object]:
    zero_rows: dict[int, dict[str, object]] = {}
    for row in rows:
        index = int(row["image_index"])
        crop = float(row["crop_frac"])
        if crop == 0.0:
            if index in zero_rows:
                raise ValueError(f"duplicate zero-crop row for {name} image {index}")
            zero_rows[index] = row
    if len(zero_rows) != 200:
        raise ValueError(f"expected 200 zero-crop rows for {name}")

    eligible = {
        index
        for index, row in zero_rows.items()
        if row[evidence_field] == "message-detected"
    }
    strict_rows = [row for row in rows if int(row["image_index"]) in eligible]
    evidence = Counter(str(row[evidence_field]) for row in strict_rows)
    escapes = [row for row in strict_rows if row[evidence_field] != "message-detected"]

    for row in strict_rows:
        if not row.get("manifest_valid"):
            raise ValueError("strict cohort contains an invalid manifest")
        if row.get("reference") not in {"signed-current", "signed-ancestor"}:
            raise ValueError("strict cohort lacks a resolved signed assertion")
        if row.get("semantics") != "no-ai-disclosure-in-chain":
            raise ValueError("strict cohort unexpectedly discloses AI in the chain")

    breakdown = Counter(str(row[evidence_field]) for row in escapes)
    diagnosed = breakdown["region-removed"] + breakdown["signal-suppressed"]
    silent_other = breakdown["silent-other"]
    if diagnosed + silent_other != len(escapes):
        raise ValueError("strict escape partition is incomplete")

    # Under the stated issuer/tool convention, every strict escape retains a
    # resolved signed assertion while omitting AI disclosure, so every one
    # receives a metadata-only source-risk prompt.
    metadata_prompts = len(escapes)
    return {
        "dataset": name,
        "sources": len(zero_rows),
        "eligible_sources": len(eligible),
        "excluded_zero_crop_failures": len(zero_rows) - len(eligible),
        "eligible_rows": len(strict_rows),
        "strict_escapes": len(escapes),
        "strict_escape_evidence": dict(sorted(breakdown.items())),
        "metadata_source_risk_prompts": metadata_prompts,
        "metadata_prompt_rate": round(metadata_prompts / len(escapes), 8),
        "metadata_prompt_wilson_95": wilson(metadata_prompts, len(escapes)),
        "pixel_evidence_diagnoses": diagnosed,
        "pixel_diagnosis_rate": round(diagnosed / len(escapes), 8),
        "pixel_diagnosis_wilson_95": wilson(diagnosed, len(escapes)),
        "silent_other": silent_other,
        "evidence_all_eligible_rows": dict(sorted(evidence.items())),
    }


def render_report(summary: dict[str, object]) -> str:
    lines = [
        "# Strict-paired assertion baseline",
        "",
        "This CPU-only replay aligns the metadata-only policy with the paper's",
        "zero-edit source eligibility rule. It performs no GPU inference, C2PA",
        "signing, or pixel decoding.",
        "",
        "| Dataset | Eligible sources | Strict escapes | Metadata prompts | Pixel diagnoses | Silent-other |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in summary["results"]:
        lines.append(
            "| {dataset} | {eligible_sources}/200 | {strict_escapes} | "
            "{metadata_source_risk_prompts}/{strict_escapes} | "
            "{pixel_evidence_diagnoses}/{strict_escapes} | {silent_other} |".format(**result)
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The metadata policy treats a resolved regional-watermark assertion",
            "from the known issuing tool as an AI-use marker. The assertion has no",
            "explicit AI-source field. These prompts therefore depend on issuer/tool",
            "semantics and do not generalize to arbitrary watermarks or assertions.",
            "The pixel verifier contributes evidence diagnosis: it separates region",
            "removal, signal suppression, and residual silent-other cases.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    if sys.platform != "linux" or root != SERVER_ROOT:
        raise RuntimeError("authorized only on the experiment server root")
    output = (root / args.output).resolve()
    allowed = (root / OUTPUT_ROOT).resolve(strict=True)
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("output must be a new child of results/source_claims/baseline")
    if output.exists():
        raise FileExistsError("refusing to overwrite an earlier result")

    started = time.monotonic()
    results = []
    input_hashes = {}
    for name, spec in INPUTS.items():
        rows = load_rows(root, spec)
        results.append(analyze(name, rows, str(spec["evidence_field"])))
        input_hashes[str(spec["path"])] = str(spec["sha256"])

    summary = {
        "schema": "strict-paired-assertion-baseline-1",
        "execution": "server CPU; immutable accepted-row replay",
        "application_assumption": (
            "the known issuing tool uses the resolved regional-watermark "
            "assertion as an AI-use marker"
        ),
        "assertion_explicit_ai_source_field": False,
        "fresh_c2pa_validation": False,
        "gpu_inference_calls": 0,
        "manifest_signing_calls": 0,
        "input_hashes": input_hashes,
        "results": results,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "python": platform.python_version(),
        "script_sha256": sha256(Path(__file__)),
        "passed": True,
    }

    output.mkdir(parents=True, exist_ok=False)
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(render_report(summary))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
