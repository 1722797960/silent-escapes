"""Evaluate C2PA 2.4 AI Disclosure in the protocol-v2 policy pipeline.

The matrix changes only signed manifest semantics and lineage topology.  It
reuses sanitized pixels and frozen evidence states from the completed 8,000-row
Protocol-v2 matrix, so this CPU-only runner never loads a watermark detector.
Pilot and full outputs are separate and the runner refuses silent overwrites.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from provenance_common import policy_verdict
from read_actions import decoded_rgb_sha256, inspect_asset


ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


from src.shared_io import load_json


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def select_cases(
    cases: list[dict[str, Any]], config: dict[str, Any], mode: str
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[case["dataset"]].append(case)
    for values in grouped.values():
        values.sort(key=lambda row: (int(row["dataset_index"]), row["case_id"]))

    selected: list[dict[str, Any]] = []
    if mode == "pilot":
        allocation = config["pilot_per_dataset"]
        if set(grouped) != set(allocation):
            raise RuntimeError(
                f"pilot dataset mismatch: available={sorted(grouped)} configured={sorted(allocation)}"
            )
        for dataset in sorted(grouped):
            selected.extend(grouped[dataset][: int(allocation[dataset])])
        expected = int(config["expected_pilot_cases"])
    else:
        per_dataset = int(config["full_per_dataset"])
        for dataset in sorted(grouped):
            selected.extend(grouped[dataset][:per_dataset])
        expected = int(config["expected_full_cases"])
    if len(selected) != expected:
        raise RuntimeError(f"{mode} expected {expected} cases, selected {len(selected)}")
    return selected


def parent_profile(condition: dict[str, Any]) -> str:
    disclosure = condition.get("parent_ai_disclosure") or "none"
    return f"{condition['parent_semantics']}__{disclosure}"


def expected_parent_semantics(condition: dict[str, Any]) -> str:
    if condition["parent_semantics"] == "ai" or condition.get("parent_ai_disclosure"):
        return "ai-disclosed-in-chain"
    return "no-ai-disclosure-in-chain"


def parent_path(output: Path, image: str, condition: dict[str, Any]) -> Path:
    return output / "parents" / parent_profile(condition) / f"{Path(image).stem}.png"


def extract_region(base_matrix: Path, image: str) -> dict[str, Any]:
    archived = base_matrix / "parents/ai" / f"{Path(image).stem}.png"
    if not archived.is_file():
        raise FileNotFoundError(f"frozen parent missing: {archived}")
    inspection = inspect_asset(archived)
    if not inspection["manifest_valid"]:
        raise RuntimeError(f"frozen parent is invalid: {archived}")
    region = inspection.get("region_assertion")
    if not isinstance(region, dict):
        raise RuntimeError(f"frozen parent lacks a valid region assertion: {archived}")
    return region


def prepare_parents(
    cases: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
    *,
    base_matrix: Path,
    e2e_root: Path,
    output: Path,
    signer: Any,
    resume: bool,
) -> None:
    from provenance_sign_helpers import parent_manifest, sign_file

    by_image: dict[str, dict[str, Any]] = {}
    for case in cases:
        by_image.setdefault(case["image"], case)
    profiles: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        if condition["topology"] != "cut-chain":
            profiles.setdefault(parent_profile(condition), condition)

    rows: list[dict[str, Any]] = []
    for image in sorted(by_image):
        case = by_image[image]
        source = (e2e_root / case["parent_source_relpath"]).resolve(strict=True)
        region = extract_region(base_matrix, image)
        source_pixels = decoded_rgb_sha256(source)
        for profile, condition in sorted(profiles.items()):
            destination = parent_path(output, image, condition)
            if not destination.exists():
                sign_file(
                    source,
                    destination,
                    parent_manifest(
                        destination.name,
                        condition["parent_semantics"],
                        region,
                        ai_disclosure_profile=condition.get("parent_ai_disclosure"),
                    ),
                    signer,
                )
            elif not resume:
                raise FileExistsError(f"refusing to reuse {destination}; pass --resume")
            inspection = inspect_asset(destination)
            if not inspection["manifest_valid"]:
                raise RuntimeError(f"prepared parent is invalid: {destination}")
            expected = expected_parent_semantics(condition)
            if inspection["chain_semantics"] != expected:
                raise RuntimeError(
                    f"prepared parent semantics mismatch: {profile}: "
                    f"{inspection['chain_semantics']} != {expected}"
                )
            if decoded_rgb_sha256(destination) != source_pixels:
                raise RuntimeError(f"parent signing changed decoded pixels: {destination}")
            rows.append(
                {
                    "image": image,
                    "profile": profile,
                    "semantics": inspection["chain_semantics"],
                    "signed_parent": str(destination.relative_to(output)),
                    "sha256": sha256_file(destination),
                }
            )
    atomic_json(output / "parent_index.json", {"count": len(rows), "rows": rows})


def sign_child(
    *,
    case: dict[str, Any],
    condition: dict[str, Any],
    pixels: Path,
    signed: Path,
    parent: Path | None,
    signer: Any,
) -> None:
    from provenance_sign_helpers import (
        ai_disclosure_assertion,
        child_actions,
        created_action,
        sign_file,
    )

    request = {"crop_transform": case.get("crop_transform"), "child_disclosure": "omitted"}
    if condition["topology"] == "cut-chain":
        actions = [
            created_action(condition["parent_semantics"], "ProtocolV2DisclosureMatrix/1.0"),
            *child_actions(request, with_parent=False),
        ]
        assertions: list[dict[str, Any]] = [
            {"label": "c2pa.actions.v2", "data": {"actions": actions}}
        ]
        disclosure = ai_disclosure_assertion(condition.get("current_ai_disclosure"))
        if disclosure is not None:
            assertions.append(disclosure)
        manifest = {
            "claim_generator": "protocol_v2_ai_disclosure_matrix/1.0",
            "format": "image/png",
            "title": signed.name,
            "assertions": assertions,
        }
        sign_file(pixels, signed, manifest, signer)
        return
    if parent is None:
        raise ValueError("ancestor-reference signing requires a parent")
    assertions = [{
        "label": "c2pa.actions.v2",
        "data": {"actions": child_actions(request, with_parent=True)},
    }]
    disclosure = ai_disclosure_assertion(condition.get("current_ai_disclosure"))
    if disclosure is not None:
        assertions.append(disclosure)
    manifest = {
        "claim_generator": "protocol_v2_ai_disclosure_matrix/1.0",
        "format": "image/png",
        "title": signed.name,
        "assertions": assertions,
    }
    sign_file(pixels, signed, manifest, signer, parent)


def summarize(
    rows: list[dict[str, Any]],
    *,
    cases: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_rows = len(cases) * len(conditions)
    if len(rows) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} rows, observed {len(rows)}")
    unique = {(row["base_case_id"], row["condition"]) for row in rows}
    if len(unique) != expected_rows:
        raise RuntimeError("duplicate or missing case-condition rows")
    retained = {item["id"] for item in conditions if item["topology"] != "cut-chain"}
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[row["base_case_id"]].append(row)
    evidence_invariant = sum(
        len({row["evidence"] for row in values if row["condition"] in retained}) == 1
        and len([row for row in values if row["condition"] in retained]) == len(retained)
        for values in by_case.values()
    )
    summary = {
        "schema": "protocol-v2-ai-disclosure-matrix-summary-1",
        "case_count": len(cases),
        "condition_count": len(conditions),
        "row_count": len(rows),
        "manifest_valid": sum(row["manifest_valid"] for row in rows),
        "pixels_unchanged": sum(row["pixels_unchanged"] for row in rows),
        "expected_state_matches": sum(row["expected_state_match"] for row in rows),
        "evidence_invariant_cases": evidence_invariant,
        "gpu_inference_calls": 0,
        "semantics_by_condition": {},
        "policy_verdicts_by_condition": {},
    }
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition["id"]]
        summary["semantics_by_condition"][condition["id"]] = dict(
            Counter(row["semantics"] for row in selected)
        )
        summary["policy_verdicts_by_condition"][condition["id"]] = dict(
            Counter(row["policy_verdict"] for row in selected)
        )
    checks = {
        "all_manifests_valid": summary["manifest_valid"] == expected_rows,
        "all_pixels_unchanged": summary["pixels_unchanged"] == expected_rows,
        "all_states_match": summary["expected_state_matches"] == expected_rows,
        "evidence_invariant": evidence_invariant == len(cases),
        "no_gpu_inference": summary["gpu_inference_calls"] == 0,
    }
    summary["acceptance"] = checks
    summary["accepted"] = all(checks.values())
    if not summary["accepted"]:
        raise RuntimeError(f"AI disclosure matrix acceptance failed: {checks}")
    return summary


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiments/provenance_ai_disclosure_matrix.json",
    )
    parser.add_argument("--e2e-root", type=Path, default=ROOT)
    parser.add_argument(
        "--base-matrix",
        type=Path,
        default=ROOT / "results/source_claims/manifest_matrix",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cert", type=Path, default=ROOT / "private/certificates/ec_chain.pem")
    parser.add_argument("--key", type=Path, default=ROOT / "private/certificates/ec_key.pem")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_json(args.config.resolve(strict=True))
    conditions = list(config["conditions"])
    if len(conditions) != int(config["expected_condition_count"]):
        raise RuntimeError("condition count differs from the frozen design")
    e2e_root = args.e2e_root.resolve(strict=True)
    base_matrix = args.base_matrix.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_cases = load_json(base_matrix / "selected_cases.json")
    cases = select_cases(all_cases, config, args.mode)
    selection_path = output / "selected_cases.json"
    if selection_path.exists() and load_json(selection_path) != cases:
        raise RuntimeError("selected cases changed during resume")
    if not selection_path.exists():
        atomic_json(selection_path, cases)

    base_condition = config["base_matrix_condition"]
    base_rows = {
        row["base_case_id"]: row
        for row in load_jsonl(base_matrix / "rows.jsonl")
        if row["condition"] == base_condition
    }
    missing = [case["case_id"] for case in cases if case["case_id"] not in base_rows]
    if missing:
        raise RuntimeError(f"frozen evidence rows missing: {missing[:5]}")

    from provenance_sign_helpers import create_signer

    signer = create_signer(args.cert.resolve(strict=True), args.key.resolve(strict=True))
    prepare_parents(
        cases,
        conditions,
        base_matrix=base_matrix,
        e2e_root=e2e_root,
        output=output,
        signer=signer,
        resume=args.resume,
    )

    rows_path = output / "rows.jsonl"
    existing = load_jsonl(rows_path) if rows_path.exists() else []
    if existing and not args.resume:
        raise FileExistsError(f"refusing to append to {rows_path}; pass --resume")
    completed = {(row["base_case_id"], row["condition"]) for row in existing}
    for case in cases:
        case_id = case["case_id"]
        pixels = (base_matrix / "pixels" / f"{case_id}.png").resolve(strict=True)
        source_pixels = decoded_rgb_sha256(pixels)
        for condition in conditions:
            pair = (case_id, condition["id"])
            if pair in completed:
                continue
            signed = output / "signed" / condition["id"] / f"{case_id}.png"
            parent = None
            if condition["topology"] != "cut-chain":
                parent = parent_path(output, case["image"], condition)
            sign_child(
                case=case,
                condition=condition,
                pixels=pixels,
                signed=signed,
                parent=parent,
                signer=signer,
            )
            inspection = inspect_asset(signed)
            evidence = (
                "no-reference"
                if condition["topology"] == "cut-chain"
                else base_rows[case_id]["evidence"]
            )
            verdict = policy_verdict(
                lineage=inspection["lineage_state"],
                evidence=evidence,
                semantics=inspection["chain_semantics"],
            )
            state_match = (
                inspection["manifest_valid"]
                and inspection["lineage_state"] == condition["expected_lineage"]
                and inspection["chain_semantics"] == condition["expected_semantics"]
                and (
                    condition["topology"] == "cut-chain"
                    or inspection["reference_source"] == "signed-ancestor"
                )
            )
            row = {
                "base_case_id": case_id,
                "dataset": case["dataset"],
                "dataset_index": case["dataset_index"],
                "image": case["image"],
                "condition": condition["id"],
                "manifest_valid": inspection["manifest_valid"],
                "manifest_sha256": sha256_file(signed),
                "pixels_unchanged": decoded_rgb_sha256(signed) == source_pixels,
                "lineage": inspection["lineage_state"],
                "reference": inspection["reference_source"],
                "semantics": inspection["chain_semantics"],
                "evidence": evidence,
                "policy_verdict": verdict,
                "expected_state_match": state_match,
                "base_manifest_sha256": base_rows[case_id]["manifest_sha256"],
                "gpu_inference_calls": 0,
            }
            if not state_match or not row["pixels_unchanged"]:
                raise RuntimeError(f"unexpected state for {case_id}/{condition['id']}: {row}")
            append_jsonl(rows_path, row)
            completed.add(pair)
            if len(completed) % 50 == 0:
                print(f"audited {len(completed)}/{len(cases) * len(conditions)}", flush=True)

    rows = load_jsonl(rows_path)
    summary = summarize(rows, cases=cases, conditions=conditions)
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "c2pa": package_version("c2pa-python"),
            "cryptography": package_version("cryptography"),
            "pillow": package_version("Pillow"),
            "base_matrix": str(base_matrix),
            "gpu_inference_allowed": False,
            "gpu_inference_calls": 0,
        },
    )
    report = [
        "# C2PA 2.4 AI Disclosure protocol-v2 matrix",
        "",
        f"Mode: {args.mode}; cases: {summary['case_count']}; conditions: "
        f"{summary['condition_count']}; rows: {summary['row_count']}.",
        f"Valid manifests: {summary['manifest_valid']}/{summary['row_count']}; "
        f"decoded pixels unchanged: {summary['pixels_unchanged']}/{summary['row_count']}.",
        f"Expected lineage/disclosure states: {summary['expected_state_matches']}/"
        f"{summary['row_count']}.",
        f"Evidence invariant across chain-retained conditions: "
        f"{summary['evidence_invariant_cases']}/{summary['case_count']} cases.",
        "GPU inference calls: 0.",
        "",
        "The c2pa.ai-disclosure assertion complements digitalSourceType. The verifier scans "
        "the validated parentOf closure; the assertion changes disclosure-conditioned policy, "
        "not the frozen pixel-evidence state.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
