"""Round-trip the C2PA 2.4 AI Disclosure assertion with c2pa-python.

This is a CPU-only schema spike.  It signs one existing PNG twice with
identical ``c2pa.created`` semantics, varying only whether the manifest carries
``c2pa.ai-disclosure``.  The acceptance gate requires valid signatures,
byte-identical decoded RGB pixels, and exact recovery of the disclosure payload
from the SDK's detailed manifest view.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import c2pa

from provenance_common import AI_DISCLOSURE_LABEL
from provenance_sign_helpers import create_signer, created_action, sign_file
from read_actions import decoded_rgb_sha256


AI_DISCLOSURE_PAYLOAD: dict[str, Any] = {
    "modelType": "c2pa.types.model.huggingface.diffusers",
    "modelName": "Stable Diffusion XL",
    "modelIdentifier": "stabilityai/stable-diffusion-xl-base-1.0",
    "contentProfile": {"humanOversightLevel": "prompt_guided"},
    "scientificDomain": "cs.CV",
}


def manifest(*, title: str, include_disclosure: bool) -> dict[str, Any]:
    assertions: list[dict[str, Any]] = [{
        "label": "c2pa.actions.v2",
        "data": {"actions": [created_action("ai", "ProtocolV2DisclosureSpike/1.0")]},
    }]
    if include_disclosure:
        assertions.append({"label": AI_DISCLOSURE_LABEL, "data": AI_DISCLOSURE_PAYLOAD})
    return {
        "claim_generator": "provenance_ai_disclosure_check/1.0",
        "format": "image/png",
        "title": title,
        "assertions": assertions,
    }


def inspect(path: Path) -> dict[str, Any]:
    reader = c2pa.Reader(str(path))
    detailed = json.loads(reader.detailed_json())
    active_label = detailed.get("active_manifest")
    active = detailed.get("manifests", {}).get(active_label, {})
    store = active.get("assertion_store", {})
    return {
        "validation_state": reader.get_validation_state(),
        "active_manifest": active_label,
        "disclosure": store.get(AI_DISCLOSURE_LABEL),
        "assertion_labels": sorted(store),
        "decoded_rgb_sha256": decoded_rgb_sha256(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    signer = create_signer(args.cert.resolve(strict=True), args.key.resolve(strict=True))
    source_pixels = decoded_rgb_sha256(source)

    rows: list[dict[str, Any]] = []
    for condition, include_disclosure in (("with", True), ("without", False)):
        destination = output / f"ai-disclosure-{condition}.png"
        sign_file(
            source,
            destination,
            manifest(title=destination.name, include_disclosure=include_disclosure),
            signer,
        )
        result = inspect(destination)
        expected = AI_DISCLOSURE_PAYLOAD if include_disclosure else None
        row = {
            "condition": condition,
            "asset": str(destination),
            "manifest_valid": result["validation_state"] == "Valid",
            "pixels_unchanged": result["decoded_rgb_sha256"] == source_pixels,
            "payload_round_trip": result["disclosure"] == expected,
            **result,
        }
        rows.append(row)

    checks = {
        "all_manifests_valid": all(row["manifest_valid"] for row in rows),
        "all_pixels_unchanged": all(row["pixels_unchanged"] for row in rows),
        "all_payloads_match": all(row["payload_round_trip"] for row in rows),
    }
    report = {
        "schema": "protocol-v2-ai-disclosure-spike-1",
        "source": str(source),
        "source_decoded_rgb_sha256": source_pixels,
        "rows": rows,
        "checks": checks,
        "accepted": all(checks.values()),
    }
    report_path = output / "summary.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["accepted"]:
        raise SystemExit("AI Disclosure SDK round-trip acceptance failed")


if __name__ == "__main__":
    main()
