"""Independently audit v54 expanded crop-grid pixel and detector caches."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from expanded_crop_grid import evidence_state, raw_rgb_sha256
from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from select_thresholds import mapped_mask, regional_probability, unpack_bitmap


DEFAULT_CONFIG = ROOT / "configs/experiments/expanded_grid.json"
DEFAULT_INPUT = ROOT / "artifacts/edited_images/crop_grid"


def load_rows(manifest: Path, limit_per_generator: int | None) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "locked_test"]
    rows.sort(key=lambda row: int(row["global_index"]))
    if limit_per_generator is not None:
        selected: list[dict[str, str]] = []
        for generator in ("sdxl", "pixart_alpha"):
            selected.extend([row for row in rows if row["generator"] == generator][:limit_per_generator])
        rows = sorted(selected, key=lambda row: int(row["global_index"]))
    return rows


def close(a: float, b: float, tolerance: float = 2e-7) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-per-generator", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    base_path = (ROOT / config["base_config"]).resolve()
    threshold_path = (ROOT / config["threshold_artifact"]).resolve()
    if sha256_file(base_path) != config["base_config_sha256"]:
        raise RuntimeError("base config hash mismatch")
    if sha256_file(threshold_path) != config["threshold_artifact_sha256"]:
        raise RuntimeError("threshold artifact hash mismatch")
    base = read_json(base_path)
    manifest = (ROOT / base["inputs"]["source_manifest"]).resolve()
    rows = load_rows(manifest, args.limit_per_generator)
    input_root = args.input_root.resolve()
    output_path = args.output.resolve() if args.output else input_root / "audit.json"

    match_threshold = int(config["fixed_payload_match_bits"])
    retention_floor = float(config["retention_floor"])
    probability_threshold = float(config["regional_probability_threshold"])
    state_counts: Counter[str] = Counter()
    generator_counts: Counter[str] = Counter()
    cache_hashes: list[str] = []
    max_probability_error = 0.0
    max_retention_error = 0.0
    cases_checked = 0

    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        generator_dir = input_root / generator
        metadata_path = generator_dir / f"{source_id}.json"
        cache_path = generator_dir / f"{source_id}.npz"
        metadata = read_json(metadata_path)
        if metadata["source_id"] != source_id or metadata["generator"] != generator:
            raise RuntimeError(f"source identity mismatch: {source_id}")
        if metadata["config_sha256"] != sha256_file(config_path):
            raise RuntimeError(f"config link mismatch: {source_id}")
        if metadata["cache_sha256"] != sha256_file(cache_path):
            raise RuntimeError(f"cache hash mismatch: {source_id}")

        wam_dir = (ROOT / base["inputs"]["regional_wam_dir"] / generator).resolve()
        wam_path = wam_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        if metadata["regional_wam_sha256"] != sha256_file(wam_path):
            raise RuntimeError(f"WAM hash mismatch: {source_id}")
        bitmap = unpack_bitmap(wam_meta["bitmap64"])
        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)
        with Image.open(wam_path) as handle:
            watermarked = handle.convert("RGB").copy()
        width, height = watermarked.size

        with np.load(cache_path) as cached:
            case_ids = cached["case_ids"].astype(str).tolist()
            decoded = cached["decoded_bits"].astype(np.uint8)
            spatial = cached["spatial_probability"].astype(np.float32)
        cases: list[dict[str, Any]] = metadata["cases"]
        if len(cases) != 63 or decoded.shape != (63, 32) or spatial.shape[0] != 63:
            raise RuntimeError(f"invalid source cache shape: {source_id}")
        if case_ids != [case["case_id"] for case in cases]:
            raise RuntimeError(f"case ordering mismatch: {source_id}")

        for index, case in enumerate(cases):
            box = tuple(map(int, case["crop_box_xyxy"]))
            attacked = watermarked.crop(box).resize((width, height), Image.Resampling.LANCZOS)
            if raw_rgb_sha256(attacked) != case["pixel_rgb_sha256"]:
                raise RuntimeError(f"pixel reconstruction mismatch: {source_id}/{case['case_id']}")
            x0, y0, x1, y1 = box
            actual_removed = 1.0 - ((x1 - x0) * (y1 - y0) / (width * height))
            if not close(actual_removed, case["removed_area_actual"], 1e-12):
                raise RuntimeError(f"removed-area mismatch: {source_id}/{case['case_id']}")

            matched_bits = int((decoded[index] == reference).sum())
            if matched_bits != int(case["matched_bits"]):
                raise RuntimeError(f"bit-count mismatch: {source_id}/{case['case_id']}")
            mapped, retention = mapped_mask(bitmap, list(box))
            probability = regional_probability(spatial[index], mapped)
            max_retention_error = max(max_retention_error, abs(retention - float(case["retention_bitmap64"])))
            max_probability_error = max(
                max_probability_error,
                abs(probability - float(case["regional_probability"])),
            )
            state = evidence_state(
                bool(metadata["source_qualified"]),
                matched_bits,
                retention,
                probability,
                match_threshold,
                retention_floor,
                probability_threshold,
            )
            if state != case["evidence_state"]:
                raise RuntimeError(f"evidence-state mismatch: {source_id}/{case['case_id']}")
            if bool(case["reviewed"]) != (state in {"REGION-REMOVED", "SIGNAL-SUPPRESSED"}):
                raise RuntimeError(f"review-label mismatch: {source_id}/{case['case_id']}")
            state_counts[state] += 1
            cases_checked += 1

        generator_counts[generator] += 1
        cache_hashes.append(metadata["cache_sha256"])

    if max_retention_error > 1e-12 or max_probability_error > 2e-7:
        raise RuntimeError(
            f"numeric reproduction exceeded tolerance: retention={max_retention_error} "
            f"probability={max_probability_error}"
        )
    payload = {
        "status": "pass",
        "analysis_status": config["analysis_status"],
        "sources_checked": len(rows),
        "cases_checked": cases_checked,
        "generator_counts": dict(sorted(generator_counts.items())),
        "evidence_state_counts": dict(sorted(state_counts.items())),
        "max_abs_retention_error": max_retention_error,
        "max_abs_regional_probability_error": max_probability_error,
        "unique_source_cache_hashes": len(set(cache_hashes)),
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest),
        "threshold_artifact_sha256": config["threshold_artifact_sha256"],
    }
    atomic_write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
