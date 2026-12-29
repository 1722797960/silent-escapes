"""Freeze the 600-source registry for the pooled v54 spatial-support rerun."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from generation_common import ROOT, atomic_write_json, read_json, sha256_file


DEFAULT_OUTPUT = ROOT / "datasets/metadata/spatial_support_registry.json"
OLD_ROWS = ROOT / "results/spatial_support/energy_control/original/embed_rows.jsonl"
OLD_META = ROOT / "results/centered_cropping/sdxl_signed/embed_meta.json"
V54_CONFIG = ROOT / "configs/verification.json"


from src.shared_io import load_jsonl


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def rgb_sha256(path: Path) -> str:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(array.tobytes()).hexdigest()


def add_hashes(record: dict[str, Any]) -> dict[str, Any]:
    source = ROOT / record["source_relpath"]
    mask = ROOT / record["mask_relpath"]
    subject = ROOT / record["subject_relpath"]
    for path in (source, mask, subject):
        if not path.is_file():
            raise FileNotFoundError(path)
    with Image.open(source) as image:
        source_size = image.convert("RGB").size
    with Image.open(subject) as image:
        subject_size = image.convert("RGB").size
    with Image.open(mask) as image:
        mask_size = image.convert("L").size
        mask_array = np.asarray(image.convert("L"), dtype=np.uint8) > 127
    if source_size != (1024, 1024) or subject_size != source_size or mask_size != source_size:
        raise RuntimeError(f"geometry mismatch: {record['source_id']}")
    if not mask_array.any():
        raise RuntimeError(f"empty mask: {record['source_id']}")
    payload = [int(bit) for bit in record["payload_bits"]]
    if len(payload) != 32 or any(bit not in (0, 1) for bit in payload):
        raise RuntimeError(f"invalid payload: {record['source_id']}")
    return {
        **record,
        "payload_bits": payload,
        "source_file_sha256": sha256_file(source),
        "source_rgb_sha256": rgb_sha256(source),
        "mask_file_sha256": sha256_file(mask),
        "subject_file_sha256": sha256_file(subject),
        "subject_rgb_sha256": rgb_sha256(subject),
        "mask_pixels": int(mask_array.sum()),
        "mask_coverage": float(mask_array.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    old_rows = load_jsonl(OLD_ROWS)
    old_meta_rows = read_json(OLD_META)["images"]
    old_meta = {int(row["index"]): row for row in old_meta_rows}
    if len(old_rows) != 200 or len(old_meta) != 200:
        raise RuntimeError("expected 200 original benchmark sources")
    records: list[dict[str, Any]] = []
    for row in sorted(old_rows, key=lambda value: int(value["image_index"])):
        index = int(row["image_index"])
        entry = old_meta[index]
        if row["input_image"] != entry["input_image"] or row["message_bits"] != entry["message_bits"]:
            raise RuntimeError(f"old metadata disagreement: {index}")
        subject = ROOT / read_json(ROOT / "datasets/metadata/original_subjects.json")[str(index)]
        if rgb_sha256(subject) != row["subject_existing_rgb_sha256"]:
            raise RuntimeError(f"old subject RGB hash mismatch: {index}")
        records.append(add_hashes({
            "source_id": f"original_sdxl_{index:04d}",
            "cohort": "original_benchmark",
            "generator": "sdxl",
            "split": "original_evaluation",
            "source_relpath": relative(ROOT / "datasets/images/sdxl" / entry["input_image"]),
            "mask_relpath": relative(ROOT / "datasets/masks/sdxl" / f"{Path(entry['input_image']).stem}_mask.png"),
            "subject_relpath": relative(subject),
            "payload_bits": entry["message_bits"],
            "legacy_image_index": index,
        }))

    v54 = read_json(V54_CONFIG)
    manifest_path = ROOT / v54["inputs"]["source_manifest"]
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        manifest = [row for row in csv.DictReader(handle) if row["split"] == "locked_test"]
    manifest.sort(key=lambda row: int(row["global_index"]))
    if len(manifest) != 400:
        raise RuntimeError("expected 400 v54 locked-test sources")
    for row in manifest:
        source_id = row["source_id"]
        generator = row["generator"]
        subject_dir = ROOT / v54["inputs"]["regional_wam_dir"] / generator
        subject_meta = read_json(subject_dir / f"{source_id}.json")
        records.append(add_hashes({
            "source_id": source_id,
            "cohort": "prompt_disjoint_extension",
            "generator": generator,
            "split": "locked_test",
            "source_relpath": relative(ROOT / v54["inputs"]["source_dirs"][generator] / f"{source_id}.png"),
            "mask_relpath": relative(ROOT / v54["inputs"]["mask_dir"] / generator / f"{source_id}.png"),
            "subject_relpath": relative(subject_dir / f"{source_id}.png"),
            "payload_bits": subject_meta["payload_bits"],
            "legacy_image_index": None,
        }))

    ids = [row["source_id"] for row in records]
    source_hashes = [row["source_rgb_sha256"] for row in records]
    if len(records) != 600 or len(set(ids)) != 600:
        raise RuntimeError("registry does not contain 600 unique source IDs")
    if len(set(source_hashes)) != 600:
        duplicates = [value for value, count in Counter(source_hashes).items() if count > 1]
        raise RuntimeError(f"duplicate decoded source pixels across cohorts: {duplicates[:3]}")
    cohort_counts = Counter(row["cohort"] for row in records)
    generator_counts = Counter(row["generator"] for row in records)
    split_counts = Counter(row["split"] for row in records)
    payload = {
        "schema": "v54-spatial-support-registry-1",
        "analysis_status": "post-hoc breadth extension; original and prompt-disjoint sources rerun under one control construction",
        "calibration_sources_excluded": 200,
        "source_count": len(records),
        "cohort_counts": dict(sorted(cohort_counts.items())),
        "generator_counts": dict(sorted(generator_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "old_embed_rows_sha256": sha256_file(OLD_ROWS),
        "old_embed_meta_sha256": sha256_file(OLD_META),
        "v54_config_sha256": sha256_file(V54_CONFIG),
        "v54_manifest_sha256": sha256_file(manifest_path),
        "builder_script_sha256": sha256_file(Path(__file__)),
        "sources": records,
    }
    atomic_write_json(args.output.resolve(), payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "sources"}, indent=2))
    print(f"registry_sha256={sha256_file(args.output.resolve())}")


if __name__ == "__main__":
    main()
