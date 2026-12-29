#!/usr/bin/env python3
"""Freeze the complete 200-source SDXL registry for v49 Stage 3.

The registry is derived only from the already frozen embedding metadata and
source masks.  It does not inspect any Stage 2 outcome, so full-evaluation
membership cannot be selected from pilot performance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_json


from src.shared_io import load_jsonl


from src.shared_io import sha256_file


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    metadata_path = root / "results/centered_cropping/sdxl_signed/embed_meta.json"
    matrix_path = root / "results/source_claims/manifest_matrix/rows.jsonl"
    metadata = load_json(metadata_path)["images"]
    if len(metadata) != 200:
        raise RuntimeError(f"expected 200 SDXL metadata rows, found {len(metadata)}")
    indices = [int(row["index"]) for row in metadata]
    if indices != list(range(200)):
        raise RuntimeError("SDXL metadata indices are not the frozen range 0..199")
    exact_inpainting = {
        int(row["dataset_index"]): row
        for row in load_jsonl(matrix_path)
        if row["dataset"] == "lama_inpainting"
        and row["condition"] == "honest-current-ai"
    }
    if set(exact_inpainting) != set(indices):
        raise RuntimeError("exact-inpainting baseline does not cover all 200 sources")

    rows: list[dict[str, Any]] = []
    for ordinal, entry in enumerate(metadata, start=1):
        index = int(entry["index"])
        mask_path = root / "datasets/masks/sdxl" / f"{Path(entry['input_image']).stem}_mask.png"
        signed_source = root / "results/centered_cropping/sdxl_signed/watermarked_signed_ra" / entry["signed_image"]
        unsigned_source = root / "results/centered_cropping/sdxl_signed/watermarked_unsigned" / entry["unsigned_image"]
        for path in (mask_path, signed_source, unsigned_source):
            if not path.is_file():
                raise FileNotFoundError(path)
        bits = "".join(str(value) for value in entry["message_bits"])
        if len(bits) != 32 or set(bits) - {"0", "1"}:
            raise RuntimeError(f"invalid reference bits for source {index}")
        rows.append({
            "full_ordinal": ordinal,
            "source_index": index,
            "input_image": entry["input_image"],
            "signed_source": entry["signed_image"],
            "unsigned_source": entry["unsigned_image"],
            "message_bits": bits,
            "exact_inpainting_match_count": int(exact_inpainting[index]["match_count"]),
            "exact_inpainting_spatial_probability": float(
                exact_inpainting[index]["logit_in_region"]
            ),
            "exact_inpainting_evidence": exact_inpainting[index]["evidence"],
            "source_sha256": sha256_file(signed_source),
            "unsigned_source_sha256": sha256_file(unsigned_source),
            "mask_sha256": sha256_file(mask_path),
        })

    atomic_json(output / "source_registry.json", rows)
    with (output / "source_registry.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema": "v49-stage3-source-registry-1",
        "cohort": "complete-sdxl-200",
        "selection_uses_stage2_outcomes": False,
        "source_count": len(rows),
        "source_indices": indices,
        "operating_point": {
            "message_matches": 24,
            "retention_floor": 0.05,
            "suppression_threshold": 0.50,
        },
        "metadata_sha256": sha256_file(metadata_path),
        "exact_inpainting_matrix_sha256": sha256_file(matrix_path),
        "registry_sha256": sha256_file(output / "source_registry.json"),
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
