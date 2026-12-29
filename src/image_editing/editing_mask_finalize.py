#!/usr/bin/env python3
"""Validate and merge v49 Stage 3 non-exact-mask pixel shards."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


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


def median(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return statistics.median(finite) if finite else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--expected-sources", type=int, default=200)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    registry_path = args.registry.resolve(strict=True)
    registry = load_json(registry_path)
    if len(registry) != args.expected_sources:
        raise RuntimeError(
            f"expected {args.expected_sources} registry rows, found {len(registry)}"
        )
    if any((experiment / name).exists() for name in ("rows.jsonl", "rows.csv", "pixel_summary.json")):
        raise FileExistsError("refusing to overwrite finalized pixel artifacts")

    part_paths = sorted(experiment.glob("rows.part-*.jsonl"))
    summary_paths = sorted(experiment.glob("summary.part-*.json"))
    if len(part_paths) != args.num_shards or len(summary_paths) != args.num_shards:
        raise RuntimeError(f"expected {args.num_shards} completed shards")
    shard_summaries = [load_json(path) for path in summary_paths]
    if (
        sum(summary["cases"] for summary in shard_summaries) != len(registry) * 21
        or sum(summary["sources"] for summary in shard_summaries) != len(registry)
    ):
        raise RuntimeError("incomplete shard summaries")
    if len({summary["registry_sha256"] for summary in shard_summaries}) != 1:
        raise RuntimeError("shards used different source registries")
    if shard_summaries[0]["registry_sha256"] != sha256_file(registry_path):
        raise RuntimeError("registry hash differs from shard provenance")

    rows = [row for path in part_paths for row in load_jsonl(path)]
    expected_records = len(registry) * 21
    if len(rows) != expected_records or len({row["case_id"] for row in rows}) != expected_records:
        raise RuntimeError(f"expected {expected_records} unique pixel variants")
    source_counts = Counter(int(row["source_index"]) for row in rows)
    condition_counts = Counter(row["condition"] for row in rows)
    if set(source_counts.values()) != {21} or len(source_counts) != len(registry):
        raise RuntimeError("each source must have 21 conditions")
    if set(condition_counts.values()) != {len(registry)} or len(condition_counts) != 21:
        raise RuntimeError(f"each condition must have {len(registry)} sources")

    old_meta = load_json(ROOT / "results/inpainting/original_exact/inpaint_meta.json")
    old_by_index = {int(row["source_index"]): row for row in old_meta["images"]}
    exact_matches = 0
    empty_masks = 0
    for row in rows:
        path = experiment / row["output_relpath"]
        if not path.is_file() or sha256_file(path) != row["output_sha256"]:
            raise RuntimeError(f"pixel artifact changed: {row['case_id']}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (row["width"], row["height"]):
                raise RuntimeError(f"unexpected PNG properties: {row['case_id']}")
        if row["outside_edit_mask_diff_max"] != 0:
            raise RuntimeError(f"outside edit mask changed: {row['case_id']}")
        if not (0 <= row["signed_region_coverage"] <= 1 and 0 <= row["mask_iou"] <= 1):
            raise RuntimeError(f"invalid mask overlap metric: {row['case_id']}")
        empty_masks += not row["inference_executed"]
        if row["condition"] == "exact":
            old = old_by_index[int(row["source_index"])]
            old_path = ROOT / "results/inpainting/original_exact/inpainted_unsigned" / old["unsigned_inpainted"]
            if sha256_file(path) != old["output_sha256"] or sha256_file(old_path) != old["output_sha256"]:
                raise RuntimeError(f"fresh exact output differs from frozen output: {row['case_id']}")
            exact_matches += 1

    ordered = sorted(rows, key=lambda row: (int(row["source_index"]), row["condition"]))
    with (experiment / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    csv_rows = []
    for row in ordered:
        flat = dict(row)
        flat["parameters"] = json.dumps(row["parameters"], sort_keys=True)
        csv_rows.append(flat)
    with (experiment / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    aggregates = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    for condition, subset in sorted(grouped.items()):
        aggregates.append({
            "condition": condition,
            "family": subset[0]["parameters"]["family"],
            "n": len(subset),
            "empty_edit_masks": sum(not row["inference_executed"] for row in subset),
            "coverage_min": min(row["signed_region_coverage"] for row in subset),
            "coverage_median": median([row["signed_region_coverage"] for row in subset]),
            "coverage_max": max(row["signed_region_coverage"] for row in subset),
            "iou_median": median([row["mask_iou"] for row in subset]),
            "psnr_db_median": median([row["psnr_db"] for row in subset]),
            "ssim_median": median([row["ssim"] for row in subset]),
            "lama_latency_seconds_median": median([
                row["lama_latency_seconds"] if row["inference_executed"] else None
                for row in subset
            ]),
        })
    summary = {
        "schema": "v49-stage3-mask-full-pixels-final-1",
        "sources": len(source_counts),
        "conditions": len(condition_counts),
        "cases": len(rows),
        "inference_calls": sum(summary["inference_calls"] for summary in shard_summaries),
        "empty_edit_masks": empty_masks,
        "outside_edit_mask_invariant": sum(row["outside_edit_mask_diff_max"] == 0 for row in rows),
        "exact_fresh_matches_frozen": exact_matches,
        "registry_sha256": sha256_file(registry_path),
        "rows_jsonl_sha256": sha256_file(experiment / "rows.jsonl"),
        "rows_csv_sha256": sha256_file(experiment / "rows.csv"),
        "shards": shard_summaries,
        "aggregates": aggregates,
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_json(experiment / "pixel_summary.json", summary)
    atomic_json(experiment / "pixel_artifact_hashes.json", {
        path.name: sha256_file(path)
        for path in (experiment / "rows.jsonl", experiment / "rows.csv", experiment / "pixel_summary.json")
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
