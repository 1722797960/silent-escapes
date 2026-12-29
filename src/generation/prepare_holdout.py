"""Freeze the source-disjoint v54 calibration and locked-test prompt cohorts.

This script performs selection only. It does not generate images or inspect any
watermark/detector outcome. Prompt strings are unique across generators and
splits and are excluded against the two archived lists (497 entries).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable




ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/datasets.json"
DEFAULT_OUTPUT = ROOT / "audit/dataset_validation/reconstructed_inputs"


def canonical_prompt(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


from src.shared_io import sha256_file


def load_excluded_prompts(paths: Iterable[Path]) -> tuple[set[str], dict[str, str]]:
    excluded: set[str] = set()
    hashes: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[str(path.relative_to(ROOT))] = sha256_file(path)
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                excluded.add(canonical_prompt(row["prompt"]))
    return excluded, hashes


def build_candidate_buckets(dataset: Any, excluded: set[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for dataset_index, row in enumerate(dataset):
        prompt = re.sub(r"\s+", " ", str(row["Prompt"])).strip()
        canonical = canonical_prompt(prompt)
        if canonical in excluded or canonical in seen:
            continue
        seen.add(canonical)
        category = str(row["Category"])
        challenge = str(row["Challenge"])
        buckets[(category, challenge)].append(
            {
                "dataset_index": dataset_index,
                "prompt": prompt,
                "prompt_canonical_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "category": category,
                "challenge": challenge,
            }
        )
    return buckets


def take_stratified(
    buckets: dict[tuple[str, str], list[dict[str, Any]]],
    count: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    strata = sorted(buckets)
    while len(selected) < count:
        progressed = False
        for key in strata:
            if buckets[key]:
                selected.append(buckets[key].pop())
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise RuntimeError(f"candidate pool exhausted at {len(selected)}/{count}")
    return selected


def write_group_tsv(output_dir: Path, generator: str, split: str, rows: list[dict[str, Any]]) -> None:
    path = output_dir / f"{generator}_{split}.tsv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_id",
                "generator",
                "split",
                "generator_index",
                "global_index",
                "dataset_index",
                "generation_seed",
                "prompt",
                "category",
                "challenge",
                "prompt_canonical_sha256",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty frozen directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    excluded_paths = [(ROOT / item).resolve() for item in config["exclude_prompt_tables"]]
    excluded, excluded_hashes = load_excluded_prompts(excluded_paths)

    if config["prompt_source"] != "nateraw/parti-prompts":
        raise ValueError("unexpected prompt source")
    with (ROOT / "datasets/prompts/parti_prompts/source.tsv").open(encoding="utf-8-sig",newline="") as handle:
        dataset = list(csv.DictReader(handle,delimiter="\t"))
    buckets = build_candidate_buckets(dataset, excluded)
    rng = random.Random(int(config["prompt_sampling_seed"]))
    for rows in buckets.values():
        rng.shuffle(rows)

    assignments = [
        ("sdxl", "calibration", int(config["cohorts"]["sdxl"]["calibration"])),
        ("sdxl", "locked_test", int(config["cohorts"]["sdxl"]["locked_test"])),
        ("pixart_alpha", "calibration", int(config["cohorts"]["pixart_alpha"]["calibration"])),
        ("pixart_alpha", "locked_test", int(config["cohorts"]["pixart_alpha"]["locked_test"])),
    ]

    all_rows: list[dict[str, Any]] = []
    next_global = 0
    per_generator_index = Counter()
    for generator, split, count in assignments:
        group = take_stratified(buckets, count)
        rendered: list[dict[str, Any]] = []
        for row in group:
            generator_index = per_generator_index[generator]
            per_generator_index[generator] += 1
            rendered_row = {
                "source_id": f"v54_{generator}_{generator_index:04d}",
                "generator": generator,
                "split": split,
                "generator_index": generator_index,
                "global_index": next_global,
                "dataset_index": row["dataset_index"],
                "generation_seed": int(config["generation_seed_base"]) + next_global,
                "prompt": row["prompt"],
                "category": row["category"],
                "challenge": row["challenge"],
                "prompt_canonical_sha256": row["prompt_canonical_sha256"],
            }
            next_global += 1
            rendered.append(rendered_row)
            all_rows.append(rendered_row)
        write_group_tsv(output_dir, generator, split, rendered)

    prompt_hashes = [row["prompt_canonical_sha256"] for row in all_rows]
    if len(prompt_hashes) != len(set(prompt_hashes)):
        raise AssertionError("prompt overlap across generator or split")
    if any(canonical_prompt(row["prompt"]) in excluded for row in all_rows):
        raise AssertionError("selected prompt overlaps earlier corpus")

    manifest_path = output_dir / "cohort_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    distribution = Counter(
        (row["generator"], row["split"], row["category"], row["challenge"])
        for row in all_rows
    )
    summary = {
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256_file(config_path),
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "dataset_rows": len(dataset),
        "excluded_unique_prompts": len(excluded),
        "candidate_unique_prompts": sum(len(rows) for rows in buckets.values()) + len(all_rows),
        "selected_prompts": len(all_rows),
        "prompt_overlap_count": 0,
        "excluded_table_sha256": excluded_hashes,
        "counts": {
            f"{generator}/{split}": sum(
                row["generator"] == generator and row["split"] == split for row in all_rows
            )
            for generator, split, _ in assignments
        },
        "stratum_counts": {
            "|".join(key): value for key, value in sorted(distribution.items())
        },
    }
    summary_path = output_dir / "selection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file()
    }
    (output_dir / "SHA256SUMS.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
