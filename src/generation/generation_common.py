"""Shared, fail-closed helpers for the v54 holdout generation scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/datasets.json"
DEFAULT_MANIFEST = ROOT / "datasets/prompts/extension_manifest.csv"


from src.shared_io import sha256_file


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_manifest(path: Path, generator: str, split: str) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if row["generator"] == generator and (split == "all" or row["split"] == split)
    ]
    if not selected:
        raise ValueError(f"no manifest rows for generator={generator!r}, split={split!r}")
    source_ids = [row["source_id"] for row in selected]
    prompt_hashes = [row["prompt_canonical_sha256"] for row in selected]
    seeds = [row["generation_seed"] for row in selected]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("duplicate source_id in selected manifest rows")
    if len(prompt_hashes) != len(set(prompt_hashes)):
        raise ValueError("duplicate prompt hash in selected manifest rows")
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate generation seed in selected manifest rows")
    return selected


def freeze_run_spec(output_dir: Path, spec: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Only experimental invariants define compatibility. Batch assignment is transient.
    schedule = {"selected_rows","selected_sources","num_shards","shard_index","limit","selected_cases"}
    if spec.get("stage") in {"sdxl_generation","pixart_generation","pixart_prompt_encoding","sam_segmentation","regional_wam_embedding","regional_wam_embed"}:
        schedule.add("split")
    spec = {k:v for k,v in spec.items() if k not in schedule}
    path = output_dir / "_run_spec.json"
    lock_path = output_dir / "_run_spec.lock"
    deadline = time.monotonic() + 60.0
    while True:
        if path.exists():
            previous = read_json(path)
            if previous != spec:
                raise RuntimeError(f"run specification mismatch in {path}")
            return
        try:
            descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for run-spec lock: {lock_path}")
            time.sleep(0.1)
            continue
        try:
            os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
            os.close(descriptor)
            descriptor = -1
            ignored = {path.name, lock_path.name, path.name + ".tmp"}
            unexpected = [item for item in output_dir.iterdir() if item.name not in ignored]
            if unexpected:
                raise RuntimeError(
                    f"refusing non-empty output directory without a run spec: {output_dir}"
                )
            atomic_write_json(path, spec)
            return
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            lock_path.unlink(missing_ok=True)


def validate_png(path: Path, width: int, height: int) -> None:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"not a PNG: {path}")
        if image.size != (width, height):
            raise ValueError(f"unexpected dimensions for {path}: {image.size}")


def resumable_png_complete(
    image_path: Path,
    metadata_path: Path,
    expected: dict[str, Any],
    width: int,
    height: int,
) -> bool:
    if not image_path.exists() and not metadata_path.exists():
        return False
    if not image_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial output pair: {image_path} / {metadata_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"metadata mismatch for {image_path.name}: {key}")
    validate_png(image_path, width, height)
    if metadata.get("image_sha256") != sha256_file(image_path):
        raise RuntimeError(f"image hash mismatch: {image_path}")
    return True


def save_png_atomic(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)
