#!/usr/bin/env python3
"""Sign Stage 3 affine pixels with a namespaced, truthful declaration."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_sign_helpers import sign_file
from editing_sign import create_signer


from src.shared_io import load_json


from src.shared_io import load_jsonl


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def affine_declaration(row: dict[str, Any]) -> dict[str, str]:
    return {
        "schema_version": "1",
        "coordinate_system": "source-pixel-center",
        "source_size_px": f"{row['width']},{row['height']}",
        "output_size_px": f"{row['width']},{row['height']}",
        "forward_matrix_csv": ",".join(f"{float(value):.12g}" for value in row["forward_matrix"]),
        "resample_filter": "BICUBIC",
        "fill_rgb": "0,0,0",
    }


def child_manifest(row: dict[str, Any], title: str) -> dict[str, Any]:
    actions = [
        {
            "action": "c2pa.opened",
            "softwareAgent": "ProtocolV2AffineEditor/1.0",
            "parameters": {"ingredientIds": ["parent-source"]},
        },
        {
            "action": "c2pa.edited",
            "softwareAgent": "ProtocolV2AffineEditor/1.0",
            "parameters": {"com.example.affine_transform": affine_declaration(row)},
        },
    ]
    return {
        "claim_generator": "v49_stage3_affine_full/child",
        "format": "image/png",
        "title": title,
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": actions}}],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--parent-experiment", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    parent_experiment = args.parent_experiment.resolve(strict=True)
    parents = {
        int(row["source_index"]): row
        for row in load_json(parent_experiment / "parents/index.json")["rows"]
    }
    rows = load_jsonl(experiment / "rows.jsonl")
    selected = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_id]
    part = experiment / "sign" / f"rows.part-{args.shard_id:02d}.jsonl"
    if part.exists():
        raise FileExistsError(part)
    signer = create_signer(args.cert.resolve(strict=True), args.key.resolve(strict=True))
    for ordinal, row in enumerate(selected, start=1):
        source = experiment / row["output_relpath"]
        destination = experiment / "signed" / f"{row['case_id']}.png"
        parent_row = parents[int(row["source_index"])]
        parent = parent_experiment / parent_row["parent_relpath"]
        started = time.perf_counter()
        sign_file(source, destination, child_manifest(row, destination.name), signer, parent)
        pixel_key = decoded_rgb_key(source)[0]
        if decoded_rgb_key(destination)[0] != pixel_key or pixel_key != row["pixel_key"]:
            raise RuntimeError(f"signing changed pixels: {row['case_id']}")
        append_jsonl(
            part,
            {
                "case_id": row["case_id"],
                "source_index": row["source_index"],
                "condition": row["condition"],
                "signed_relpath": str(destination.relative_to(experiment)),
                "parent_relpath": str(parent),
                "pixel_key": pixel_key,
                "signed_sha256": sha256_file(destination),
                "declaration": affine_declaration(row),
                "sign_latency_seconds": time.perf_counter() - started,
            },
        )
        if ordinal % 20 == 0 or ordinal == len(selected):
            print(f"affine sign shard {args.shard_id}: {ordinal}/{len(selected)}", flush=True)


if __name__ == "__main__":
    main()
