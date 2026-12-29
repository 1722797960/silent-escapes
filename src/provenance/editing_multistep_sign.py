#!/usr/bin/env python3
"""Sign full and broken provenance topologies for Stage 3."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_sign_helpers import sign_file
from read_actions import inspect_asset
from editing_sign import create_signer


CROP_KEY = "com.example.crop_transform"
RESIZE_KEY = "com.example.resize_transform"


from src.shared_io import load_json


from src.shared_io import load_jsonl


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def crop_declaration(step: dict[str, Any]) -> dict[str, str]:
    return {
        "schema_version": "1",
        "coordinate_system": "source-pixel-half-open",
        "source_size_px": ",".join(map(str, step["source_size_px"])),
        "crop_box_px": ",".join(map(str, step["crop_box_px"])),
        "output_size_px": ",".join(map(str, step["output_size_px"])),
        "resize_filter": step["resize_filter"],
    }


def resize_declaration(step: dict[str, Any]) -> dict[str, str]:
    return {
        "schema_version": "1",
        "coordinate_system": "source-pixel-half-open",
        "source_size_px": ",".join(map(str, step["source_size_px"])),
        "output_size_px": ",".join(map(str, step["output_size_px"])),
        "resize_filter": step["resize_filter"],
    }


def opened_action() -> dict[str, Any]:
    return {
        "action": "c2pa.opened",
        "softwareAgent": "ProtocolV2MultistepEditor/1.0",
        "parameters": {"ingredientIds": ["parent-source"]},
    }


def edit_action(step: dict[str, Any]) -> dict[str, Any]:
    if step["type"] == "crop":
        return {
            "action": "c2pa.cropped",
            "softwareAgent": "ProtocolV2MultistepEditor/1.0",
            "parameters": {CROP_KEY: crop_declaration(step), "ingredientIds": ["parent-source"]},
        }
    if step["type"] == "resize":
        return {
            "action": "c2pa.resized",
            "softwareAgent": "ProtocolV2MultistepEditor/1.0",
            "parameters": {RESIZE_KEY: resize_declaration(step), "ingredientIds": ["parent-source"]},
        }
    if step["type"] == "inpaint":
        return {"action": "c2pa.edited", "softwareAgent": "ProtocolV2MultistepEditor/1.0"}
    raise ValueError(f"unknown step: {step}")


def lineage_manifest(title: str, step: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_generator": "v49_stage3_multistep/full",
        "format": "image/png",
        "title": title,
        "assertions": [
            {"label": "c2pa.actions.v2", "data": {"actions": [opened_action(), edit_action(step)]}}
        ],
    }


def broken_manifest(title: str) -> dict[str, Any]:
    return {
        "claim_generator": "v49_stage3_multistep/broken",
        "format": "image/png",
        "title": title,
        "assertions": [
            {
                "label": "c2pa.actions.v2",
                "data": {
                    "actions": [
                        {
                            "action": "c2pa.created",
                            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
                            "softwareAgent": "UnlinkedEditor/1.0",
                        },
                        {"action": "c2pa.edited", "softwareAgent": "UnlinkedEditor/1.0"},
                    ]
                },
            }
        ],
    }


def intermediate_manifest(title: str, first_step: dict[str, Any]) -> dict[str, Any]:
    return lineage_manifest(title, first_step)


def make_intermediates(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.experiment / "rows.jsonl")
    by_source = {}
    for row in rows:
        by_source.setdefault(int(row["source_index"]), row)
    parents = {
        int(row["source_index"]): row
        for row in load_json(args.parent_experiment / "parents/index.json")["rows"]
    }
    signer = create_signer(args.cert, args.key)
    index_rows = []
    for ordinal, source_index in enumerate(sorted(by_source), start=1):
        row = by_source[source_index]
        crop_source = args.experiment / row["crop1_pixel_relpath"]
        crop_signed = args.experiment / "signed/intermediate_crop" / f"{source_index:04d}.png"
        root_parent = args.parent_experiment / parents[source_index]["parent_relpath"]
        sign_file(
            crop_source,
            crop_signed,
            intermediate_manifest(crop_signed.name, row["steps"][0]),
            signer,
            root_parent,
        )
        inpaint_signed = args.mask_experiment / "signed" / f"s2_{source_index:04d}__exact.png"
        if decoded_rgb_key(crop_source)[0] != decoded_rgb_key(crop_signed)[0]:
            raise RuntimeError(f"crop intermediate signing changed pixels: {source_index}")
        inpaint_inspection = inspect_asset(inpaint_signed)
        if not (
            inpaint_inspection["manifest_valid"]
            and inpaint_inspection["reference_source"] == "signed-ancestor"
            and inpaint_inspection["cropped_action_count"] == 0
        ):
            raise RuntimeError(f"invalid exact-inpaint intermediate: {source_index}")
        index_rows.append(
            {
                "source_index": source_index,
                "crop_signed_relpath": str(crop_signed.relative_to(args.experiment)),
                "crop_signed_sha256": sha256_file(crop_signed),
                "inpaint_signed_path": str(inpaint_signed),
                "inpaint_signed_sha256": sha256_file(inpaint_signed),
            }
        )
        print(f"multistep intermediate {ordinal}/{len(by_source)}", flush=True)
    payload = {"schema": "v49-stage3-multistep-intermediates-1", "count": len(index_rows), "rows": index_rows}
    path = args.experiment / "signed/intermediate_index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_finals(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.experiment / "rows.jsonl")
    selected = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_id]
    intermediates = {
        int(row["source_index"]): row
        for row in load_json(args.experiment / "signed/intermediate_index.json")["rows"]
    }
    part = args.experiment / "sign" / f"rows.part-{args.shard_id:02d}.jsonl"
    if part.exists():
        raise FileExistsError(part)
    signer = create_signer(args.cert, args.key)
    for ordinal, row in enumerate(selected, start=1):
        source_index = int(row["source_index"])
        source = args.experiment / row["output_relpath"]
        if row["condition"] == "inpaint_crop":
            parent = Path(intermediates[source_index]["inpaint_signed_path"])
        else:
            parent = args.experiment / intermediates[source_index]["crop_signed_relpath"]
        full = args.experiment / "signed/full" / f"{row['case_id']}.png"
        broken = args.experiment / "signed/broken" / f"{row['case_id']}.png"
        started = time.perf_counter()
        sign_file(source, full, lineage_manifest(full.name, row["steps"][1]), signer, parent)
        sign_file(source, broken, broken_manifest(broken.name), signer, None)
        pixel_key = decoded_rgb_key(source)[0]
        if decoded_rgb_key(full)[0] != pixel_key or decoded_rgb_key(broken)[0] != pixel_key:
            raise RuntimeError(f"multistep signing changed pixels: {row['case_id']}")
        append_jsonl(
            part,
            {
                "case_id": row["case_id"],
                "source_index": source_index,
                "condition": row["condition"],
                "full_relpath": str(full.relative_to(args.experiment)),
                "full_sha256": sha256_file(full),
                "broken_relpath": str(broken.relative_to(args.experiment)),
                "broken_sha256": sha256_file(broken),
                "parent_path": str(parent),
                "pixel_key": pixel_key,
                "sign_latency_seconds": time.perf_counter() - started,
            },
        )
        if ordinal % 16 == 0 or ordinal == len(selected):
            print(f"multistep sign shard {args.shard_id}: {ordinal}/{len(selected)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("intermediates", "finals"), required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--parent-experiment", type=Path, required=True)
    parser.add_argument("--mask-experiment", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    args.experiment = args.experiment.resolve(strict=True)
    args.parent_experiment = args.parent_experiment.resolve(strict=True)
    args.mask_experiment = args.mask_experiment.resolve(strict=True)
    args.cert = args.cert.resolve(strict=True)
    args.key = args.key.resolve(strict=True)
    if args.phase == "intermediates":
        make_intermediates(args)
    else:
        make_finals(args)


if __name__ == "__main__":
    main()
