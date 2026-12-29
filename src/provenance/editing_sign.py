#!/usr/bin/env python3
"""Create protocol-v2 parents and lineage-preserving children for Stage 3.

The input pixels are frozen before this program runs.  Parent manifests are
created from the original regional-watermark pixels and carry the protocol-v2
reference.  Size-preserving inpainting outputs are then signed as edited
children with a validated ``parentOf`` ingredient and no crop declaration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from provenance_cache import decoded_rgb_key, sha256_file
from provenance_helpers import atomic_json, make_region_assertion
from provenance_sign_helpers import child_actions, parent_manifest, sign_file
from read_actions import inspect_asset


ROOT = Path(__file__).resolve().parents[2]


from src.shared_io import load_json


from src.shared_io import load_jsonl


def create_signer(cert: Path, key: Path):
    import c2pa
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    private_key = serialization.load_pem_private_key(
        key.read_bytes(), password=None, backend=default_backend()
    )
    return c2pa.Signer.from_callback(
        callback=lambda data: private_key.sign(data, ec.ECDSA(hashes.SHA256())),
        alg=c2pa.C2paSigningAlg.ES256,
        certs=cert.read_text(encoding="utf-8"),
        tsa_url=None,
    )


def source_metadata() -> dict[int, dict[str, Any]]:
    rows = load_json(ROOT / "results/centered_cropping/sdxl_signed/embed_meta.json")["images"]
    return {int(row["index"]): row for row in rows}


def parent_output(experiment: Path, source_index: int) -> Path:
    return experiment / "parents/capture" / f"{source_index:04d}.png"


def make_parents(args: argparse.Namespace) -> None:
    registry = load_json(args.registry)
    metadata = source_metadata()
    signer = create_signer(args.cert, args.key)
    rows: list[dict[str, Any]] = []
    for ordinal, item in enumerate(registry, start=1):
        source_index = int(item["source_index"])
        meta = metadata[source_index]
        if meta["input_image"] != item["input_image"]:
            raise RuntimeError(f"registry/metadata mismatch: {source_index}")
        source = ROOT / "results/centered_cropping/sdxl_signed/watermarked_unsigned" / meta["unsigned_image"]
        destination = parent_output(args.experiment, source_index)
        region = make_region_assertion(meta)
        if destination.exists():
            if not args.resume:
                raise FileExistsError(f"refusing to reuse {destination}; pass --resume")
        else:
            sign_file(
                source,
                destination,
                parent_manifest(destination.name, "capture", region),
                signer,
            )
        source_key = decoded_rgb_key(source)[0]
        parent_key = decoded_rgb_key(destination)[0]
        inspection = inspect_asset(destination)
        checks = {
            "pixels_unchanged": source_key == parent_key,
            "manifest_valid": inspection["manifest_valid"],
            "reference_current": inspection["reference_source"] == "signed-current",
            "reference_valid": inspection["region_assertion"]["status"] == "valid",
            "region_roundtrip": inspection["region"] == region,
            "no_ai_disclosure": inspection["chain_semantics"] == "no-ai-disclosure-in-chain",
        }
        if not all(checks.values()):
            raise RuntimeError(f"parent checks failed for {source_index}: {checks}")
        rows.append(
            {
                "source_index": source_index,
                "input_image": item["input_image"],
                "parent_relpath": str(destination.relative_to(args.experiment)),
                "source_pixel_key": source_key,
                "parent_pixel_key": parent_key,
                "parent_sha256": sha256_file(destination),
                "reference_bits": region["reference_bits"],
                "region_sha256": hashlib.sha256(
                    json.dumps(region, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "checks": checks,
            }
        )
        print(f"parent {ordinal:02d}/{len(registry):02d}: {source_index:04d}", flush=True)
    atomic_json(
        args.experiment / "parents/index.json",
        {
            "schema": "v49-stage3-protocol-v2-parents-1",
            "count": len(rows),
            "registry_sha256": sha256_file(args.registry),
            "rows": rows,
        },
    )


def child_manifest(title: str) -> dict[str, Any]:
    request = {"crop_transform": None, "child_disclosure": "omitted"}
    return {
        "claim_generator": "v49_stage3_mask_full/child",
        "format": "image/png",
        "title": title,
        "assertions": [
            {"label": "c2pa.actions.v2", "data": {"actions": child_actions(request, with_parent=True)}}
        ],
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def make_children(args: argparse.Namespace) -> None:
    parent_index = load_json(args.experiment / "parents/index.json")
    registry_count = len(load_json(args.registry))
    if parent_index["count"] != registry_count or not all(
        all(row["checks"].values()) for row in parent_index["rows"]
    ):
        raise RuntimeError(f"{registry_count} validated protocol-v2 parents are required")
    parents = {int(row["source_index"]): row for row in parent_index["rows"]}
    pixel_rows = sorted(load_jsonl(args.experiment / "rows.jsonl"), key=lambda row: row["case_id"])
    selected = [
        row for ordinal, row in enumerate(pixel_rows)
        if ordinal % args.num_shards == args.shard_id
    ]
    part = args.experiment / "sign" / f"rows.part-{args.shard_id:02d}.jsonl"
    if part.exists() and not args.resume:
        raise FileExistsError(f"refusing to reuse {part}; pass --resume")
    completed = {
        row["case_id"] for row in load_jsonl(part)
    } if part.exists() else set()
    signer = create_signer(args.cert, args.key)
    for ordinal, row in enumerate(selected, start=1):
        case_id = row["case_id"]
        if case_id in completed:
            continue
        source = args.experiment / row["output_relpath"]
        destination = args.experiment / "signed" / f"{case_id}.png"
        parent_row = parents[int(row["source_index"])]
        parent = args.experiment / parent_row["parent_relpath"]
        started = time.perf_counter()
        if destination.exists():
            if not args.resume:
                raise FileExistsError(f"refusing to reuse {destination}; pass --resume")
        else:
            sign_file(source, destination, child_manifest(destination.name), signer, parent)
        source_key = decoded_rgb_key(source)[0]
        signed_key = decoded_rgb_key(destination)[0]
        if source_key != signed_key:
            raise RuntimeError(f"signing changed decoded pixels: {case_id}")
        append_jsonl(
            part,
            {
                "case_id": case_id,
                "source_index": int(row["source_index"]),
                "condition": row["condition"],
                "signed_relpath": str(destination.relative_to(args.experiment)),
                "parent_relpath": parent_row["parent_relpath"],
                "pixel_key": source_key,
                "signed_sha256": sha256_file(destination),
                "sign_latency_seconds": time.perf_counter() - started,
            },
        )
        print(
            f"shard {args.shard_id}: {ordinal:03d}/{len(selected):03d} {case_id}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("parents", "children"), required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--cert", type=Path, default=ROOT / "private/certificates/ec_chain.pem")
    parser.add_argument("--key", type=Path, default=ROOT / "private/certificates/ec_key.pem")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.experiment = args.experiment.resolve(strict=True)
    args.registry = args.registry.resolve(strict=True)
    args.cert = args.cert.resolve(strict=True)
    args.key = args.key.resolve(strict=True)
    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError("shard-id must be in [0, num-shards)")
    if args.phase == "parents":
        make_parents(args)
    else:
        make_children(args)


if __name__ == "__main__":
    main()
