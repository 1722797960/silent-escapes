"""Independently rerun WAM and audit all 21 approximate-mask conditions."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from approx_mask_common import DEFAULT_CONFIG, load_config, locked_rows, mask_conditions
from generation_common import ROOT, atomic_write_json, read_json, sha256_file
from select_thresholds import regional_probability, unpack_bitmap


WAM_REPO = ROOT / "third_party/watermark-anything"


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cache(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as cached:
        bits = cached["decoded_bits"].astype(np.uint8)
        spatial = cached["spatial_probability"].astype(np.float32)
    if bits.shape != (32,) or spatial.ndim != 2 or spatial.size == 0:
        raise RuntimeError(f"invalid detector cache: {path}")
    return bits, spatial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pixel-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid audit shard configuration")

    config_path = args.config.resolve()
    config = load_config(config_path)
    all_rows = locked_rows(config)
    if args.limit is not None:
        all_rows = all_rows[: args.limit]
    selected = all_rows[args.shard_index :: args.num_shards]
    if not selected:
        raise RuntimeError("empty audit shard")
    pixel_root = (
        args.pixel_root.resolve()
        if args.pixel_root is not None
        else (ROOT / config["output_root"] / "pixels").resolve()
    )
    cache_root = (
        args.cache_root.resolve()
        if args.cache_root is not None
        else (ROOT / config["output_root"] / "detector").resolve()
    )
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else (ROOT / config["output_root"] / "audits").resolve()
    )
    pixel_audit = output_root / "pixel_audit.json"
    if not pixel_audit.exists() or read_json(pixel_audit).get("status") != "pass":
        raise RuntimeError("pixel audit is absent or failed")
    detector_summaries = sorted(cache_root.glob("_summary_shard-*.json"))
    if len(detector_summaries) != args.num_shards:
        raise RuntimeError("detector inference summaries are incomplete")

    settings = config["models"]
    checkpoint = (ROOT / settings["wam_checkpoint"]).resolve()
    params = (ROOT / settings["wam_params"]).resolve()
    if sha256_file(checkpoint) != settings["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != settings["wam_params_sha256"]:
        raise RuntimeError("WAM params hash mismatch")
    sys.path.insert(0, str(WAM_REPO))
    previous = Path.cwd()
    os.chdir(WAM_REPO)
    try:
        from notebooks.inference_utils import load_model_from_checkpoint

        model = load_model_from_checkpoint(str(params), str(checkpoint))
    finally:
        os.chdir(previous)
    model.to(args.device).eval()
    from watermark_anything.data.metrics import msg_predict_inference
    from watermark_anything.data.transforms import default_transform

    required_matches = int(config["decision"]["required_matches"])
    probability_threshold = float(config["decision"]["regional_probability_threshold"])
    records: list[dict] = []
    counts: Counter[str] = Counter()
    state_counts: Counter[str] = Counter()
    generator_counts: dict[str, Counter[str]] = defaultdict(Counter)
    max_spatial_abs_delta = 0.0
    for source_number, row in enumerate(selected, 1):
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = ROOT / config["inputs"]["regional_wam_dir"] / generator
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)
        bitmap = unpack_bitmap(wam_meta["bitmap64"])
        source_detector_meta = read_json(
            ROOT
            / config["inputs"]["source_detector_cache"]
            / generator
            / f"{source_id}.json"
        )
        source_matched_bits = int(source_detector_meta["matched_bits"])
        source_qualified = source_matched_bits >= required_matches
        mask_path = ROOT / config["inputs"]["mask_dir"] / generator / f"{source_id}.png"
        with Image.open(mask_path) as image:
            signed_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        condition_data = mask_conditions(signed_mask, config, include_exact=True)
        for condition, _, parameters in condition_data:
            if condition == "exact":
                input_path = (
                    ROOT
                    / config["inputs"]["exact_inpainting_dir"]
                    / generator
                    / f"{source_id}.png"
                )
                saved_cache = (
                    ROOT
                    / config["inputs"]["exact_detector_cache"]
                    / generator
                    / f"{source_id}.npz"
                )
                saved_meta_path = saved_cache.with_suffix(".json")
                mask_iou = signed_region_coverage = 1.0
                edit_area_fraction = float(signed_mask.mean())
            else:
                input_path = pixel_root / generator / source_id / f"{condition}.png"
                saved_cache = cache_root / generator / source_id / f"{condition}.npz"
                saved_meta_path = saved_cache.with_suffix(".json")
                pixel_meta = read_json(
                    pixel_root / generator / source_id / f"{condition}.json"
                )
                if pixel_meta["parameters"] != parameters:
                    raise RuntimeError(f"parameter mismatch: {source_id}/{condition}")
                mask_iou = float(pixel_meta["mask_iou"])
                signed_region_coverage = float(pixel_meta["signed_region_coverage"])
                edit_area_fraction = float(pixel_meta["edit_area_fraction"])
            saved_meta = read_json(saved_meta_path)
            if saved_meta["input_sha256"] != sha256_file(input_path):
                raise RuntimeError(f"cached input hash mismatch: {source_id}/{condition}")
            saved_bits, saved_spatial = load_cache(saved_cache)
            if saved_meta["cache_sha256"] != sha256_file(saved_cache):
                raise RuntimeError(f"cached array hash mismatch: {source_id}/{condition}")

            with Image.open(input_path) as image:
                tensor = default_transform(image.convert("RGB")).unsqueeze(0).to(args.device)
            with torch.inference_mode():
                predictions = model.detect(tensor)["preds"]
                spatial = torch.sigmoid(predictions[:, 0])
                decoded = msg_predict_inference(predictions[:, 1:], spatial)[0].to(torch.uint8)
            decoded_np = decoded.cpu().numpy()
            spatial_np = spatial[0].detach().cpu().numpy().astype(np.float32)
            if not np.array_equal(decoded_np, saved_bits):
                raise RuntimeError(f"detector bit rerun mismatch: {source_id}/{condition}")
            spatial_delta = float(np.max(np.abs(spatial_np - saved_spatial)))
            max_spatial_abs_delta = max(max_spatial_abs_delta, spatial_delta)
            if spatial_delta > 1e-6:
                raise RuntimeError(
                    f"detector probability rerun mismatch: {source_id}/{condition}: {spatial_delta}"
                )
            match_count = int((decoded_np == reference).sum())
            if match_count != int(saved_meta["matched_bits"]):
                raise RuntimeError(f"matched-bit mismatch: {source_id}/{condition}")
            probability = regional_probability(spatial_np, bitmap)
            if not source_qualified:
                evidence_state = "INELIGIBLE-SOURCE"
            elif match_count >= required_matches:
                evidence_state = "MESSAGE-DETECTED"
            elif probability < probability_threshold:
                evidence_state = "SIGNAL-SUPPRESSED"
            else:
                evidence_state = "SILENT-OTHER"
            message_escape = bool(source_qualified and match_count < required_matches)
            evidence_review = evidence_state == "SIGNAL-SUPPRESSED"
            records.append(
                {
                    "cohort": "extension",
                    "source_id": source_id,
                    "source_key": f"extension:{source_id}",
                    "generator": generator,
                    "condition": condition,
                    "parameters": parameters,
                    "source_qualified": source_qualified,
                    "source_matched_bits": source_matched_bits,
                    "match_count": match_count,
                    "message_escape": message_escape,
                    "regional_probability": probability,
                    "evidence_state": evidence_state,
                    "evidence_review": evidence_review,
                    "mask_iou": mask_iou,
                    "signed_region_coverage": signed_region_coverage,
                    "edit_area_fraction": edit_area_fraction,
                    "input_sha256": sha256_file(input_path),
                    "cache_sha256": sha256_file(saved_cache),
                }
            )
            counts["detector_reruns"] += 1
            counts["exact_bit_matches"] += 1
            state_counts[evidence_state] += 1
            generator_counts[generator]["cases"] += 1
            generator_counts[generator]["qualified_cases"] += int(source_qualified)
            del tensor, predictions, spatial, decoded, decoded_np, spatial_np
            gc.collect()
            torch.cuda.empty_cache()
        print(
            f"audit shard {args.shard_index}: {source_number}/{len(selected)} {source_id}",
            flush=True,
        )

    expected_cases = len(selected) * 21
    if len(records) != expected_cases:
        raise RuntimeError("detector audit row count mismatch")
    rows_path = output_root / f"audit_rows.part-{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
    summary_path = output_root / f"detector_audit.part-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    write_jsonl_atomic(rows_path, records)
    summary = {
        "audit": "v54_approx_mask_detector_audit_v1",
        "status": "pass",
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "source_count": len(selected),
        "case_count": len(records),
        "config_sha256": sha256_file(config_path),
        "pixel_audit_sha256": sha256_file(pixel_audit),
        "rows_sha256": sha256_file(rows_path),
        "counts": dict(sorted(counts.items())),
        "evidence_states": dict(sorted(state_counts.items())),
        "generator_counts": {
            key: dict(sorted(value.items())) for key, value in sorted(generator_counts.items())
        },
        "max_spatial_probability_abs_delta": max_spatial_abs_delta,
        "checkpoint_sha256": settings["wam_checkpoint_sha256"],
        "params_sha256": settings["wam_params_sha256"],
        "device": args.device,
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
