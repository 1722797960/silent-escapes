"""Cache the complete v54 centered-crop and position-aware grids.

This is a post-hoc breadth extension on the already frozen, prompt-disjoint
locked-test sources.  It never reads the calibration detector outputs and does
not replace the predeclared locked-test analysis.  Each source is an atomic
resume unit containing all decoded messages and raw spatial probabilities.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from generation_common import ROOT, atomic_write_json, freeze_run_spec, read_json, sha256_file
from select_thresholds import mapped_mask, regional_probability, unpack_bitmap


DEFAULT_CONFIG = ROOT / "configs/experiments/expanded_grid.json"
DEFAULT_OUTPUT = ROOT / "artifacts/edited_images/crop_grid"
WAM_REPO = ROOT / "third_party/watermark-anything"
EDGE_METHODS = ("left", "right", "top", "bottom")


def load_locked_rows(manifest: Path, limit_per_generator: int | None) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "locked_test"]
    rows.sort(key=lambda row: int(row["global_index"]))
    if len(rows) != 400 or len({row["source_id"] for row in rows}) != 400:
        raise RuntimeError(f"invalid locked-test manifest: {len(rows)} rows")
    if limit_per_generator is not None:
        if limit_per_generator < 1:
            raise ValueError("--limit-per-generator must be positive")
        selected: list[dict[str, str]] = []
        for generator in ("sdxl", "pixart_alpha"):
            subset = [row for row in rows if row["generator"] == generator]
            selected.extend(subset[:limit_per_generator])
        rows = sorted(selected, key=lambda row: int(row["global_index"]))
    return rows


def stable_rng(seed: int, source_id: str, severity: float) -> random.Random:
    material = f"{seed}|{source_id}|{severity:.6f}".encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived)


def centered_per_side_box(fraction: float, width: int, height: int) -> tuple[int, int, int, int]:
    if not 0.0 <= fraction < 0.5:
        raise ValueError(f"invalid per-side fraction: {fraction}")
    dx = int(round(width * fraction))
    dy = int(round(height * fraction))
    return dx, dy, width - dx, height - dy


def removed_area_box(
    method: str,
    rho: float,
    width: int,
    height: int,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"invalid removed-area fraction: {rho}")
    if rho == 0.0:
        return 0, 0, width, height
    if method in {"center", "random"}:
        scale = math.sqrt(1.0 - rho)
        crop_w = max(1, min(width, int(round(width * scale))))
        crop_h = max(1, min(height, int(round(height * scale))))
        if method == "center":
            x0 = (width - crop_w) // 2
            y0 = (height - crop_h) // 2
        else:
            x0 = rng.randint(0, width - crop_w)
            y0 = rng.randint(0, height - crop_h)
        return x0, y0, x0 + crop_w, y0 + crop_h
    if method in {"left", "right"}:
        removed = min(width - 1, max(0, int(round(width * rho))))
        return (removed, 0, width, height) if method == "left" else (0, 0, width - removed, height)
    if method in {"top", "bottom"}:
        removed = min(height - 1, max(0, int(round(height * rho))))
        return (0, removed, width, height) if method == "top" else (0, 0, width, height - removed)
    raise ValueError(f"unsupported placement method: {method}")


def raw_rgb_sha256(image: Image.Image) -> str:
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, **arrays)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_resumed(npz_path: Path, metadata_path: Path, expected: dict[str, Any]) -> bool:
    if not npz_path.exists() and not metadata_path.exists():
        return False
    if not npz_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial source cache: {npz_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed metadata mismatch for {expected['source_id']}: {key}")
    if metadata.get("cache_sha256") != sha256_file(npz_path):
        raise RuntimeError(f"source cache hash mismatch: {npz_path}")
    with np.load(npz_path) as cache:
        if cache["decoded_bits"].shape != (63, 32):
            raise RuntimeError(f"invalid decoded-bit cache: {npz_path}")
        if cache["spatial_probability"].shape[0] != 63:
            raise RuntimeError(f"invalid spatial cache: {npz_path}")
    if len(metadata.get("cases", [])) != 63:
        raise RuntimeError(f"invalid case metadata: {metadata_path}")
    return True


def evidence_state(
    source_qualified: bool,
    matched_bits: int,
    retention: float,
    probability: float,
    match_threshold: int,
    retention_floor: float,
    probability_threshold: float,
) -> str:
    if not source_qualified:
        return "INELIGIBLE-SOURCE"
    if matched_bits >= match_threshold:
        return "MESSAGE-DETECTED"
    if retention < retention_floor:
        return "REGION-REMOVED"
    if probability < probability_threshold:
        return "SIGNAL-SUPPRESSED"
    return "SILENT-OTHER"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-per-generator", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = read_json(config_path)
    base_config_path = (ROOT / config["base_config"]).resolve()
    threshold_path = (ROOT / config["threshold_artifact"]).resolve()
    if sha256_file(base_config_path) != config["base_config_sha256"]:
        raise RuntimeError("base v54 config hash mismatch")
    if sha256_file(threshold_path) != config["threshold_artifact_sha256"]:
        raise RuntimeError("selected threshold artifact hash mismatch")
    base = read_json(base_config_path)
    selected = read_json(threshold_path)["selected"]
    if float(selected["retention_floor"]) != float(config["retention_floor"]):
        raise RuntimeError("retention floor differs from frozen threshold artifact")
    if float(selected["regional_probability_threshold"]) != float(config["regional_probability_threshold"]):
        raise RuntimeError("regional probability threshold differs from frozen artifact")

    manifest_path = (ROOT / base["inputs"]["source_manifest"]).resolve()
    rows = load_locked_rows(manifest_path, args.limit_per_generator)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    selected_sources = len(rows)
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise RuntimeError("empty shard")

    centered = [float(value) for value in config["centered_per_side_fractions"]]
    rhos = [float(value) for value in config["removed_area_fractions"]]
    methods = list(config["placement_methods"])
    if len(centered) != 9 or len(rhos) != 9 or len(methods) != 6:
        raise RuntimeError("the frozen expanded grid must contain 9 centered and 54 placement cases")

    detector = base["detector"]
    checkpoint = (ROOT / detector["wam_checkpoint"]).resolve()
    params = (ROOT / detector["wam_params"]).resolve()
    if sha256_file(checkpoint) != detector["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != detector["wam_params_sha256"]:
        raise RuntimeError("WAM params hash mismatch")

    output_root = args.output_root.resolve()
    spec = {
        "experiment_id": config["experiment_id"],
        "stage_id": config["stage_id"],
        "analysis_status": config["analysis_status"],
        "stage": "expanded_crop_detector_cache",
        "selected_sources": selected_sources,
        "cases_per_source": 63,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "threshold_artifact_sha256": config["threshold_artifact_sha256"],
        "checkpoint_sha256": detector["wam_checkpoint_sha256"],
        "params_sha256": detector["wam_params_sha256"],
    }
    freeze_run_spec(output_root, spec)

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

    match_threshold = int(config["fixed_payload_match_bits"])
    retention_floor = float(config["retention_floor"])
    probability_threshold = float(config["regional_probability_threshold"])
    completed = 0
    skipped = 0
    cache_hits = 0
    inference_calls = 0

    for row in rows:
        source_id = row["source_id"]
        generator = row["generator"]
        wam_dir = (ROOT / base["inputs"]["regional_wam_dir"] / generator).resolve()
        wam_path = wam_dir / f"{source_id}.png"
        wam_meta = read_json(wam_dir / f"{source_id}.json")
        source_cache_meta = read_json(
            ROOT
            / "artifacts/detector_outputs/holdout/locked_test/source_regional_wam"
            / generator
            / f"{source_id}.json"
        )
        expected = {
            "source_id": source_id,
            "generator": generator,
            "split": "locked_test",
            "regional_wam_sha256": sha256_file(wam_path),
            "payload_hash_sha256": wam_meta["payload_hash_sha256"],
            "config_sha256": sha256_file(config_path),
        }
        generator_dir = output_root / generator
        npz_path = generator_dir / f"{source_id}.npz"
        metadata_path = generator_dir / f"{source_id}.json"
        if validate_resumed(npz_path, metadata_path, expected):
            skipped += 1
            continue

        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)
        bitmap = unpack_bitmap(wam_meta["bitmap64"])
        source_qualified = int(source_cache_meta["matched_bits"]) >= match_threshold
        with Image.open(wam_path) as handle:
            watermarked = handle.convert("RGB").copy()
        width, height = watermarked.size
        if (width, height) != (1024, 1024):
            raise RuntimeError(f"unexpected source dimensions: {source_id} {watermarked.size}")

        definitions: list[tuple[str, str, float, tuple[int, int, int, int]]] = []
        for fraction in centered:
            definitions.append(
                (
                    "centered_per_side",
                    "center",
                    fraction,
                    centered_per_side_box(fraction, width, height),
                )
            )
        for rho in rhos:
            for method in methods:
                definitions.append(
                    (
                        "removed_area",
                        method,
                        rho,
                        removed_area_box(method, rho, width, height, stable_rng(int(config["random_seed"]), source_id, rho)),
                    )
                )
        if len(definitions) != 63:
            raise AssertionError(len(definitions))

        case_ids: list[str] = []
        decoded: list[np.ndarray] = []
        spatials: list[np.ndarray] = []
        cases: list[dict[str, Any]] = []
        within_source_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for family, method, severity, box in definitions:
            attacked = watermarked.crop(box).resize((width, height), Image.Resampling.LANCZOS)
            pixel_hash = raw_rgb_sha256(attacked)
            if pixel_hash in within_source_cache:
                predicted, spatial = within_source_cache[pixel_hash]
                cache_hits += 1
            else:
                tensor = default_transform(attacked).unsqueeze(0).to(args.device)
                with torch.inference_mode():
                    predictions = model.detect(tensor)["preds"]
                    spatial_tensor = torch.sigmoid(predictions[:, 0])
                    predicted_tensor = msg_predict_inference(
                        predictions[:, 1:], spatial_tensor
                    ).cpu().to(torch.uint8)[0]
                predicted = predicted_tensor.numpy().astype(np.uint8)
                spatial = spatial_tensor[0].cpu().numpy().astype(np.float32)
                within_source_cache[pixel_hash] = (predicted, spatial)
                inference_calls += 1
                del tensor, predictions, spatial_tensor, predicted_tensor

            matched_bits = int((predicted == reference).sum())
            mapped, retained = mapped_mask(bitmap, list(box))
            probability = regional_probability(spatial, mapped)
            state = evidence_state(
                source_qualified,
                matched_bits,
                retained,
                probability,
                match_threshold,
                retention_floor,
                probability_threshold,
            )
            x0, y0, x1, y1 = box
            actual_removed = 1.0 - ((x1 - x0) * (y1 - y0) / (width * height))
            case_id = f"{family}|{method}|{severity:.3f}"
            case_ids.append(case_id)
            decoded.append(predicted.copy())
            spatials.append(spatial.copy())
            cases.append(
                {
                    "case_id": case_id,
                    "family": family,
                    "method": method,
                    "severity_requested": severity,
                    "removed_area_actual": float(actual_removed),
                    "crop_box_xyxy": list(box),
                    "pixel_rgb_sha256": pixel_hash,
                    "matched_bits": matched_bits,
                    "bit_accuracy": matched_bits / 32.0,
                    "source_qualified": source_qualified,
                    "retention_bitmap64": retained,
                    "regional_probability": probability,
                    "evidence_state": state,
                    "reviewed": state in {"REGION-REMOVED", "SIGNAL-SUPPRESSED"},
                }
            )
            del attacked, mapped

        save_npz_atomic(
            npz_path,
            case_ids=np.asarray(case_ids),
            decoded_bits=np.stack(decoded).astype(np.uint8),
            spatial_probability=np.stack(spatials).astype(np.float32),
        )
        payload = {
            **expected,
            "source_qualified": source_qualified,
            "source_matched_bits": int(source_cache_meta["matched_bits"]),
            "reference_bits": reference.tolist(),
            "case_count": len(cases),
            "cases": cases,
            "cache_sha256": sha256_file(npz_path),
        }
        atomic_write_json(metadata_path, payload)
        completed += 1
        print(f"[{completed + skipped}/{len(rows)}] {source_id} cases=63", flush=True)
        del decoded, spatials, within_source_cache, watermarked, bitmap
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(rows),
        "completed_this_run": completed,
        "resumed_sources": skipped,
        "detector_inference_calls_this_run": inference_calls,
        "within_source_cache_hits_this_run": cache_hits,
        "device": args.device,
        "torch": torch.__version__,
    }
    summary_path = (
        output_root / "_summary.json"
        if args.num_shards == 1
        else output_root / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
