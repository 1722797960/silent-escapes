"""Run WAM on the 20 new approximate-mask pixel variants."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from approx_mask_common import DEFAULT_CONFIG, load_config, locked_rows, mask_conditions
from generation_common import ROOT, atomic_write_json, freeze_run_spec, read_json, sha256_file


WAM_REPO = ROOT / "third_party/watermark-anything"


def save_npz_atomic(path: Path, decoded_bits: np.ndarray, spatial_probability: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(
            handle,
            decoded_bits=decoded_bits.astype(np.uint8),
            spatial_probability=spatial_probability.astype(np.float32),
        )
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_case(cache_path: Path, metadata_path: Path, expected: dict[str, object]) -> bool:
    if not cache_path.exists() and not metadata_path.exists():
        return False
    if not cache_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"partial detector cache: {cache_path}")
    metadata = read_json(metadata_path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"resumed detector metadata mismatch for {expected['case_id']}: {key}")
    if metadata.get("cache_sha256") != sha256_file(cache_path):
        raise RuntimeError(f"resumed detector cache hash mismatch: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as cached:
        if cached["decoded_bits"].shape != (32,) or cached["spatial_probability"].ndim != 2:
            raise RuntimeError(f"invalid resumed detector arrays: {cache_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pixel-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--pixel-audit", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")

    config_path = args.config.resolve()
    config = load_config(config_path)
    all_rows = locked_rows(config)
    if args.limit is not None:
        all_rows = all_rows[: args.limit]
    selected = all_rows[args.shard_index :: args.num_shards]
    if not selected:
        raise RuntimeError("empty detector shard")
    pixel_root = (
        args.pixel_root.resolve()
        if args.pixel_root is not None
        else (ROOT / config["output_root"] / "pixels").resolve()
    )
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else (ROOT / config["output_root"] / "detector").resolve()
    )
    pixel_audit = (
        args.pixel_audit.resolve()
        if args.pixel_audit is not None
        else (ROOT / config["output_root"] / "audits/pixel_audit.json").resolve()
    )
    if not pixel_audit.exists() or read_json(pixel_audit).get("status") != "pass":
        raise RuntimeError("pixel audit must pass before detector inference")

    model_settings = config["models"]
    checkpoint = (ROOT / model_settings["wam_checkpoint"]).resolve()
    params = (ROOT / model_settings["wam_params"]).resolve()
    if sha256_file(checkpoint) != model_settings["wam_checkpoint_sha256"]:
        raise RuntimeError("WAM checkpoint hash mismatch")
    if sha256_file(params) != model_settings["wam_params_sha256"]:
        raise RuntimeError("WAM params hash mismatch")
    manifest = (ROOT / config["inputs"]["source_manifest"]).resolve()
    spec = {
        "experiment_id": config["experiment_id"],
        "stage": "approximate_mask_wam_detector",
        "cohort_sources": len(all_rows),
        "conditions_per_source": 20,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest),
        "pixel_audit_sha256": sha256_file(pixel_audit),
        "checkpoint_sha256": model_settings["wam_checkpoint_sha256"],
        "params_sha256": model_settings["wam_params_sha256"],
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

    completed = skipped = 0
    for source_number, row in enumerate(selected, 1):
        source_id = row["source_id"]
        generator = row["generator"]
        wam_meta = read_json(
            ROOT / config["inputs"]["regional_wam_dir"] / generator / f"{source_id}.json"
        )
        reference = np.asarray(wam_meta["payload_bits"], dtype=np.uint8)
        mask_path = ROOT / config["inputs"]["mask_dir"] / generator / f"{source_id}.png"
        with Image.open(mask_path) as image:
            signed_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 127
        for condition, _, _ in mask_conditions(signed_mask, config, include_exact=False):
            input_path = pixel_root / generator / source_id / f"{condition}.png"
            input_hash = sha256_file(input_path)
            output_dir = output_root / generator / source_id
            cache_path = output_dir / f"{condition}.npz"
            metadata_path = output_dir / f"{condition}.json"
            expected = {
                "case_id": f"{source_id}__{condition}",
                "source_id": source_id,
                "generator": generator,
                "split": row["split"],
                "condition": condition,
                "input_sha256": input_hash,
                "reference_bits": reference.astype(int).tolist(),
                "checkpoint_sha256": model_settings["wam_checkpoint_sha256"],
                "params_sha256": model_settings["wam_params_sha256"],
            }
            if validate_case(cache_path, metadata_path, expected):
                skipped += 1
                continue
            with Image.open(input_path) as image:
                tensor = default_transform(image.convert("RGB")).unsqueeze(0).to(args.device)
            with torch.inference_mode():
                predictions = model.detect(tensor)["preds"]
                spatial = torch.sigmoid(predictions[:, 0])
                decoded = msg_predict_inference(predictions[:, 1:], spatial)[0].to(torch.uint8)
            decoded_np = decoded.cpu().numpy()
            spatial_np = spatial[0].detach().cpu().numpy()
            save_npz_atomic(cache_path, decoded_np, spatial_np)
            payload = {
                **expected,
                "cache_sha256": sha256_file(cache_path),
                "decoded_bits": decoded_np.astype(int).tolist(),
                "matched_bits": int((decoded_np == reference).sum()),
                "spatial_probability_shape": list(spatial_np.shape),
                "spatial_probability_min": float(spatial_np.min()),
                "spatial_probability_max": float(spatial_np.max()),
                "spatial_probability_mean": float(spatial_np.mean()),
            }
            atomic_write_json(metadata_path, payload)
            completed += 1
            del tensor, predictions, spatial, decoded, decoded_np, spatial_np
            gc.collect()
            torch.cuda.empty_cache()
        print(
            f"detector shard {args.shard_index}: {source_number}/{len(selected)} "
            f"{source_id} cases={completed + skipped}",
            flush=True,
        )

    summary = {
        **spec,
        "shard_index": args.shard_index,
        "shard_sources": len(selected),
        "device": args.device,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(
        output_root / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json",
        summary,
    )


if __name__ == "__main__":
    main()
