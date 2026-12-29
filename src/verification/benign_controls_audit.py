"""Audit honest benign edits and clean negatives under the region-aware rule."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from benign_controls_common import (
    classify_benign,
    crop_grid,
    decode_bitmap64,
    require_pipeline_valid,
)
from inpainting_common import sha256_file


BIT_THRESHOLD = 0.75
REGION_MIN_RETENTION = 0.05
LOGIT_MEAN_MIN = 0.5


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=root / "audit/integrity_checks/benign",
    )
    parser.add_argument(
        "--reference-audit",
        type=Path,
        default=root / "results/centered_cropping/sdxl_signed/audit_retention.json",
    )
    parser.add_argument("--c2pa-python", type=Path, required=True)
    parser.add_argument(
        "--wam-repo", type=Path, default=root / "third_party/watermark-anything"
    )
    parser.add_argument("--ckpt", type=Path, default=root / "models/wam/wam_mit.pth")
    parser.add_argument("--params-json", type=Path, default=root / "models/wam/params.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    signed_meta_path = args.experiment_dir / "signed_meta.json"
    payload = json.loads(signed_meta_path.read_text(encoding="utf-8"))
    reference_payload = json.loads(args.reference_audit.read_text(encoding="utf-8"))
    reference = {
        row["image"]: row
        for row in reference_payload["rows"]
        if float(row["crop_frac"]) == 0.0
    }

    wam_repo = args.wam_repo.resolve()
    if not (wam_repo / "notebooks/inference_utils.py").is_file():
        raise FileNotFoundError(f"invalid WAM repository: {wam_repo}")
    sys.path.insert(0, str(wam_repo))
    previous = Path.cwd()
    os.chdir(wam_repo)
    try:
        from notebooks.inference_utils import load_model_from_checkpoint

        model = load_model_from_checkpoint(
            str(args.params_json.resolve()), str(args.ckpt.resolve())
        )
    finally:
        os.chdir(previous)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device).eval()
    from watermark_anything.data.metrics import msg_predict_inference
    from watermark_anything.data.transforms import default_transform

    read_helper = root / "src/provenance/read_region_assertion.py"
    rows = []
    for ordinal, entry in enumerate(payload["rows"], start=1):
        signed_path = (
            args.experiment_dir
            / "signed"
            / entry["condition"]
            / entry["signed_output"]
        )
        assertion = json.loads(
            subprocess.run(
                [str(args.c2pa_python), str(read_helper), str(signed_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        expected_assertion = bool(entry["expected_region_assertion"])
        assertion_present = bool(assertion["region_assertion_present"])
        if not expected_assertion and assertion_present:
            raise RuntimeError(f"clean negative unexpectedly carries a region claim: {signed_path}")

        payload_hash_ok = None
        if expected_assertion:
            region = assertion.get("region") or {}
            message_string = "".join(str(bit) for bit in entry["message_bits"])
            payload_hash_ok = region.get("payload_hash") == hashlib.sha256(
                message_string.encode("utf-8")
            ).hexdigest()

        grid = decode_bitmap64(entry["bitmap64"])
        mapped_grid = grid
        if entry["condition"] == "safe_crop_1pct":
            mapped_grid = crop_grid(
                grid, entry["crop_side"], float(payload["safe_crop_fraction"])
            )

        image = Image.open(signed_path).convert("RGB")
        if image.size != (int(entry["width"]), int(entry["height"])):
            raise AssertionError(f"signed image size changed: {signed_path}")
        tensor = default_transform(image).unsqueeze(0).to(device)
        message = torch.tensor(entry["message_bits"], dtype=torch.float32)
        with torch.inference_mode():
            predictions = model.detect(tensor)["preds"]
        mask_logits = torch.sigmoid(predictions[:, 0])
        predicted_message = msg_predict_inference(
            predictions[:, 1:], mask_logits
        ).cpu().float()[0]
        bit_accuracy = float((predicted_message == message).float().mean().item())
        resized_logits = F.interpolate(
            mask_logits.unsqueeze(1),
            size=mapped_grid.shape,
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        logit_in_region = float(
            (resized_logits * mapped_grid).sum() / max(mapped_grid.sum(), 1e-6)
        )

        region_retention = entry["region_retention"]
        verdict, false_flag = classify_benign(
            expected_region_assertion=expected_assertion,
            manifest_valid=bool(assertion["manifest_valid"]),
            assertion_present=assertion_present,
            payload_hash_ok=payload_hash_ok,
            bit_accuracy=bit_accuracy,
            region_retention=region_retention,
            logit_in_region=logit_in_region,
            bit_threshold=BIT_THRESHOLD,
            retention_floor=REGION_MIN_RETENTION,
            logit_threshold=LOGIT_MEAN_MIN,
        )
        require_pipeline_valid(
            verdict,
            {"image": entry["input_image"], "condition": entry["condition"]},
        )
        before = reference.get(entry["input_image"], {})
        rows.append(
            {
                "image": entry["input_image"],
                "condition": entry["condition"],
                "watermarked": bool(entry["watermarked"]),
                "manifest_valid": bool(assertion["manifest_valid"]),
                "region_assertion_present": assertion_present,
                "payload_hash_ok": payload_hash_ok,
                "region_retention": region_retention,
                "bit_accuracy_before": before.get("bit_accuracy"),
                "bit_accuracy_after": round(bit_accuracy, 4),
                "logit_in_region_before": before.get("logit_in_region"),
                "logit_in_region_after": round(logit_in_region, 4),
                "decoder_miss": bit_accuracy < BIT_THRESHOLD,
                "detector_false_positive": (
                    not bool(entry["watermarked"]) and bit_accuracy >= BIT_THRESHOLD
                ),
                "benign_region_false_flag": false_flag,
                "verdict": verdict,
                "crop_side": entry["crop_side"],
            }
        )
        print(
            f"[{ordinal:02d}/{len(payload['rows']):02d}] {entry['condition']} "
            f"acc={bit_accuracy:.4f} logit={logit_in_region:.4f} {verdict}",
            flush=True,
        )

    result = {
        "experiment": "benign edit and clean-negative controls",
        "version": "benign_controls_v1",
        "bit_threshold": BIT_THRESHOLD,
        "region_min_retention": REGION_MIN_RETENTION,
        "logit_mean_min": LOGIT_MEAN_MIN,
        "false_flag_definition": (
            "An honest, watermarked benign edit receiving TAMPERED_REGION or "
            "WATERMARK_SUPPRESSED. Clean negatives report detector FPR separately."
        ),
        "signed_metadata_sha256": sha256_file(signed_meta_path),
        "reference_audit_sha256": sha256_file(args.reference_audit),
        "wam_checkpoint_sha256": sha256_file(args.ckpt),
        "rows": rows,
    }
    output_path = args.experiment_dir / "audit.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
