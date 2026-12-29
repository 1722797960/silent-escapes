"""Encode the frozen v54 PixArt prompts without loading the image pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import T5EncoderModel, T5Tokenizer

from generation_common import (
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    ROOT,
    atomic_write_json,
    freeze_run_spec,
    load_manifest,
    read_json,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "datasets/text_embeddings/extension",
    )
    parser.add_argument("--split", choices=["all", "calibration", "locked_test"], default="all")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-length", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT / "models/pixart_alpha/tokenizer")
    args = parser.parse_args()

    config_path = args.config.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    config = read_json(config_path)
    settings = config["pixart_alpha"]
    rows = load_manifest(manifest_path, "pixart_alpha", args.split)
    from batch_selection import select_batch
    rows = select_batch(rows)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    selected_rows = len(rows)
    rows = rows[args.shard_index :: args.num_shards]
    if not rows:
        raise ValueError("selected shard is empty")

    encoder_dir = (ROOT / settings["local_text_encoder"]).resolve()
    tokenizer_dir = args.tokenizer_dir.resolve()
    spec = {
        "experiment_id": config["experiment_id"],
        "stage": "pixart_prompt_encoding",
        "generator": "pixart_alpha",
        "split": args.split,
        "selected_rows": selected_rows,
        "num_shards": args.num_shards,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": sha256_file(manifest_path),
        "text_encoder": str(encoder_dir.relative_to(ROOT)),
        "tokenizer": str(tokenizer_dir.relative_to(ROOT)),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
    }
    freeze_run_spec(output_dir, spec)

    encoder = T5EncoderModel.from_pretrained(
        encoder_dir,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        local_files_only=True,
    ).to(args.device).eval()
    tokenizer = T5Tokenizer.from_pretrained(tokenizer_dir, local_files_only=True)

    def encode(texts: list[str]) -> dict[str, torch.Tensor]:
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
        )
        inputs = {key: value.to(args.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = encoder(**inputs)
        embedding = output[0] if isinstance(output, tuple) else output.last_hidden_state
        return {
            "prompt_embeds": embedding.cpu(),
            "prompt_attention_mask": inputs["attention_mask"].cpu(),
        }

    completed = 0
    skipped = 0
    pending: list[dict[str, str]] = []
    for row in rows:
        source_id = row["source_id"]
        tensor_path = output_dir / f"{source_id}.pt"
        metadata_path = output_dir / f"{source_id}.json"
        expected = {
            "source_id": source_id,
            "generator": "pixart_alpha",
            "split": row["split"],
            "prompt_canonical_sha256": row["prompt_canonical_sha256"],
        }
        if tensor_path.exists() or metadata_path.exists():
            if not tensor_path.exists() or not metadata_path.exists():
                raise RuntimeError(f"partial embedding pair for {source_id}")
            metadata = read_json(metadata_path)
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"embedding metadata mismatch for {source_id}")
            if metadata.get("tensor_sha256") != sha256_file(tensor_path):
                raise RuntimeError(f"embedding hash mismatch for {source_id}")
            skipped += 1
            continue
        pending.append(row)

    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        encoded = encode([row["prompt"] for row in batch])
        for batch_index, row in enumerate(batch):
            source_id = row["source_id"]
            tensor_path = output_dir / f"{source_id}.pt"
            metadata_path = output_dir / f"{source_id}.json"
            tensor = {
                "prompt_embeds": encoded["prompt_embeds"][batch_index : batch_index + 1],
                "prompt_attention_mask": encoded["prompt_attention_mask"][batch_index : batch_index + 1],
            }
            temporary = tensor_path.with_name(tensor_path.name + ".tmp")
            torch.save(tensor, temporary)
            os.replace(temporary, tensor_path)
            atomic_write_json(
                metadata_path,
                {
                    "source_id": source_id,
                    "generator": "pixart_alpha",
                    "split": row["split"],
                    "prompt_canonical_sha256": row["prompt_canonical_sha256"],
                    "tensor_sha256": sha256_file(tensor_path),
                    "max_length": args.max_length,
                },
            )
            completed += 1
            print(f"[{completed + skipped}/{len(rows)}] {source_id}", flush=True)

    null_path = output_dir / "_null.pt"
    null_metadata_path = output_dir / "_null.json"
    if args.shard_index == 0 and not null_path.exists() and not null_metadata_path.exists():
        temporary = null_path.with_name(null_path.name + ".tmp")
        torch.save(encode([""]), temporary)
        os.replace(temporary, null_path)
        atomic_write_json(null_metadata_path, {"tensor_sha256": sha256_file(null_path), "max_length": args.max_length})
    elif args.shard_index == 0 and (not null_path.exists() or not null_metadata_path.exists()):
        raise RuntimeError("partial unconditional embedding pair")
    elif args.shard_index == 0 and read_json(null_metadata_path).get("tensor_sha256") != sha256_file(null_path):
        raise RuntimeError("unconditional embedding hash mismatch")

    summary = {
        **spec,
        "completed_this_run": completed,
        "resumed_outputs": skipped,
        "torch": torch.__version__,
        "shard_index": args.shard_index,
        "shard_rows": len(rows),
        "device": args.device,
    }
    summary_path = (
        output_dir / "_summary.json"
        if args.num_shards == 1
        else output_dir / f"_summary_shard-{args.shard_index:02d}-of-{args.num_shards:02d}.json"
    )
    atomic_write_json(summary_path, summary)


if __name__ == "__main__":
    main()
