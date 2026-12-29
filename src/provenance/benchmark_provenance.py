"""Measure steady-state protocol-v2 verifier latency on existing signed assets.

The benchmark executes the real C2PA reader, WAM detector, region mapping, and
policy logic.  Pixel-cache values are used only as frozen acceptance references;
they never replace detector inference in a timed end-to-end row.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[2]
STAGES = (
    "manifest_and_lineage_ms",
    "image_preprocess_ms",
    "wam_inference_ms",
    "region_and_policy_ms",
    "end_to_end_ms",
)


from src.shared_io import load_json


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def normalized_baseline(dataset: str, row: dict[str, Any]) -> dict[str, Any]:
    if dataset == "sdxl":
        return {
            "match_count": int(row["match_count"]),
            "evidence": str(row["raw_evidence"]),
            "policy_verdict": str(row["trusted_policy_verdict"]),
        }
    if dataset == "pixart":
        trusted = row["conditions"]["trusted-editor"]
        return {
            "match_count": int(row["match_count"]),
            "evidence": str(row["evidence"]),
            "policy_verdict": str(trusted["policy_verdict"]),
        }
    raise ValueError(f"unsupported dataset: {dataset}")


def sample_cases(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    *,
    crop_fracs: Sequence[float],
    per_fraction: int,
    seed: int,
    root: Path,
    dataset_specs: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Select disjoint image identities across crop fractions per generator."""
    if per_fraction < 1:
        raise ValueError("per_fraction must be positive")
    cases: list[dict[str, Any]] = []
    for dataset in sorted(rows_by_dataset):
        rows = rows_by_dataset[dataset]
        by_fraction: dict[float, dict[int, dict[str, Any]]] = {}
        for row in rows:
            fraction = round(float(row["crop_frac"]), 2)
            by_fraction.setdefault(fraction, {})[int(row["image_index"])] = row
        requested = [round(float(value), 2) for value in crop_fracs]
        missing = [value for value in requested if value not in by_fraction]
        if missing:
            raise ValueError(f"{dataset} lacks requested crop fractions: {missing}")
        shared = set.intersection(*(set(by_fraction[value]) for value in requested))
        needed = per_fraction * len(requested)
        if len(shared) < needed:
            raise ValueError(
                f"{dataset} needs {needed} disjoint identities, observed {len(shared)}"
            )
        identities = sorted(shared)
        random.Random(f"{seed}:{dataset}").shuffle(identities)
        signed_dir = root / dataset_specs[dataset]["signed_dir"]
        for position, fraction in enumerate(requested):
            chosen = identities[position * per_fraction : (position + 1) * per_fraction]
            for image_index in chosen:
                row = by_fraction[fraction][image_index]
                asset = signed_dir / f"{row['case_id']}.png"
                cases.append(
                    {
                        "dataset": dataset,
                        "case_id": row["case_id"],
                        "image_index": image_index,
                        "crop_frac": fraction,
                        "asset": asset,
                        "baseline": normalized_baseline(dataset, row),
                    }
                )
    return cases


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * probability
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    numbers = [float(value) for value in values]
    if not numbers or not all(math.isfinite(value) and value >= 0 for value in numbers):
        raise ValueError("timings must be finite non-negative values")
    return {
        "count": len(numbers),
        "mean": statistics.fmean(numbers),
        "median_p50": statistics.median(numbers),
        "p95": percentile(numbers, 0.95),
        "stdev": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
    }


def timing_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stages = {stage: summarize_values([row[stage] for row in rows]) for stage in STAGES}
    end_seconds = sum(float(row["end_to_end_ms"]) for row in rows) / 1000.0
    return {
        "rows": len(rows),
        "images_per_second": len(rows) / end_seconds,
        "stage_ms": stages,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize an empty benchmark")
    repetitions = sorted({int(row.get("repetition", 0)) for row in rows})
    first_pass = [row for row in rows if int(row.get("repetition", 0)) == repetitions[0]]
    repeat_passes = [row for row in rows if int(row.get("repetition", 0)) > repetitions[0]]
    steady_rows = repeat_passes or first_pass
    cohorts = {
        "all_passes": timing_cohort(rows),
        "first_pass": timing_cohort(first_pass),
        "repeat_passes": timing_cohort(steady_rows),
    }
    return {
        "schema": "protocol-v2-benchmark-summary-1",
        "measurement_rows": len(rows),
        "unique_cases": len({row["case_id"] for row in rows}),
        "repetitions": repetitions,
        "datasets": dict(sorted(Counter(row["dataset"] for row in rows).items())),
        "crop_fracs": sorted({float(row["crop_frac"]) for row in rows}),
        "verdict_matches": sum(bool(row["verdict_matches_baseline"]) for row in rows),
        "cohorts": cohorts,
        "stage_ms": cohorts["repeat_passes"]["stage_ms"],
        "steady_state_rows": len(steady_rows),
        "steady_state_images_per_second": cohorts["repeat_passes"]["images_per_second"],
        "first_pass_images_per_second": cohorts["first_pass"]["images_per_second"],
        "peak_gpu_allocated_bytes": max(int(row["peak_gpu_allocated_bytes"]) for row in rows),
        "peak_gpu_reserved_bytes": max(int(row["peak_gpu_reserved_bytes"]) for row in rows),
        "peak_process_rss_bytes": max(int(row["peak_process_rss_bytes"]) for row in rows),
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def nvidia_smi() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in output.splitlines():
        pieces = [piece.strip() for piece in line.split(",")]
        if len(pieces) == 4:
            rows.append(dict(zip(("index", "name", "driver", "memory_mib"), pieces)))
    return rows


def process_peak_rss_bytes() -> int:
    import psutil

    current = int(psutil.Process().memory_info().rss)
    try:
        import resource
    except ImportError:
        return current
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB; macOS reports bytes.  The experiment runs on Linux,
    # while the branch keeps local Windows unit tests importable.
    if sys.platform.startswith("linux"):
        peak *= 1024
    return max(current, peak)


class TimedDetector:
    def __init__(self, *, wam_repo: Path, params: Path, checkpoint: Path, device: str) -> None:
        import torch

        self.torch = torch
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        previous = Path.cwd()
        sys.path.insert(0, str(wam_repo))
        os.chdir(wam_repo)
        started = time.perf_counter_ns()
        try:
            from notebooks.inference_utils import load_model_from_checkpoint
            self.model = load_model_from_checkpoint(str(params.resolve()), str(checkpoint.resolve()))
        finally:
            os.chdir(previous)
        self.model.to(self.device).eval()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        self.startup_ms = (time.perf_counter_ns() - started) / 1_000_000
        from watermark_anything.data.metrics import msg_predict_inference
        from watermark_anything.data.transforms import default_transform
        self.msg_predict_inference = msg_predict_inference
        self.default_transform = default_transform

    def run(self, asset: Path) -> tuple[str, Any, dict[str, float]]:
        from PIL import Image

        preprocess_start = time.perf_counter_ns()
        with Image.open(asset) as source:
            image = source.convert("RGB")
        tensor = self.default_transform(image).unsqueeze(0).to(self.device)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        preprocess_ms = (time.perf_counter_ns() - preprocess_start) / 1_000_000

        inference_start = time.perf_counter_ns()
        with self.torch.inference_mode():
            predictions = self.model.detect(tensor)["preds"]
            logits = self.torch.sigmoid(predictions[:, 0])
            decoded = self.msg_predict_inference(predictions[:, 1:], logits)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        bits = "".join(str(int(value)) for value in decoded.cpu().to(self.torch.int32)[0].tolist())
        mask_logits = logits[0].detach().cpu().numpy()
        inference_ms = (time.perf_counter_ns() - inference_start) / 1_000_000
        return bits, mask_logits, {
            "image_preprocess_ms": preprocess_ms,
            "wam_inference_ms": inference_ms,
        }


def configure_c2pa_site(path: Path) -> None:
    resolved = str(path.resolve(strict=True))
    if resolved not in sys.path:
        # Append rather than prepend: the WAM environment must retain its own
        # torch/numpy builds while c2pa is resolved from the compatible venv.
        sys.path.append(resolved)


def require_c2pa(site_packages: Path | None) -> None:
    if site_packages is not None:
        configure_c2pa_site(site_packages)
    try:
        import c2pa  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "c2pa-python is unavailable; install it in this environment or pass "
            "--c2pa-site-packages /path/to/c2pa/venv/site-packages"
        ) from exc


def audit_once(case: dict[str, Any], detector: TimedDetector, required_matches: int) -> dict[str, Any]:
    import torch

    from provenance_common import audit_protocol_v2
    from provenance_geometry_lie import geometry_gate
    from provenance_centered_core import trust_condition
    from provenance_helpers import logit_mean, mapped_mask_and_retention
    from read_actions import inspect_asset

    asset = Path(case["asset"])
    start = time.perf_counter_ns()
    manifest_start = time.perf_counter_ns()
    inspection = inspect_asset(asset)
    manifest_ms = (time.perf_counter_ns() - manifest_start) / 1_000_000

    decoded_bits, mask_logits, detector_times = detector.run(asset)

    policy_start = time.perf_counter_ns()
    gate = geometry_gate(inspection)
    if gate != "accepted":
        raise RuntimeError(f"unexpected geometry gate for {case['case_id']}: {gate}")
    mapped, retention = mapped_mask_and_retention(inspection["region"], inspection["geometry"])
    regional_logit = logit_mean(mask_logits, mapped)
    raw = audit_protocol_v2(
        lineage=inspection["lineage_state"],
        reference_state=inspection["reference_source"],
        semantics=inspection["chain_semantics"],
        reference_bits=inspection["region_assertion"]["reference_bits"],
        decoded_bits=decoded_bits,
        required_matches=required_matches,
        region_retention=retention,
        logit_in_region=regional_logit,
    )
    trusted = trust_condition(
        raw,
        gate=gate,
        cropped_action_count=inspection["cropped_action_count"],
        editor_trust="trusted-editor",
    )
    policy_ms = (time.perf_counter_ns() - policy_start) / 1_000_000
    end_to_end_ms = (time.perf_counter_ns() - start) / 1_000_000
    baseline = case["baseline"]
    verdict_matches = (
        raw["match_count"] == baseline["match_count"]
        and raw["evidence"] == baseline["evidence"]
        and trusted["policy_verdict"] == baseline["policy_verdict"]
    )
    return {
        "dataset": case["dataset"],
        "case_id": case["case_id"],
        "image_index": case["image_index"],
        "crop_frac": case["crop_frac"],
        "manifest_and_lineage_ms": manifest_ms,
        **detector_times,
        "region_and_policy_ms": policy_ms,
        "end_to_end_ms": end_to_end_ms,
        "match_count": raw["match_count"],
        "evidence": raw["evidence"],
        "policy_verdict": trusted["policy_verdict"],
        "baseline": baseline,
        "verdict_matches_baseline": verdict_matches,
        "peak_gpu_allocated_bytes": (
            torch.cuda.max_memory_allocated(detector.device)
            if detector.device.startswith("cuda") else 0
        ),
        "peak_gpu_reserved_bytes": (
            torch.cuda.max_memory_reserved(detector.device)
            if detector.device.startswith("cuda") else 0
        ),
        "peak_process_rss_bytes": process_peak_rss_bytes(),
    }


def write_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("cohort", "stage", "count", "mean_ms", "p50_ms", "p95_ms", "stdev_ms"),
        )
        writer.writeheader()
        for cohort, cohort_values in summary["cohorts"].items():
            for stage in STAGES:
                values = cohort_values["stage_ms"][stage]
                writer.writerow({
                    "cohort": cohort,
                    "stage": stage,
                    "count": values["count"],
                    "mean_ms": f"{values['mean']:.6f}",
                    "p50_ms": f"{values['median_p50']:.6f}",
                    "p95_ms": f"{values['p95']:.6f}",
                    "stdev_ms": f"{values['stdev']:.6f}",
                })


def write_report(path: Path, summary: dict[str, Any], environment: dict[str, Any]) -> None:
    lines = [
        "# Protocol-v2 verifier benchmark",
        "",
        f"Rows: {summary['measurement_rows']}; unique cases: {summary['unique_cases']}; "
        f"verdict matches: {summary['verdict_matches']}/{summary['measurement_rows']}.",
        f"First-pass throughput: {summary['first_pass_images_per_second']:.3f} images/s; "
        f"repeat-pass steady-state throughput: "
        f"{summary['steady_state_images_per_second']:.3f} images/s.",
        f"Model startup: {environment['model_startup_ms']:.3f} ms.",
        "",
        "| Cohort | Stage | Mean (ms) | P50 (ms) | P95 (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for cohort in ("first_pass", "repeat_passes"):
        for stage in STAGES:
            values = summary["cohorts"][cohort]["stage_ms"][stage]
            lines.append(
                f"| {cohort} | {stage} | {values['mean']:.3f} | "
                f"{values['median_p50']:.3f} | {values['p95']:.3f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/provenance_benchmark.json")
    parser.add_argument("--e2e-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--c2pa-site-packages", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_json(args.config.resolve(strict=True))
    if config.get("schema") != "protocol-v2-benchmark-config-1":
        raise ValueError("unsupported benchmark config schema")
    root = args.e2e_root.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows_path = output / "rows.jsonl"
    if rows_path.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite {rows_path}; pass --resume")

    dataset_specs = config["datasets"]
    rows_by_dataset = {
        dataset: load_jsonl(root / spec["rows"])
        for dataset, spec in dataset_specs.items()
    }
    per_fraction = int(
        config["pilot_per_fraction"] if args.mode == "pilot" else config["full_per_fraction"]
    )
    cases = sample_cases(
        rows_by_dataset,
        crop_fracs=config["crop_fracs"],
        per_fraction=per_fraction,
        seed=int(config["seed"]),
        root=root,
        dataset_specs=dataset_specs,
    )
    missing_assets = [str(case["asset"]) for case in cases if not Path(case["asset"]).is_file()]
    if missing_assets:
        raise FileNotFoundError(f"benchmark assets missing: {missing_assets[:5]}")

    require_c2pa(args.c2pa_site_packages)
    detector = TimedDetector(
        wam_repo=(root / config["wam_repo"]).resolve(strict=True),
        params=(root / config["params_json"]).resolve(strict=True),
        checkpoint=(root / config["checkpoint"]).resolve(strict=True),
        device=str(config["device"]),
    )
    if detector.device.startswith("cuda"):
        detector.torch.cuda.reset_peak_memory_stats(detector.device)

    warmup_count = min(int(config["warmup_cases"]), len(cases))
    for case in cases[:warmup_count]:
        row = audit_once(case, detector, int(config["required_matches"]))
        if not row["verdict_matches_baseline"]:
            raise RuntimeError(f"warm-up verdict mismatch: {case['case_id']}")

    repetitions = 1 if args.mode == "pilot" else int(config["repetitions"])
    completed = {
        (row["case_id"], int(row["repetition"]))
        for row in load_jsonl(rows_path)
    } if rows_path.exists() else set()
    for repetition in range(repetitions):
        for position, case in enumerate(cases, start=1):
            identity = (case["case_id"], repetition)
            if identity in completed:
                continue
            row = audit_once(case, detector, int(config["required_matches"]))
            row["repetition"] = repetition
            if not row["verdict_matches_baseline"]:
                raise RuntimeError(
                    f"verdict mismatch for {case['case_id']}: "
                    f"{row['baseline']} vs {row['match_count'], row['evidence'], row['policy_verdict']}"
                )
            append_jsonl(rows_path, row)
            completed.add(identity)
            if position % 10 == 0 or position == len(cases):
                print(
                    f"repetition {repetition + 1}/{repetitions}: "
                    f"{position}/{len(cases)}",
                    flush=True,
                )

    rows = load_jsonl(rows_path)
    expected_rows = len(cases) * repetitions
    if len(rows) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} rows, observed {len(rows)}")
    summary = summarize_rows(rows)
    if summary["verdict_matches"] != expected_rows:
        raise RuntimeError("one or more timed verdicts differ from the frozen baseline")
    environment = {
        "schema": "protocol-v2-benchmark-environment-1",
        "mode": args.mode,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": package_version("torch"),
        "c2pa_python": package_version("c2pa-python"),
        "c2pa_site_packages_override": args.c2pa_site_packages is not None,
        "numpy": package_version("numpy"),
        "pillow": package_version("Pillow"),
        "psutil": package_version("psutil"),
        "device": detector.device,
        "cuda_available": detector.torch.cuda.is_available(),
        "nvidia_smi": nvidia_smi(),
        "model_startup_ms": detector.startup_ms,
        "warmup_cases": warmup_count,
        "repetitions": repetitions,
        "seed": int(config["seed"]),
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "environment.json", environment)
    write_csv(output / "summary.csv", summary)
    write_report(output / "report.md", summary, environment)


if __name__ == "__main__":
    main()
