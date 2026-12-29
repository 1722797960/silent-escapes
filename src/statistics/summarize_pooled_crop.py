"""Pool the audited original and v54 locked-test crop grids for Figs. 5--6."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DIRECTIONS = ("left", "right", "top", "bottom")
PRIORITY = {name: i for i, name in enumerate(DIRECTIONS)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_hash(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path}: {actual} != {expected}")


def matched_bits(bit_accuracy: float) -> int:
    value = int(round(float(bit_accuracy) * 32.0))
    if not 0 <= value <= 32:
        raise ValueError(f"invalid matched-bit count {value}")
    return value


def benchmark_state(bits: int, retention: float, probability: float,
                    cfg: dict) -> str:
    if bits >= int(cfg["payload_match_bits"]):
        return "MESSAGE-DETECTED"
    if retention < float(cfg["benchmark_retention_floor"]):
        return "REGION-REMOVED"
    if probability < float(cfg["benchmark_regional_probability_threshold"]):
        return "SIGNAL-SUPPRESSED"
    return "SILENT-OTHER"


def load_original_centered(cfg: dict) -> list[dict]:
    data = read_json(ROOT / cfg["original_centered_rows"])
    rows = []
    zero = {}
    for raw in data["rows"]:
        source = raw["image"]
        bits = matched_bits(raw["bit_accuracy"])
        if abs(float(raw["crop_frac"])) < 1e-12:
            zero[source] = bits >= int(cfg["payload_match_bits"])
        rows.append({
            "source_key": f"original_sdxl:{source}",
            "generator": "sdxl",
            "cohort": "original",
            "severity": float(raw["crop_frac"]),
            "matched_bits": bits,
            "bit_accuracy": bits / 32.0,
        })
    if len(zero) != 200:
        raise RuntimeError(f"expected 200 original centered sources, found {len(zero)}")
    for row in rows:
        row["eligible"] = bool(zero[row["source_key"].split(":", 1)[1]])
    return rows


def load_original_position(cfg: dict) -> list[dict]:
    path = ROOT / cfg["original_position_rows"]
    raw_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    zero = {}
    rows = []
    for raw in raw_rows:
        source = raw["input_image"]
        rho = float(raw["rho_requested"])
        bits = matched_bits(raw["bit_accuracy"])
        if raw["method"] == "center" and abs(rho) < 1e-12:
            zero[source] = bits >= int(cfg["payload_match_bits"])
        rows.append({
            "source_key": f"original_sdxl:{source}",
            "generator": "sdxl",
            "cohort": "original",
            "method": raw["method"],
            "rho": rho,
            "matched_bits": bits,
            "bit_accuracy": bits / 32.0,
            "retention": float(raw["region_retention"]),
            "regional_probability": float(raw["logit_in_region"]),
            "state": ({
                "TAMPERED_REGION": "REGION-REMOVED",
                "WATERMARK_SUPPRESSED": "SIGNAL-SUPPRESSED",
                "INTEGRITY_CLASH": "MESSAGE-DETECTED",
            }.get(raw["audit_v2_region_aware"], "SILENT-OTHER")),
        })
    if len(zero) != 200:
        raise RuntimeError(f"expected 200 original position sources, found {len(zero)}")
    for row in rows:
        row["eligible"] = bool(zero[row["source_key"].split(":", 1)[1]])
    return rows


def load_extension(cfg: dict) -> tuple[list[dict], list[dict]]:
    root = ROOT / cfg["extension_crop_root"]
    centered, position = [], []
    paths = sorted(root.glob("sdxl/*.json")) + sorted(root.glob("pixart_alpha/*.json"))
    if len(paths) != 400:
        raise RuntimeError(f"expected 400 extension source files, found {len(paths)}")
    for path in paths:
        data = read_json(path)
        generator = data["generator"]
        source_key = f"extension_{generator}:{data['source_id']}"
        eligible = bool(data["source_qualified"])
        for raw in data["cases"]:
            bits = int(raw["matched_bits"])
            base = {
                "source_key": source_key,
                "generator": generator,
                "cohort": "extension",
                "eligible": eligible,
                "matched_bits": bits,
                "bit_accuracy": bits / 32.0,
            }
            if raw["family"] == "centered_per_side":
                centered.append({**base, "severity": float(raw["severity_requested"])})
            elif raw["family"] == "removed_area":
                retention = float(raw["retention_bitmap64"])
                probability = float(raw["regional_probability"])
                position.append({
                    **base,
                    "method": raw["method"],
                    "rho": float(raw["severity_requested"]),
                    "retention": retention,
                    "regional_probability": probability,
                    "state": benchmark_state(bits, retention, probability, cfg),
                })
    return centered, position


def add_mask_aware(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["method"] in DIRECTIONS:
            grouped[(row["source_key"], row["rho"])].append(row)
    derived = []
    for key, candidates in grouped.items():
        if len(candidates) != 4:
            raise RuntimeError(f"mask-aware candidates incomplete for {key}")
        chosen = min(candidates, key=lambda r: (r["retention"], PRIORITY[r["method"]]))
        item = dict(chosen)
        item["source_direction"] = chosen["method"]
        item["method"] = "mask_aware"
        derived.append(item)
    return rows + derived


def stratum_filter(name: str, row: dict) -> bool:
    if name == "original_sdxl":
        return row["cohort"] == "original" and row["generator"] == "sdxl"
    if name == "extension_all":
        return row["cohort"] == "extension"
    if name == "extension_sdxl":
        return row["cohort"] == "extension" and row["generator"] == "sdxl"
    if name == "extension_pixart_alpha":
        return row["cohort"] == "extension" and row["generator"] == "pixart_alpha"
    if name == "pooled_sdxl":
        return row["generator"] == "sdxl"
    if name == "pooled_all":
        return True
    raise KeyError(name)


def bootstrap_ci(values: np.ndarray, repeats: int, seed: int) -> list[float]:
    if not len(values):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(repeats, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize_centered(rows: list[dict], cfg: dict, name: str) -> dict:
    selected = [r for r in rows if stratum_filter(name, r)]
    sources = sorted({r["source_key"] for r in selected})
    eligible_sources = sorted({r["source_key"] for r in selected if r["eligible"]})
    conditions = {}
    repeats, base_seed = int(cfg["bootstrap_resamples"]), int(cfg["bootstrap_seed"])
    for i, severity in enumerate(cfg["centered_per_side_fractions"]):
        group = [r for r in selected if abs(r["severity"] - severity) < 1e-9]
        if len(group) != len(sources):
            raise RuntimeError(f"centered count mismatch for {name} at {severity}")
        detected = np.array([r["matched_bits"] >= cfg["payload_match_bits"] for r in group], dtype=float)
        eligible = [r for r in group if r["eligible"]]
        escape = np.array([r["matched_bits"] < cfg["payload_match_bits"] for r in eligible], dtype=float)
        values = [float(r["bit_accuracy"]) for r in group]
        conditions[f"{severity:.2f}"] = {
            "severity": severity,
            "case_count": len(group),
            "eligible_case_count": len(eligible),
            "detection_count": int(detected.sum()),
            "detection_rate": float(detected.mean()),
            "detection_source_bootstrap95": bootstrap_ci(detected, repeats, base_seed + 1000 + i),
            "strict_escape_count": int(escape.sum()),
            "strict_escape_rate": float(escape.mean()),
            "strict_escape_source_bootstrap95": bootstrap_ci(escape, repeats, base_seed + 2000 + i),
            "bit_accuracy_mean": float(np.mean(values)),
            "bit_accuracy_values": values,
        }
    return {
        "source_count": len(sources),
        "qualified_source_count": len(eligible_sources),
        "conditions": conditions,
    }


def summarize_position(rows: list[dict], cfg: dict, name: str) -> dict:
    selected = [r for r in rows if stratum_filter(name, r)]
    sources = sorted({r["source_key"] for r in selected})
    eligible_sources = sorted({r["source_key"] for r in selected if r["eligible"]})
    conditions, aggregate = {}, {}
    repeats, base_seed = int(cfg["bootstrap_resamples"]), int(cfg["bootstrap_seed"])
    methods = list(cfg["placement_methods"])
    for mi, method in enumerate(methods):
        points = []
        for ri, rho in enumerate(cfg["removed_area_fractions"]):
            group = [r for r in selected if r["method"] == method and abs(r["rho"] - rho) < 1e-9]
            if len(group) != len(sources):
                raise RuntimeError(f"position count mismatch for {name}/{method}/{rho}")
            eligible = [r for r in group if r["eligible"]]
            escape = np.array([r["matched_bits"] < cfg["payload_match_bits"] for r in eligible], dtype=float)
            reviewed = np.array([
                r["matched_bits"] < cfg["payload_match_bits"] and r["state"] in ("REGION-REMOVED", "SIGNAL-SUPPRESSED")
                for r in eligible
            ], dtype=float)
            escaped = [r for r in eligible if r["matched_bits"] < cfg["payload_match_bits"]]
            diagnosed_count = sum(r["state"] in ("REGION-REMOVED", "SIGNAL-SUPPRESSED") for r in escaped)
            point = {
                "method": method,
                "rho": rho,
                "eligible_case_count": len(eligible),
                "strict_escape_count": int(escape.sum()),
                "strict_escape_rate": float(escape.mean()),
                "strict_escape_source_bootstrap95": bootstrap_ci(escape, repeats, base_seed + 3000 + mi * 100 + ri),
                "review_count": int(reviewed.sum()),
                "review_rate": float(reviewed.mean()),
                "diagnosed_escape_count": int(diagnosed_count),
                "diagnosed_among_escapes_rate": (float(diagnosed_count / len(escaped)) if escaped else None),
                "bit_accuracy_values": [float(r["bit_accuracy"]) for r in eligible],
            }
            if method != "center":
                center = {r["source_key"]: r for r in selected if r["method"] == "center" and abs(r["rho"] - rho) < 1e-9 and r["eligible"]}
                paired = np.array([
                    float(r["matched_bits"] < cfg["payload_match_bits"])
                    - float(center[r["source_key"]]["matched_bits"] < cfg["payload_match_bits"])
                    for r in eligible
                ])
                point["paired_difference_vs_center"] = float(paired.mean())
                point["paired_difference_source_bootstrap95"] = bootstrap_ci(
                    paired, repeats, base_seed + 4000 + mi * 100 + ri)
            else:
                point["paired_difference_vs_center"] = 0.0
                point["paired_difference_source_bootstrap95"] = [0.0, 0.0]
            conditions[f"{method}|{rho:.2f}"] = point
            points.append(point)
        x = np.array([p["rho"] for p in points])
        y = np.array([p["strict_escape_rate"] for p in points])
        aggregate[method] = {"auec": float(np.trapezoid(y, x))}
    return {
        "source_count": len(sources),
        "qualified_source_count": len(eligible_sources),
        "conditions": conditions,
        "aggregate": aggregate,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/pooled_crop.json")
    args = parser.parse_args()
    cfg_path = (ROOT / args.config).resolve()
    cfg = read_json(cfg_path)
    for key, hash_key in (
        ("original_centered_rows", "original_centered_rows_sha256"),
        ("original_position_rows", "original_position_rows_sha256"),
        ("extension_audit", "extension_audit_sha256"),
        ("extension_config", "extension_config_sha256"),
    ):
        require_hash(ROOT / cfg[key], cfg[hash_key])
    audit = read_json(ROOT / cfg["extension_audit"])
    if audit.get("status") != "pass" or audit.get("sources_checked") != 400 or audit.get("cases_checked") != 25200:
        raise RuntimeError("extension crop-grid audit is not a passing 400-source/25,200-case report")

    original_centered = load_original_centered(cfg)
    original_position = load_original_position(cfg)
    extension_centered, extension_position = load_extension(cfg)
    centered = original_centered + extension_centered
    position = add_mask_aware(original_position + extension_position)

    result = {
        "analysis": "v54_pooled_crop_v1",
        "status": "pass",
        "config_sha256": sha256(cfg_path),
        "thresholds": {
            "payload_match_bits": cfg["payload_match_bits"],
            "retention_floor": cfg["benchmark_retention_floor"],
            "regional_probability_threshold": cfg["benchmark_regional_probability_threshold"],
        },
        "raw_case_counts": {
            "original_centered": len(original_centered),
            "extension_centered": len(extension_centered),
            "original_position_without_mask_aware": len(original_position),
            "extension_position_without_mask_aware": len(extension_position),
            "position_with_mask_aware": len(position),
        },
        "strata": {},
    }
    centered_csv, position_csv = [], []
    for name in cfg["reporting_strata"]:
        c = summarize_centered(centered, cfg, name)
        p = summarize_position(position, cfg, name)
        if c["source_count"] != p["source_count"] or c["qualified_source_count"] != p["qualified_source_count"]:
            raise RuntimeError(f"centered/position cohort mismatch for {name}")
        result["strata"][name] = {"centered": c, "position": p}
        for condition in c["conditions"].values():
            centered_csv.append({k: v for k, v in {"stratum": name, **condition}.items() if k != "bit_accuracy_values"})
        for condition in p["conditions"].values():
            position_csv.append({k: v for k, v in {"stratum": name, **condition}.items() if k != "bit_accuracy_values"})

    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(out / "centered_summary.csv", centered_csv)
    write_csv(out / "position_summary.csv", position_csv)
    print(json.dumps({
        "status": "pass",
        "summary": str(summary_path),
        "summary_sha256": sha256(summary_path),
        "pooled_source_count": result["strata"]["pooled_all"]["centered"]["source_count"],
        "pooled_qualified_source_count": result["strata"]["pooled_all"]["centered"]["qualified_source_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
