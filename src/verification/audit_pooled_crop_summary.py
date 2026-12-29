"""Independent row-level audit of the v54 pooled crop summary."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DIRECTIONS = ("left", "right", "top", "bottom")
PRIORITY = {name: i for i, name in enumerate(DIRECTIONS)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def bits(value: float) -> int:
    return int(round(float(value) * 32.0))


def state(matched: int, retention: float, probability: float, cfg: dict) -> str:
    if matched >= cfg["payload_match_bits"]:
        return "MESSAGE-DETECTED"
    if retention < cfg["benchmark_retention_floor"]:
        return "REGION-REMOVED"
    if probability < cfg["benchmark_regional_probability_threshold"]:
        return "SIGNAL-SUPPRESSED"
    return "SILENT-OTHER"


def keep(stratum: str, row: dict) -> bool:
    rules = {
        "original_sdxl": row["cohort"] == "original" and row["generator"] == "sdxl",
        "extension_all": row["cohort"] == "extension",
        "extension_sdxl": row["cohort"] == "extension" and row["generator"] == "sdxl",
        "extension_pixart_alpha": row["cohort"] == "extension" and row["generator"] == "pixart_alpha",
        "pooled_sdxl": row["generator"] == "sdxl",
        "pooled_all": True,
    }
    return rules[stratum]


def close(actual: float, expected: float, label: str, tol: float = 1e-12) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"{label}: {actual} != {expected}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/pooled_crop.json")
    args = ap.parse_args()
    cfg = load(ROOT / args.config)
    summary_path = ROOT / cfg["output_dir"] / "summary.json"
    summary = load(summary_path)
    if summary.get("status") != "pass":
        raise AssertionError("summary is not marked pass")
    for key, hash_key in (
        ("original_centered_rows", "original_centered_rows_sha256"),
        ("original_position_rows", "original_position_rows_sha256"),
        ("extension_audit", "extension_audit_sha256"),
        ("extension_config", "extension_config_sha256"),
    ):
        if digest(ROOT / cfg[key]) != cfg[hash_key]:
            raise AssertionError(f"raw hash mismatch: {key}")

    centered, position = [], []
    original_center = load(ROOT / cfg["original_centered_rows"])["rows"]
    original_zero = {
        r["image"]: bits(r["bit_accuracy"]) >= cfg["payload_match_bits"]
        for r in original_center if abs(float(r["crop_frac"])) < 1e-12
    }
    for r in original_center:
        m = bits(r["bit_accuracy"])
        centered.append({
            "source": "original_sdxl:" + r["image"], "cohort": "original", "generator": "sdxl",
            "eligible": original_zero[r["image"]], "severity": float(r["crop_frac"]), "bits": m,
        })

    original_position = [json.loads(line) for line in (ROOT / cfg["original_position_rows"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    position_zero = {
        r["input_image"]: bits(r["bit_accuracy"]) >= cfg["payload_match_bits"]
        for r in original_position if r["method"] == "center" and abs(float(r["rho_requested"])) < 1e-12
    }
    for r in original_position:
        m = bits(r["bit_accuracy"])
        retention, probability = float(r["region_retention"]), float(r["logit_in_region"])
        position.append({
            "source": "original_sdxl:" + r["input_image"], "cohort": "original", "generator": "sdxl",
            "eligible": position_zero[r["input_image"]], "method": r["method"], "rho": float(r["rho_requested"]),
            "bits": m, "retention": retention, "probability": probability,
            "state": state(m, retention, probability, cfg),
        })

    ext_paths = sorted((ROOT / cfg["extension_crop_root"]).glob("sdxl/*.json")) + sorted((ROOT / cfg["extension_crop_root"]).glob("pixart_alpha/*.json"))
    if len(ext_paths) != 400:
        raise AssertionError("extension source count is not 400")
    for path in ext_paths:
        data = load(path)
        source = f"extension_{data['generator']}:{data['source_id']}"
        for r in data["cases"]:
            base = {"source": source, "cohort": "extension", "generator": data["generator"], "eligible": bool(data["source_qualified"]), "bits": int(r["matched_bits"])}
            if r["family"] == "centered_per_side":
                centered.append({**base, "severity": float(r["severity_requested"])})
            else:
                retention, probability = float(r["retention_bitmap64"]), float(r["regional_probability"])
                position.append({**base, "method": r["method"], "rho": float(r["severity_requested"]), "retention": retention, "probability": probability, "state": state(base["bits"], retention, probability, cfg)})

    grouped = defaultdict(list)
    for r in position:
        if r["method"] in DIRECTIONS:
            grouped[(r["source"], r["rho"])].append(r)
    for key, candidates in grouped.items():
        if len(candidates) != 4:
            raise AssertionError(f"incomplete direction group {key}")
        chosen = min(candidates, key=lambda r: (r["retention"], PRIORITY[r["method"]]))
        position.append({**chosen, "method": "mask_aware"})

    expected_raw = {"original_centered": 1800, "extension_centered": 3600, "original_position_without_mask_aware": 10800, "extension_position_without_mask_aware": 21600, "position_with_mask_aware": 37800}
    if summary["raw_case_counts"] != expected_raw:
        raise AssertionError(f"raw-case counts differ: {summary['raw_case_counts']}")

    checks = 0
    for stratum in cfg["reporting_strata"]:
        crows = [r for r in centered if keep(stratum, r)]
        prows = [r for r in position if keep(stratum, r)]
        sources = {r["source"] for r in crows}
        qualified = {r["source"] for r in crows if r["eligible"]}
        sc = summary["strata"][stratum]["centered"]
        sp = summary["strata"][stratum]["position"]
        assert sc["source_count"] == sp["source_count"] == len(sources)
        assert sc["qualified_source_count"] == sp["qualified_source_count"] == len(qualified)
        checks += 4
        for severity in cfg["centered_per_side_fractions"]:
            rows = [r for r in crows if abs(r["severity"] - severity) < 1e-9]
            eligible = [r for r in rows if r["eligible"]]
            out = sc["conditions"][f"{severity:.2f}"]
            detect = sum(r["bits"] >= cfg["payload_match_bits"] for r in rows)
            escape = sum(r["bits"] < cfg["payload_match_bits"] for r in eligible)
            assert out["case_count"] == len(rows) and out["eligible_case_count"] == len(eligible)
            assert out["detection_count"] == detect and out["strict_escape_count"] == escape
            close(out["detection_rate"], detect / len(rows), f"{stratum}/centered/{severity}/detection")
            close(out["strict_escape_rate"], escape / len(eligible), f"{stratum}/centered/{severity}/escape")
            if sorted(out["bit_accuracy_values"]) != sorted(r["bits"] / 32.0 for r in rows):
                raise AssertionError(f"bit distribution mismatch: {stratum}/{severity}")
            checks += 7
        for method in cfg["placement_methods"]:
            for rho in cfg["removed_area_fractions"]:
                rows = [r for r in prows if r["method"] == method and abs(r["rho"] - rho) < 1e-9 and r["eligible"]]
                out = sp["conditions"][f"{method}|{rho:.2f}"]
                escape = sum(r["bits"] < cfg["payload_match_bits"] for r in rows)
                review = sum(r["bits"] < cfg["payload_match_bits"] and r["state"] in ("REGION-REMOVED", "SIGNAL-SUPPRESSED") for r in rows)
                assert out["eligible_case_count"] == len(rows)
                assert out["strict_escape_count"] == escape and out["review_count"] == review
                close(out["strict_escape_rate"], escape / len(rows), f"{stratum}/{method}/{rho}/escape")
                close(out["review_rate"], review / len(rows), f"{stratum}/{method}/{rho}/review")
                if method != "center":
                    centers = {r["source"]: r for r in prows if r["method"] == "center" and abs(r["rho"] - rho) < 1e-9 and r["eligible"]}
                    delta = np.mean([(r["bits"] < cfg["payload_match_bits"]) - (centers[r["source"]]["bits"] < cfg["payload_match_bits"]) for r in rows])
                    close(out["paired_difference_vs_center"], delta, f"{stratum}/{method}/{rho}/delta")
                checks += 6

    if summary["strata"]["pooled_all"]["centered"]["source_count"] != 600 or summary["strata"]["pooled_all"]["centered"]["qualified_source_count"] != 593:
        raise AssertionError("pooled cohort is not 600 sources / 593 qualified")
    report = {
        "audit": "v54_pooled_crop_summary_audit_v1",
        "status": "pass",
        "source_count": 600,
        "qualified_source_count": 593,
        "centered_case_count": len(centered),
        "position_case_count_with_mask_aware": len(position),
        "check_count": checks,
        "summary_sha256": digest(summary_path),
        "script_sha256": digest(Path(__file__)),
    }
    out = ROOT / cfg["output_dir"] / "summary_audit.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
