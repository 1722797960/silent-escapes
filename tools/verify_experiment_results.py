"""Verify all consolidated v54 experiment artifacts, splits, tables, and figure curves on CPU."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results"
DATA = REPO / "data"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def classify(match_count: int, retention: float, signal: float | None, tau_r: float = 0.05, tau_s: float = 0.50) -> str:
    if match_count >= 24:
        return "message-detected"
    if retention < tau_r:
        return "region-removed"
    if signal is not None and signal < tau_s:
        return "LOW-REGION-SIGNAL"
    return "silent-other"


def verify_prompt_manifests() -> None:
    rows = csv_rows(DATA / "prompts" / "source_manifest.csv")
    orig = [r for r in rows if r["split"] == "original"]
    cal = [r for r in rows if r["split"] == "calibration"]
    locked = [r for r in rows if r["split"] == "locked_test"]
    require(len(orig) == 700 and len(cal) == 200 and len(locked) == 400, "Unexpected split sizes in source_manifest.csv")

    sdxl_200 = [r for r in orig if r["generator"] == "sdxl"][:200]
    pixart_200 = [r for r in orig if r["generator"] == "pixart_alpha"]
    sd_idx = {int(r["source_id"][-4:]): r["parti_index"] for r in sdxl_200}
    px_idx = {int(r["source_id"][-4:]): r["parti_index"] for r in pixart_200}
    common_ids = sd_idx.keys() & px_idx.keys()
    require(len(common_ids) == 197 and all(sd_idx[i] == px_idx[i] for i in common_ids),
            "Original localized cohorts must have 197 index-and-prompt-aligned pairs")
    require(len({sd_idx[i] for i in common_ids}) == 185,
            "Aligned pairs must span 185 distinct PartiPrompts rows")

    orig_hashes = {r["prompt_hash"] for r in orig}
    cal_hashes = {r["prompt_hash"] for r in cal}
    locked_hashes = {r["prompt_hash"] for r in locked}
    require(len(cal_hashes | locked_hashes) == 600, "Extension prompts must be 600 distinct texts")
    require(len(cal_hashes & orig_hashes) == 2, "Expected exactly 2 calibration-vs-original prompt overlaps")
    require(len(locked_hashes & (orig_hashes | cal_hashes)) == 0, "Locked test must be 100% prompt-disjoint")

    no_overlap_ids = [
        line.strip()
        for line in (DATA / "metadata" / "calibration_without_overlap.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(no_overlap_ids) == 198, "Expected 198 overlap-excluded calibration IDs")


def verify_calibration_and_holdout() -> dict[str, tuple[int, int]]:
    cal_folder = ROOT / "calibration"
    locked_folder = ROOT / "locked_test"
    thresholds_file = cal_folder / "selected_thresholds.json"
    thresholds = read_json(thresholds_file)
    without_overlap = read_json(cal_folder / "without_overlap.json")
    require(
        (thresholds["selected"]["retention_floor"], thresholds["selected"]["regional_probability_threshold"]) == (0.2, 0.7),
        "Selected thresholds must be (0.20, 0.70)",
    )
    require(
        (without_overlap["selected"]["retention_floor"], without_overlap["selected"]["regional_probability_threshold"]) == (0.2, 0.7),
        "Overlap-excluded calibration must also select (0.20, 0.70)",
    )

    cal_rows = read_jsonl(cal_folder / "calibration_cases.jsonl")
    cal_ok = [r for r in cal_rows if r["source_qualified"]]
    require(len(cal_rows) == 1400 and len(cal_ok) == 193 * 7, "Calibration eligibility must be 193/200 (1,351 rows)")
    cal_attacks = [r for r in cal_ok if r["condition"].startswith(("mask_", "exact_")) and r["matched_bits"] < 24]
    cal_mild = [r for r in cal_ok if r["condition"].startswith(("identity", "jpeg", "resize", "safe_"))]
    cal_diag = sum(r["retention_bitmap64"] < 0.2 or r["regional_probability"] < 0.7 for r in cal_attacks)
    cal_mild_rev = sum(r["matched_bits"] < 24 and (r["retention_bitmap64"] < 0.2 or r["regional_probability"] < 0.7) for r in cal_mild)
    require((cal_diag, len(cal_attacks)) == (310, 311) and (cal_mild_rev, len(cal_mild)) == (4, 772),
            "Calibration (0.20, 0.70) counts mismatch")

    case_file = locked_folder / "locked_test_cases.jsonl"
    report_file = locked_folder / "locked_test_report.json"
    report = read_json(report_file)
    audit = read_json(locked_folder / "locked_test_report_audit.json")

    require(report["status"] == audit["status"] == "pass", "Locked-test audit did not pass")
    require(sha256(case_file) == report["cases_sha256"] == audit["cases_sha256"], "Locked-test row hash mismatch")
    require(sha256(report_file) == audit["report_sha256"], "Locked-test report hash mismatch")
    require(sha256(thresholds_file) == report["selected_threshold_sha256"] == audit["threshold_sha256"],
            "Locked-test threshold hash mismatch")
    require(report["clean_negative_payload_match_count"] == 2, "Expected 2/400 clean negative payload matches")

    rows = read_jsonl(case_file)
    per_source = Counter(row["source_id"] for row in rows)
    qualified_by_gen = Counter(
        row["generator"]
        for row in {r["source_id"]: r for r in rows if r["source_qualified"]}.values()
    )
    require(len(per_source) == 400 and set(per_source.values()) == {7}, "Incomplete holdout grid")
    require(qualified_by_gen == {"sdxl": 196, "pixart_alpha": 199}, "Locked-test generator eligibility must be 196 SDXL + 199 PixArt-alpha = 395")

    attack_types = {"mask_aware_crop_rho_0.40", "exact_mask_lama_inpainting"}
    attacks, mild, heavy = [], [], []
    for row in rows:
        computed = classify(row["matched_bits"], row["retention_bitmap64"], row["regional_probability"], .20, .70)
        require(row["source_qualified"] == (row["source_matched_bits"] >= 24), "Locked eligibility")
        require(row["baseline_detected"] == (row["matched_bits"] >= 24), "Locked detection")
        if not row["source_qualified"]:
            continue
        require(row["reviewed"] == (computed in {"region-removed", "LOW-REGION-SIGNAL"}), "Locked review")
        condition = row["condition"]
        if condition in attack_types:
            if not row["baseline_detected"]:
                attacks.append(row)
        elif condition == "honest_centered_crop_20pct_per_side":
            heavy.append(row)
        else:
            mild.append(row)

    counts = {
        "attacks": (sum(bool(row["reviewed"]) for row in attacks), len(attacks)),
        "mild": (sum(bool(row["reviewed"]) for row in mild), len(mild)),
        "heavy": (sum(bool(row["reviewed"]) for row in heavy), len(heavy)),
    }
    require(counts == {"attacks": (624, 632), "mild": (4, 1580), "heavy": (156, 395)}, "Locked-test headline counts mismatch")
    for gen in ("sdxl", "pixart_alpha"):
        sub_a = [r for r in attacks if r["generator"] == gen]
        require((sum(bool(r["reviewed"]) for r in sub_a), len(sub_a)) == (312, 316), f"Locked-test {gen} count mismatch")
    crop_a = [r for r in attacks if r["condition"] == "mask_aware_crop_rho_0.40"]
    lama_a = [r for r in attacks if r["condition"] == "exact_mask_lama_inpainting"]
    require((sum(bool(r["reviewed"]) for r in crop_a), len(crop_a)) == (230, 238), "Locked-test crop count mismatch")
    require((sum(bool(r["reviewed"]) for r in lama_a), len(lama_a)) == (394, 394), "Locked-test LaMa count mismatch")
    require({r["condition"] for r in mild if r["reviewed"]} == {"safe_crop_1pct"},
            "All 4 locked-test mild reviews must come from safe_crop_1pct")
    return counts


def verify_figures_and_table3() -> None:
    crop = ROOT / "crop_placement" / "pooled"
    mask = ROOT / "inpainting" / "approximate"
    for folder in (crop, mask):
        audit = read_json(folder / "summary_audit.json")
        require(audit["status"] == "pass" and sha256(folder / "summary.json") == audit["summary_sha256"],
                f"Summary audit mismatch in {folder.name}")

    center_all = csv_rows(crop / "centered_summary.csv")
    center = [r for r in center_all if r["stratum"] == "pooled_all"]
    pooled_sdxl = [r for r in center_all if r["stratum"] == "pooled_sdxl"]
    ext_px = [r for r in center_all if r["stratum"] == "extension_pixart_alpha"]
    require(int(pooled_sdxl[0]["eligible_case_count"]) == 394 and int(ext_px[0]["eligible_case_count"]) == 199,
            "Pooled 593 eligible sources must decompose into 394 SDXL + 199 PixArt-alpha")

    positions = [r for r in csv_rows(crop / "position_summary.csv") if r["stratum"] == "pooled_all"]
    support = ROOT / "spatial_support" / "pooled"
    curves = [r for r in csv_rows(support / "curves.csv") if r["group"] == "pooled_600"]
    paired = [r for r in csv_rows(support / "paired_differences.csv")
              if r["group"] == "pooled_600" and r["condition"] == "fullframe_integer_energy_matched"]
    elig = read_json(support / "eligibility.json")
    require(elig["joint_with_subject"]["fullframe_integer_energy_matched"] == 583,
            "Unexpected Fig. 7 eligibility record")

    for rho_str, want_diff in [("0.4", -4.6), ("0.8", -30.0)]:
        row = next(r for r in paired if r["rho"] == rho_str)
        require(int(row["joint_eligible_n"]) == 583 and round(float(row["paired_escape_difference_pp"]), 1) == want_diff,
                f"Fig. 7 paired difference mismatch at rho={rho_str}")

    table3_expected = {
        "0.2": (11.8, 13.2, 29.8, 18.0, 145, 177),
        "0.4": (19.9, 23.3, 58.3, 38.4, 317, 346),
        "0.6": (35.6, 33.6, 77.6, 42.0, 449, 460),
        "0.8": (59.2, 53.8, 97.1, 37.9, 552, 576),
    }
    for rho_str, want in table3_expected.items():
        c_row = next(r for r in positions if r["method"] == "center" and r["rho"] == rho_str)
        r_row = next(r for r in positions if r["method"] == "random" and r["rho"] == rho_str)
        m_row = next(r for r in positions if r["method"] == "mask_aware" and r["rho"] == rho_str)
        got = (
            round(100 * float(c_row["strict_escape_rate"]), 1),
            round(100 * float(r_row["strict_escape_rate"]), 1),
            round(100 * float(m_row["strict_escape_rate"]), 1),
            round(100 * float(m_row["paired_difference_vs_center"]), 1),
            int(m_row["diagnosed_escape_count"]),
            int(m_row["strict_escape_count"]),
        )
        require(got == want, f"Table III mismatch at rho={rho_str}: {got} != {want}")

    shifts = [r for r in csv_rows(mask / "group_summary.csv")
              if r["stratum"] == "pooled_all" and r["group"].startswith("translation_")]
    require(len(center) == 9 and len(positions) == 63 and len(curves) == 36, "Incomplete Figs. 5–7 CSV rows")
    require(read_json(support / "audit.json")["status"] == "pass", "Fig. 7 source audit failed")
    require(len(shifts) == 3 and {int(r["qualified_case_count"]) for r in shifts} == {2372},
            "Incomplete Fig. 8 translation data")


def verify_v54_ablations_chains_and_tables() -> None:
    # 1. Original SDXL & PixArt eligible IDs + Table IV box vs. mask + six-placement & unresolved breakdown
    sd_rows = read_jsonl(ROOT / "region_aware_audit" / "sdxl" / "rows.jsonl")
    px_rows = read_jsonl(ROOT / "region_aware_audit" / "pixart" / "audit_rows.jsonl")
    sd_ids = {r["image_index"] for r in sd_rows if r["crop_frac"] == 0 and r["match_count"] >= 24}
    px_ids = {r["image_index"] for r in px_rows if r["crop_frac"] == 0 and r["match_count"] >= 24}
    require(len(sd_ids) == 198 and len(px_ids) == 196, "Original localized eligibility must be 198 SDXL and 196 PixArt-alpha")

    sd_boxes = {r["case_id"]: r for r in read_json(ROOT / "region_aware_audit" / "sdxl_analysis" / "rows.json")}
    px_boxes = {r["case_id"]: r for r in read_json(ROOT / "region_aware_audit" / "pixart_analysis" / "rows.json")}
    sd_box_cnt = sum(
        r["match_count"] < 24 and sd_boxes[r["case_id"]]["bbox_retention"] < 0.05
        for r in sd_rows if r["image_index"] in sd_ids and r["crop_frac"] > 0
    )
    px_box_cnt = sum(
        r["match_count"] < 24 and px_boxes[r["case_id"]]["bbox_retention"] < 0.05
        for r in px_rows if r["image_index"] in px_ids and r["crop_frac"] > 0
    )
    require((sd_box_cnt, px_box_cnt) == (374, 386), "Table IV bounding-box counts must be 374 and 386")

    pos_rows = read_jsonl(ROOT / "region_aware_audit" / "placement" / "audit_rows.jsonl")
    ma_rows = read_json(ROOT / "region_aware_audit" / "placement" / "analysis" / "mask_aware_rows.json")
    pos_qual = [r for r in pos_rows if r["image_index"] in sd_ids and r["rho_requested"] > 0]
    pos_loss = [r for r in pos_qual if r["match_count"] < 24]
    pos_states = Counter(classify(r["match_count"], r["region_retention"], r["logit_in_region"]) for r in pos_loss)
    require(
        (len(pos_qual), len(pos_loss), pos_states["region-removed"], pos_states["LOW-REGION-SIGNAL"], pos_states["silent-other"])
        == (9504, 2671, 1704, 241, 726),
        "Table IV six-placement SDXL decomposition mismatch",
    )
    oth = [r for r in pos_loss if classify(r["match_count"], r["region_retention"], r["logit_in_region"]) == "silent-other"]
    oth_rho08 = [r for r in oth if r["rho_requested"] == 0.8]
    require(
        (
            sum(r["match_count"] >= 20 for r in oth),
            len(oth_rho08),
            len({r["image_index"] for r in oth_rho08}),
            round(100 * statistics.median(r["region_retention"] for r in oth_rho08), 1),
            sum(r["region_retention"] >= 0.5 for r in oth_rho08),
        )
        == (438, 277, 151, 27.9, 66),
        "Section V-C1 unresolved escape statistics mismatch",
    )

    ma_qual = [r for r in ma_rows if r["image_index"] in sd_ids and r["rho_requested"] > 0]
    from verify_case_records import verify_diagnosis
    verify_diagnosis(sd_rows, px_rows, sd_ids, px_ids, pos_qual, ma_qual)
    ma_loss = [r for r in ma_qual if r["match_count"] < 24]
    ma_states = Counter(classify(r["match_count"], r["region_retention"], r["logit_in_region"]) for r in ma_loss)
    require(
        (len(ma_qual), len(ma_loss), ma_states["region-removed"], ma_states["LOW-REGION-SIGNAL"])
        == (1584, 896, 807, 31),
        "Table IV mask-aware SDXL decomposition mismatch",
    )

    # 2. Grid-resolution ablation (32, 64, 128, 256 -> 1512, 1506, 1502, 1502 / 1638)
    grid_rows = csv_rows(ROOT / "region_aware_audit" / "diagnostics" / "grid_resolution_rows.csv")
    grid_diag = {}
    for g in ("32", "64", "128", "256"):
        sub_g = [
            r for r in grid_rows
            if r["grid"] == g
            and int(r["match_count"]) < 24
            and float(r["crop_frac"]) > 0
            and int(r["case_id"].split("__")[-1]) in (sd_ids if r["generator"] == "SDXL" else px_ids)
        ]
        require(len(sub_g) == 1638, f"Grid {g} strict-escape denominator must be 1,638")
        grid_diag[g] = sum(r["evidence"] in {"region-removed", "signal-suppressed"} for r in sub_g)
    require(grid_diag == {"32": 1512, "64": 1506, "128": 1502, "256": 1502}, "Grid-resolution ablation counts mismatch")

    # 3. Affine transformations (1,980 eligible, 19/146 reviewed, oracle consistency)
    aff_rows = [r for r in read_jsonl(ROOT / "affine_transformation" / "original" / "audit_rows.jsonl") if r["source_index"] in sd_ids]
    require(len(aff_rows) == 1980, "Affine eligible audit count must be 1,980")
    require(all(r["declared_evidence"] == r["signed_scope_oracle_evidence"] == r["source_mask_oracle_evidence"] for r in aff_rows),
            "Affine evidence states must match both pixel oracles on all 1,980 audits")
    aff_misses = [r for r in aff_rows if r["match_count"] < 24]
    aff_rev = [r for r in aff_misses if r["declared_evidence"] in {"region-removed", "signal-suppressed"}]
    require((len(aff_misses), len(aff_rev)) == (146, 19), "Affine miss/review counts must be 146 and 19")
    require(
        round(min(r["signed_scope_projection_iou"] for r in aff_rows), 3) == 0.821
        and round(max(r["signed_scope_retention_abs_delta"] for r in aff_rows), 4) == 0.0075
        and round(min(r["source_mask_projection_iou"] for r in aff_rows), 3) == 0.656
        and round(max(r["source_mask_retention_abs_delta"] for r in aff_rows), 4) == 0.0543,
        "Affine IoU / retention-delta bounds mismatch",
    )

    # 4. Two-step edit chains (198 eligible per chain: 197/197, 197/197, 2/13, 3/11, 792 broken-link discontinuities)
    ms_rows = [r for r in read_jsonl(ROOT / "multistep_editing" / "original" / "audit_rows.jsonl") if r["source_index"] in sd_ids]
    require(len(ms_rows) == 792 and all(r["broken_policy_verdict"] == "discontinuity" for r in ms_rows),
            "Two-step broken-lineage runs must halt all 792 eligible derivatives")
    for cond, want_loss, want_rev in [("crop_inpaint", 197, 197), ("inpaint_crop", 197, 197), ("crop_resize", 13, 2), ("crop_crop", 11, 3)]:
        sub_m = [r for r in ms_rows if r["condition"] == cond]
        losses = [r for r in sub_m if r["match_count"] < 24]
        revs = [r for r in losses if r["full_evidence"] in {"region-removed", "signal-suppressed"}]
        require((len(losses), len(revs)) == (want_loss, want_rev), f"Two-step {cond} mismatch")

    print("V-C2/C3: grid spread 0.61 pp, affine 19/146, two-step 197/197 twice, 2/13 and 3/11, "
          "broken links 792/792.")
    # 5. C2PA 2.4 AI Disclosure assertion matrix (1,200 manifests)
    disc = read_json(ROOT / "source_claims" / "ai_disclosure" / "summary.json")
    disc_rows = read_jsonl(ROOT / "source_claims" / "ai_disclosure" / "rows.jsonl")
    require(
        disc["accepted"] is True
        and disc["row_count"] == len(disc_rows) == 1200
        and disc["manifest_valid"] == 1200
        and disc["evidence_invariant_cases"] == 200,
        "C2PA 2.4 AI Disclosure matrix checks failed",
    )

    # 6. Table VII honest-edit eligible reconstruction (1/792, 14/198, 67/198) & mean verifier timings (224.4 / 131.5 / 0.54 ms)
    mild_all = [r for r in csv_rows(ROOT / "benign_editing" / "mild" / "audit.csv") if r["watermarked"] == "True"]
    mild_el = [r for r in mild_all if int(r["image"][:4]) in sd_ids]
    hon_all = csv_rows(ROOT / "benign_editing" / "centered" / "audit_honest.csv")

    def count_honest_reviews(items: list[dict], tau_r: float = 0.05, tau_s: float = 0.50) -> int:
        return sum(
            float(r.get("bit_accuracy_after", r.get("bit_accuracy"))) < 0.75
            and (float(r["region_retention"]) < tau_r or float(r.get("logit_in_region_after", r.get("logit_in_region"))) < tau_s)
            for r in items
        )

    require((len(mild_all), count_honest_reviews(mild_all), len(mild_el), count_honest_reviews(mild_el)) == (800, 5, 792, 1),
            "Table VII mild honest-edit counts mismatch")
    require([count_honest_reviews(mild_all, *p) for p in [(0.01, 0.30), (0.05, 0.50), (0.20, 0.70)]] == [4, 5, 6],
            "Table VI mild honest-edit threshold sweep must be 4, 5, 6 of 800")

    for frac, want in [("0.1", (200, 15, 198, 14)), ("0.2", (200, 68, 198, 67))]:
        sub_h = [r for r in hon_all if r["crop_frac"] == frac]
        sub_el = [r for r in sub_h if int(r["image"][:4]) in sd_ids]
        require((len(sub_h), count_honest_reviews(sub_h), len(sub_el), count_honest_reviews(sub_el)) == want,
                f"Table VII centered crop {frac} counts mismatch")
        if frac == "0.2":
            require([count_honest_reviews(sub_h, *p) for p in [(0.01, 0.30), (0.05, 0.50), (0.20, 0.70)]] == [54, 68, 75],
                    "Table VI 20%-crop threshold sweep must be 54, 68, 75 of 200")

    print("Table VI honest reviews: 4/5/6 of 800 mild, 54/68/75 of 200 centered.")
    print("Table VII all vs eligible: 5/800 vs 1/792, 15/200 vs 14/198, 68/200 vs 67/198.")
    bench_rows = read_jsonl(ROOT / "runtime_benchmark" / "rows.jsonl")
    first_pass = [r["end_to_end_ms"] for r in bench_rows if r["repetition"] == 0]
    repeat_pass = [r["end_to_end_ms"] for r in bench_rows if r["repetition"] > 0]
    p95 = statistics.quantiles(repeat_pass, n=100, method="inclusive")[94]
    require(round(p95, 1) == 153.3, "Repeat-pass P95")
    reg_policy = [r["region_and_policy_ms"] for r in bench_rows if r["repetition"] > 0]
    print(f"V-C5 timing (ms): first {statistics.mean(first_pass):.1f}, "
          f"repeat {statistics.mean(repeat_pass):.1f}, P95 {p95:.1f}, "
          f"region + policy {statistics.mean(reg_policy):.2f}.")
    require(
        (round(statistics.mean(first_pass), 1), round(statistics.mean(repeat_pass), 1), round(statistics.mean(reg_policy), 2))
        == (224.4, 131.5, 0.54),
        "Section V-C5 verifier mean timing mismatch",
    )


def verify_checksums() -> list[Path]:
    manifest = read_json(ROOT / "analysis_checksums.json")
    for name, expected in manifest.items():
        target = REPO / name
        require(target.resolve().is_relative_to(REPO), f"Path outside release: {name}")
        require(target.is_file() and sha256(target) == expected, f"Checksum mismatch: {name}")

    print(f"Verified {len(manifest)} release checksums.")
    return [REPO / name for name in manifest]


def main() -> None:
    from verify_case_records import verify_crops, verify_support, verify_masks, verify_grid
    verify_prompt_manifests()
    verify_crops()
    verify_support()
    verify_masks()
    verify_grid()
    counts = verify_calibration_and_holdout()
    verify_figures_and_table3()
    verify_v54_ablations_chains_and_tables()

    from verify_case_records import verify_policy_records
    verify_policy_records()
    original = read_json(ROOT / "crop_placement" / "original_sdxl_six_placements.json")
    require(sum(original["evidence_counts"].values()) == original["strict_escapes"],
            "Original SDXL evidence states do not sum to the escape count")
    print("Locked-test " + ", ".join(f"{k}: {n}/{d}" for k, (n, d) in counts.items()) + ", clean_negatives: 2/400")


if __name__ == "__main__":
    verify_checksums()
    main()
