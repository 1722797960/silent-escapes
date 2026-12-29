"""Recompute pooled figures from exported scalar observations. No image/model I/O."""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict

from verify_experiment_results import ROOT, DATA, csv_rows, read_json, read_jsonl, require, sha256

CASES = ROOT / "case_records"
ORDER = ("left", "right", "top", "bottom")


def check_fields(reference, **metrics):
    for field, value in metrics.items():
        recorded = reference[field]
        require(math.isclose(float(recorded), value, abs_tol=1e-10),
                f"{field}: calculated {value}, archived {recorded} in {reference}")


def pooled(path, label="stratum", name="pooled_all"):
    return [r for r in csv_rows(ROOT / path) if r[label] == name]


def insert(mapping, key, value):
    require(key not in mapping, f"Duplicate observation {key}")
    mapping[key] = value


def verify_crops():
    cfg_dir = ROOT.parent / "configs" / "reproduction"
    for file in ("pooled_crop", "pooled_crop_verified", "expanded_grid", "spatial_support_integer",
                 "spatial_support_native"):
        config = read_json(cfg_dir / (file + ".json"))
        for k, v in config.items():
            if k.endswith("_sha256") and k[:-7] in config:
                require(sha256(ROOT.parent / config[k[:-7]]) == v, f"Reproduction config: {file} {k}")
    centered, placed = {}, {}
    for r in read_json(ROOT / "centered_cropping/sdxl/detection.json")["rows"]:
        insert(centered, (r["image"], float(r["crop_frac"])), round(32 * r["bit_accuracy"]))
    for r in read_jsonl(ROOT / "crop_placement/original/audit_rows.jsonl"):
        insert(placed, (r["input_image"], float(r["rho_requested"]), r["method"]),
               (round(32 * r["bit_accuracy"]), r["region_retention"], r["logit_in_region"]))
    require((len(centered), len(placed)) == (1800, 10800), "Original crop grid")
    extension = {}
    for r in csv_rows(CASES / "crop_extension.csv"):
        sid = r["source_id"]
        qualified = bool(int(r["eligible"]))
        require(extension.setdefault(sid, qualified) == qualified, f"Inconsistent eligibility of {sid}")
        level, bits = float(r["severity"]), int(r["matched_bits"])
        if r["family"] == "centered_per_side":
            insert(centered, (sid, level), bits)
        else:
            require(r["family"] == "removed_area", "Unknown crop family")
            insert(placed, (sid, level, r["method"]), (bits, float(r["retention"]), float(r["probability"])))
    sources = {s for s, c in centered if c == 0}
    eligible = {s for s in sources if centered[s, 0] >= 24}
    require((len(sources), len(extension), len(eligible), len(centered), len(placed)) ==
            (600, 400, 593, 5400, 32400), "Crop cohort size")
    require(all((s in eligible) == q for s, q in extension.items()), "Crop eligibility")
    require(all(placed[s, 0, "center"][0] == centered[s, 0] for s in sources), "No-edit mismatch")
    center_rows = pooled("crop_placement/pooled/centered_summary.csv")
    require(len({float(r["severity"]) for r in center_rows}) == 9, "Centered curve")
    for r in center_rows:
        c = float(r["severity"])
        bits = [centered[s, c] for s in sources]
        hits = sum(b >= 24 for b in bits)
        losses = sum(centered[s, c] < 24 for s in eligible)
        check_fields(r, case_count=len(bits), eligible_case_count=len(eligible),
                     detection_count=hits, detection_rate=hits / len(bits),
                     strict_escape_count=losses, strict_escape_rate=losses / len(eligible),
                     bit_accuracy_mean=statistics.mean(bits) / 32)
    for s in sources:
        for k in range(9):
            rho = k / 10
            # No detector observation enters the placement decision. min keeps the first tie.
            choice = min((placed[s, rho, m] for m in ORDER), key=lambda z: z[1])
            insert(placed, (s, rho, "mask_aware"), choice)
    position_rows = pooled("crop_placement/pooled/position_summary.csv")
    require(len({(r["method"], float(r["rho"])) for r in position_rows}) == 63, "Placement grid")
    report = {}
    for r in position_rows:
        rho, method = float(r["rho"]), r["method"]
        trials = [placed[s, rho, method] for s in eligible]
        misses = [x for x in trials if x[0] < 24]
        diagnoses = sum(retention < .05 or prob < .50 for _, retention, prob in misses)
        diff = sum(int(placed[s, rho, method][0] < 24) - int(placed[s, rho, "center"][0] < 24)
                   for s in eligible)
        n = len(trials)
        check_fields(r, eligible_case_count=n, strict_escape_count=len(misses),
                     strict_escape_rate=len(misses)/n, review_count=diagnoses,
                     diagnosed_escape_count=diagnoses, review_rate=diagnoses/n,
                     paired_difference_vs_center=diff/n)
        if misses:
            check_fields(r, diagnosed_among_escapes_rate=diagnoses/len(misses))
        report[rho, method] = len(misses), diagnoses
    center = report[.4, "center"][0]
    lost, reviewed = report[.4, "mask_aware"]
    require((center, lost, reviewed) == (118, 346, 317), "Table III at rho=.40")
    print(f"Figs. 5-6 / Table III: 9 centered and 63 placement points. At 0.40: "
          f"{center/593:.1%} vs {lost/593:.1%}, paired +{100*(lost-center)/593:.1f} pp, {reviewed}/{lost} diagnosed.")


def verify_support():
    registry = read_json(DATA / "metadata/spatial_support_registry.json")["sources"]
    members = {r["source_id"]: r["cohort"] for r in registry}
    require(len(registry) == len(members) == 600, "Fig. 7 source registry")
    cases = {}
    for r in csv_rows(CASES / "spatial_support.csv"):
        key = r["source_id"], r["condition"], float(r["rho"])
        bits = int(r["matched_bits"])
        require(members[key[0]] == r["cohort"] and (bits >= 24) == bool(int(r["detected"])),
                f"Invalid support row {key}")
        insert(cases, key, bits)
    require(len(cases) == 21600, "Fig. 7 input grid")
    curves = pooled("spatial_support/pooled/curves.csv", "group", "pooled_600")
    paired = pooled("spatial_support/pooled/paired_differences.csv", "group", "pooled_600")
    require(len({(r["condition"], r["rho"]) for r in curves}) == 36 and
            len({(r["condition"], r["rho"]) for r in paired}) == 27, "Fig. 7 points")
    subject = "subject_region"
    matched = "fullframe_integer_energy_matched"
    elig = {c: {s for s in members if cases[s, c, 0] >= 24} for c in {r["condition"] for r in curves}}
    require({c: len(v) for c, v in elig.items()} == read_json(
        ROOT / "spatial_support/pooled/eligibility.json")["support_eligible"], "Fig. 7 eligibility")
    for r in curves:
        c, rho = r["condition"], float(r["rho"])
        bits = [cases[s, c, rho] for s in elig[c]]
        misses = sum(b < 24 for b in bits)
        raw = sum(cases[s, c, rho] < 24 for s in members)
        check_fields(r, all_n=len(members), raw_escape_n=raw, raw_escape_rate_pct=100*raw/len(members),
                     eligible_n=len(bits), strict_escape_n=misses, strict_escape_rate_pct=100*misses/len(bits),
                     eligible_bit_accuracy_mean=statistics.mean(bits)/32)
    differences = {}
    for r in paired:
        c, rho = r["condition"], float(r["rho"])
        common = elig[c] & elig[subject]
        delta = sum(int(cases[s, c, rho] < 24) - int(cases[s, subject, rho] < 24) for s in common)
        pp = 100 * delta / len(common)
        check_fields(r, joint_eligible_n=len(common), paired_escape_difference_pp=pp)
        differences[c, rho] = pp
    n = len(elig[matched] & elig[subject])
    require(n == 583, "Fig. 7 paired sources")
    print(f"Fig. 7: 36 points and 27 paired differences. Matched vs subject, n={n}: "
          f"{differences[matched,.4]:.1f} pp at 0.40 and {differences[matched,.8]:.1f} pp at 0.80.")


def verify_masks():
    by_condition = defaultdict(dict)
    before = {}
    for r in read_jsonl(CASES / "edit_masks.jsonl"):
        s, b = r["source_id"], r["source_matched_bits"]
        require(before.setdefault(s, b) == b, f"Pre-edit bits disagree for {s}")
        insert(by_condition[r["condition"]], s, r)
    require(len(before) == 600 and len(by_condition) == 21 and
            all(set(rows) == set(before) for rows in by_condition.values()), "Fig. 8 input grid")
    eligible = {s for s, b in before.items() if b >= 24}
    require(len(eligible) == 593, "Fig. 8 eligibility")
    totals = {}
    for kind, num in (("condition", 21), ("group", 5)):
        rows = pooled(f"inpainting/approximate/{kind}_summary.csv")
        require(len({r[kind] for r in rows}) == num, "Fig. 8 summary size")
        for r in rows:
            names = [r[kind]] if kind == "condition" else r["conditions"].split(";")
            trials = [by_condition[name][s] for name in names for s in eligible]
            losses = [t for t in trials if t["matched_bits"] < 24]
            reviews = sum(t["regional_probability"] < .50 for t in losses)
            n = len(trials)
            check_fields(r, source_count=len(before), qualified_source_count=len(eligible),
                         qualified_case_count=n, message_escape_count=len(losses),
                         evidence_review_count=reviews, silent_other_count=len(losses)-reviews,
                         message_escape_rate=len(losses)/n, evidence_review_rate=reviews/n)
            totals[r[kind]] = len(losses), reviews, n
    require(totals["exact"] == (591, 591, 593) and totals["erode_r08"] == (286, 176, 593)
            and totals["dilation_all"] == (2361, 2360, 2372), "Fig. 8 key conditions")
    print("Fig. 8: 21 masks and 5 groups. Losses/reviews: exact 591/591, erosion 8 px 286/176, "
          "four dilation radii 2361/2360 over 2372 edits.")


def verify_grid():
    base = ROOT / "calibration"
    cases = read_jsonl(base / "calibration_cases.jsonl")
    subset = set((DATA / "metadata/calibration_without_overlap.txt").read_text().split())
    for filename, n in (("selected_thresholds.json", 193), ("without_overlap.json", 191)):
        report = read_json(base / filename)
        selected = [r for r in cases if r["source_qualified"] and
                    (n == 193 or r["source_id"] in subset)]
        attacks = [r for r in selected if r["condition"].startswith(("mask_", "exact_"))
                   and r["matched_bits"] < 24]
        mild = [r for r in selected if r["condition"].startswith(("identity", "jpeg", "resize", "safe_"))]
        heavy = [r for r in selected if r["condition"].startswith("honest_")]
        require(len(heavy) == n and len(mild) == 4*n, "Calibration population")
        feasible = []
        seen = set()
        for cell in report["candidate_grid"]:
            floor, threshold = cell["retention_floor"], cell["regional_probability_threshold"]
            seen.add((floor, threshold))

            def flagged(r):
                return r["matched_bits"] < 24 and (r["retention_bitmap64"] < floor or
                                                   r["regional_probability"] < threshold)

            hits, low, high = [sum(map(flagged, cohort)) for cohort in (attacks, mild, heavy)]
            check_fields(cell, attack_silent_escape_count=len(attacks), attack_diagnosed_count=hits,
                         attack_diagnosis_rate=hits/len(attacks), mild_case_count=len(mild),
                         mild_review_count=low, mild_review_rate=low/len(mild),
                         heavy_case_count=len(heavy), heavy_review_count=high,
                         heavy_review_rate=high/len(heavy))
            if low/len(mild) <= .01:
                feasible.append((-hits, low, floor, threshold))
        require(seen == {(r, s) for r in (.01, .05, .10, .20) for s in (.30, .50, .70)}
                and len(feasible) == 12 and min(feasible)[2:] == (.20, .70), "Calibration selection")
    print("Table V: 12 threshold pairs, 193/200 and 191/198 eligible. Both select (0.20, 0.70).")


def verify_diagnosis(sd_rows, px_rows, sd_ids, px_ids, pos_qual, ma_qual):
    # Resample the sources, not their correlated edit rows. The index matrix
    # is independent of outcomes and generated with the published NumPy seed.
    cfg = read_json((ROOT.parent / "configs") / "experiments/provenance_placement_cohort.json")
    draws = CASES / "source_draws.csv"
    indexed = {s: [0, 0] for s in sorted(sd_ids)}
    for r in pos_qual:
        if r["match_count"] < 24:
            pair = indexed[r["image_index"]]
            pair[0] += 1
            pair[1] += int(r["region_retention"] < .05 or r["logit_in_region"] < .5)
    totals = list(indexed.values())
    estimates = []
    with draws.open(encoding="ascii", newline="") as handle:
        for line in csv.reader(handle):
            indices = list(map(int, line))
            require(len(indices) == len(totals) and min(indices) >= 0 and max(indices) < len(totals),
                    "Source resampling indices")
            denom, num = 0, 0
            for i in indices:
                a, b = totals[i]
                denom += a
                num += b
            estimates.append(num/denom)
    require(len(estimates) == cfg["bootstrap_replicates"] == 2000 and
            cfg["bootstrap_seed"] == 20261006, "C1 bootstrap configuration")
    pct = statistics.quantiles(estimates, n=1000, method="inclusive")
    ci = [round(pct[k]*100, 1) for k in (24, 974)]
    require(ci == [70.1, 75.7], f"Table IV source-level CI: {ci}")
    n, hits = map(sum, zip(*totals))
    print(f"Table IV: six placements {hits}/{n} ({hits/n:.1%}), 95% CI {ci}.")
    recorded = {r["cohort"]: tuple(int(r[k]) for k in
                ("denominator", "review_001_030", "review_005_050", "review_020_070"))
                for r in csv_rows(CASES / "table_vi.csv")}
    require(len(recorded) == 5 and recorded["Mild"] == (800, 4, 5, 6) and
            recorded["Heavy"] == (200, 54, 68, 75), "Table VI stored honest counts")
    for label, rows, ids, expected, removed in (
        ("SDXL", sd_rows, sd_ids, (734, 605, 670, 711), 569),
        ("PixArt", px_rows, px_ids, (904, 777, 836, 886), 610),
        ("Mask-aware", ma_qual, sd_ids, (896, 781, 838, 883), 807),
    ):
        lost = [x for x in rows if x["image_index"] in ids and x["match_count"] < 24 and
                x.get("crop_frac", x.get("rho_requested")) > 0]
        rates = [sum(x["region_retention"] < r or x["logit_in_region"] < s for x in lost)
                 for r, s in ((.01, .30), (.05, .50), (.20, .70))]
        require((len(lost), *rates) == expected == recorded[label] and
                sum(x["region_retention"] < .05 for x in lost) == removed, f"Tables IV/VI: {label}")
        print(f"Tables IV/VI: {label}, n={len(lost)}, " + " / ".join(f"{x/len(lost):.1%}" for x in rates))
    inp = csv_rows(ROOT / "inpainting/exact/audit.csv")
    lost = [r for r in inp if int(r["image"][:4]) in sd_ids and float(r["bit_accuracy_after"]) < .75]
    crop_example = next(r for r in pos_qual if r["case_id"] == "c1_0005_top_rho050")
    mask_example = next(r for r in lost if r["image"].startswith("0062_"))
    require(round(crop_example["region_retention"] * 100, 2) == .38 and
            crop_example["match_count"] == 17 and float(mask_example["bit_accuracy_after"]) == 10/32 and
            round(float(mask_example["logit_in_region_before"]), 4) == .9640 and
            round(float(mask_example["logit_in_region_after"]), 4) == .0002, "Fig. 2 examples")
    require(len(lost) == 197 and all(float(r["region_retention"]) == 1 and
            float(r["logit_in_region_after"]) < .50 for r in lost), "Exact-mask LaMa")
    print("Table IV: exact LaMa 197/198 escapes, 197/197 diagnosed.")


def verify_policy_records():
    records = read_jsonl(ROOT / "source_claims/manifest_matrix/rows.jsonl")
    grouped = defaultdict(dict)
    for row in records:
        require(row["manifest_valid"], "Invalid signed record in the 8,000-row matrix")
        insert(grouped[row["base_case_id"]], row["condition"], row)
    require(len(grouped) == 1600, "Manifest case count")
    shifts = 0
    for group in grouped.values():
        cut = group.pop("cut-chain-fresh-root")
        require(cut["policy_verdict"] == "discontinuity" and len(group) == 4 and
                len({r["evidence"] for r in group.values()}) == 1, "Manifest policy invariants")
        shifts += len({r["policy_verdict"] for r in group.values()}) > 1
    require(shifts == 1167, "Disclosure-dependent verdicts")
    geo = read_jsonl(ROOT / "geometry_declaration/stress_test/rows.jsonl")
    adaptive = [r for r in geo if r["condition"] == "adaptive-high-logit"]
    reviews = {"region-removed", "signal-suppressed"}
    before = {r["base_case_id"] for r in adaptive if r["baseline_evidence"] in reviews}
    after = {r["base_case_id"] for r in adaptive if r["evidence"] in reviews}
    require((len(geo), len(adaptive), sum(r["baseline_evidence"] != r["evidence"] for r in adaptive),
             len(before), len(after), len(before-after), len(after-before)) ==
            (2400, 400, 158, 170, 168, 4, 2), "Declared-geometry transitions")
    trust = read_jsonl(ROOT / "geometry_declaration/editor_trust/rows.jsonl")
    verdicts = Counter(r["policy_verdict"] for r in trust if r["editor_trust"] == "untrusted-editor")
    require(verdicts == {"review-untrusted-geometry": 1600, "geometry-rejected": 800}, "Editor trust")
    print(f"V-C3/C4: {len(records)} signed records, {shifts} policy changes, 1200 disclosure records. "
          f"Geometry: {len(geo)} rows, {len(before)} -> {len(after)} reviews, 1600 untrusted referrals.")
