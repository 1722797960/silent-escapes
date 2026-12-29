#!/usr/bin/env python3
"""Build traceable Stage-3 reporting artifacts for manuscript v49.

The script reads only accepted Stage-3 audit rows. It does not modify the
manuscript or any experiment output. Tables and figures are derived from
per-asset rows so that every reported count can be recomputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


BLUE = "#0057B8"
BLACK = "#111111"
GRAY = "#B8B8B8"
LIGHT = "#E8E8E8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    return parser.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return (center - half, center + half)


def cluster_bootstrap_rate(
    frame: pd.DataFrame,
    outcome: str,
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    grouped = frame.groupby("source_index")[outcome].agg(["sum", "count"])
    successes = grouped["sum"].to_numpy(dtype=float)
    totals = grouped["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(grouped), size=(iterations, len(grouped)))
    rates = successes[sample].sum(axis=1) / totals[sample].sum(axis=1)
    low, high = np.quantile(rates, [0.025, 0.975])
    return float(low), float(high)


def pct(value: float) -> float:
    return round(100.0 * float(value), 3)


def condition_summary(frame: pd.DataFrame, condition: str) -> dict:
    part = frame.loc[frame["condition"] == condition]
    n = len(part)
    escapes = int(part["message_escape"].sum())
    reviews = int(part["evidence_review"].sum())
    silent = int(part["silent_other"].sum())
    e_ci = wilson(escapes, n)
    r_ci = wilson(reviews, n)
    return {
        "condition": condition,
        "n": n,
        "message_escapes": escapes,
        "message_escape_rate_pct": pct(escapes / n),
        "message_escape_ci95_low_pct": pct(e_ci[0]),
        "message_escape_ci95_high_pct": pct(e_ci[1]),
        "evidence_reviews": reviews,
        "evidence_review_rate_pct": pct(reviews / n),
        "evidence_review_ci95_low_pct": pct(r_ci[0]),
        "evidence_review_ci95_high_pct": pct(r_ci[1]),
        "silent_other": silent,
        "silent_other_rate_pct": pct(silent / n),
    }


def grouped_summary(
    frame: pd.DataFrame,
    label: str,
    conditions: Iterable[str],
    *,
    iterations: int,
    seed: int,
) -> dict:
    conditions = list(conditions)
    part = frame.loc[frame["condition"].isin(conditions)].copy()
    n = len(part)
    e_low, e_high = cluster_bootstrap_rate(
        part, "message_escape", iterations=iterations, seed=seed
    )
    r_low, r_high = cluster_bootstrap_rate(
        part, "evidence_review", iterations=iterations, seed=seed + 1
    )
    return {
        "group": label,
        "conditions": ";".join(conditions),
        "sources": int(part["source_index"].nunique()),
        "condition_assets": n,
        "message_escapes": int(part["message_escape"].sum()),
        "message_escape_rate_pct": pct(part["message_escape"].mean()),
        "message_escape_cluster_ci95_low_pct": pct(e_low),
        "message_escape_cluster_ci95_high_pct": pct(e_high),
        "evidence_reviews": int(part["evidence_review"].sum()),
        "evidence_review_rate_pct": pct(part["evidence_review"].mean()),
        "evidence_review_cluster_ci95_low_pct": pct(r_low),
        "evidence_review_cluster_ci95_high_pct": pct(r_high),
        "silent_other": int(part["silent_other"].sum()),
        "silent_other_rate_pct": pct(part["silent_other"].mean()),
        "median_mask_iou": round(float(part["mask_iou"].median()), 4)
        if "mask_iou" in part
        else math.nan,
        "median_signed_region_coverage": round(
            float(part["signed_region_coverage"].median()), 4
        )
        if "signed_region_coverage" in part
        else math.nan,
    }


def save_figure(fig: plt.Figure, output: Path, stem: str) -> list[Path]:
    pdf = output / f"{stem}.pdf"
    png = output / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf, png]


def nearest_median(frame: pd.DataFrame, column: str) -> pd.Series:
    median = frame[column].median()
    index = (frame[column] - median).abs().idxmin()
    return frame.loc[index]


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    repo = Path(__file__).resolve().parents[2]
    result_root = repo / "artifacts/transforms"
    mask_dir = repo / "results/inpainting/original_mask_variants"
    affine_dir = repo / "results/affine_transformation/original"
    multi_dir = repo / "results/multistep_editing/original"

    mask = pd.read_json(mask_dir / "audit_rows.jsonl", lines=True)
    affine = pd.read_json(affine_dir / "audit_rows.jsonl", lines=True)
    multi = pd.read_json(multi_dir / "audit_rows.jsonl", lines=True)
    mask_source_summary = json.loads((mask_dir / "audit_summary.json").read_text(encoding="utf-8"))
    affine_source_summary = json.loads((affine_dir / "audit_summary.json").read_text(encoding="utf-8"))
    multi_source_summary = json.loads((multi_dir / "audit_summary.json").read_text(encoding="utf-8"))

    eligibility_path = (
        repo
        / "results/centered_cropping/verified_sdxl/rows.jsonl"
    )
    zero_crop = pd.read_json(eligibility_path, lines=True)
    zero_crop = zero_crop.loc[zero_crop["crop_frac"] == 0].copy()
    if len(zero_crop) != 200 or zero_crop["image_index"].nunique() != 200:
        raise RuntimeError("Eligibility source does not contain one zero-crop row per source")
    zero_crop["eligible_source"] = (
        zero_crop["match_count"] >= zero_crop["required_matches"]
    )
    eligible_sources = set(
        zero_crop.loc[zero_crop["eligible_source"], "image_index"].astype(int)
    )
    excluded_sources = sorted(set(range(200)) - eligible_sources)
    if len(eligible_sources) != 198 or excluded_sources != [46, 117]:
        raise RuntimeError("Unexpected strict-eligibility cohort")

    parent_index = json.loads(
        (mask_dir / "parents/index.json").read_text(encoding="utf-8")
    )
    parent_keys = {
        int(row["source_index"]): row["source_pixel_key"] for row in parent_index["rows"]
    }
    zero_keys = {
        int(row.image_index): row.pixel_cache_key for row in zero_crop.itertuples()
    }
    if parent_keys != zero_keys:
        raise RuntimeError("Eligibility rows and Stage-3 parents do not identify the same pixels")

    mask["message_escape"] = mask["match_count"] < 24
    mask["evidence_review"] = mask["policy_verdict"].str.startswith("review-")
    mask["silent_other"] = mask["policy_verdict"].eq("silent-other")
    affine["message_escape"] = affine["match_count"] < 24
    affine["evidence_review"] = affine["policy_verdict"].str.startswith("review-")
    affine["silent_other"] = affine["policy_verdict"].eq("silent-other")
    multi["message_escape"] = multi["match_count"] < 24
    multi["evidence_review"] = multi["full_policy_verdict"].str.startswith("review-")
    multi["silent_other"] = multi["full_policy_verdict"].eq("silent-other")
    for frame in (mask, affine, multi):
        frame["eligible_source"] = frame["source_index"].isin(eligible_sources)

    if len(mask) != 4200 or len(affine) != 2000 or len(multi) != 800:
        raise RuntimeError("Unexpected Stage-3 row count")
    if not mask["checks"].map(lambda x: x["manifest_valid"]).all():
        raise RuntimeError("Mask manifest validation failure")
    if not affine["checks"].map(lambda x: x["manifest_valid"]).all():
        raise RuntimeError("Affine manifest validation failure")
    if not multi["checks"].map(lambda x: x["full_manifest_valid"]).all():
        raise RuntimeError("Multistep full-manifest validation failure")
    if not multi["checks"].map(lambda x: x["broken_manifest_valid"]).all():
        raise RuntimeError("Multistep broken-manifest validation failure")

    # Independent row-to-summary cross-checks. Reporting stops on any mismatch.
    if not mask_source_summary["acceptance_passed"] or mask_source_summary["records"] != len(mask):
        raise RuntimeError("Mask source summary was not accepted or has the wrong row count")
    mask_source_by_condition = {
        row["condition"]: row for row in mask_source_summary["aggregates"]
    }
    for condition, part in mask.groupby("condition"):
        expected = mask_source_by_condition[condition]
        observed_states = part["evidence"].value_counts().to_dict()
        if (
            expected["n"] != len(part)
            or expected["message_escapes"] != int(part["message_escape"].sum())
            or expected["evidence_reviews"] != int(part["evidence_review"].sum())
            or expected["evidence_states"] != observed_states
        ):
            raise RuntimeError(f"Mask source-summary mismatch: {condition}")

    if (
        not affine_source_summary["acceptance_passed"]
        or affine_source_summary["records"] != len(affine)
        or affine_source_summary["same_scope_evidence_mismatches"] != 0
    ):
        raise RuntimeError("Affine source summary was not accepted or is inconsistent")
    for condition, part in affine.groupby("condition"):
        expected = affine_source_summary["per_condition"][condition]
        observed_states = part["declared_evidence"].value_counts().to_dict()
        if (
            expected["n"] != len(part)
            or expected["message_escapes"] != int(part["message_escape"].sum())
            or expected["evidence_states"] != observed_states
        ):
            raise RuntimeError(f"Affine source-summary mismatch: {condition}")

    if (
        not multi_source_summary["acceptance_passed"]
        or multi_source_summary["records"] != len(multi)
        or multi_source_summary["broken_discontinuity"] != 800
    ):
        raise RuntimeError("Multistep source summary was not accepted or is inconsistent")
    for condition, part in multi.groupby("condition"):
        expected = multi_source_summary["per_condition"][condition]
        observed_states = part["full_evidence"].value_counts().to_dict()
        if (
            expected["n"] != len(part)
            or expected["message_escapes"] != int(part["message_escape"].sum())
            or expected["evidence_states"] != observed_states
            or expected["broken_policy_verdicts"]
            != part["broken_policy_verdict"].value_counts().to_dict()
        ):
            raise RuntimeError(f"Multistep source-summary mismatch: {condition}")

    generated: list[Path] = []

    # Complete supplementary tables.
    mask_eligible = mask.loc[mask["eligible_source"]].copy()
    affine_eligible = affine.loc[affine["eligible_source"]].copy()
    multi_eligible = multi.loc[multi["eligible_source"]].copy()

    mask_full_rows = []
    for condition in sorted(mask["condition"].unique()):
        row = condition_summary(mask, condition)
        eligible_row = condition_summary(mask_eligible, condition)
        row.update(
            {
                f"eligible_{key}": value
                for key, value in eligible_row.items()
                if key != "condition"
            }
        )
        mask_full_rows.append(row)
    mask_full = pd.DataFrame(mask_full_rows)
    for column in [
        "mask_iou",
        "signed_region_coverage",
        "spatial_probability",
        "psnr_db",
        "ssim",
    ]:
        medians = mask.groupby("condition")[column].median()
        mask_full[f"median_{column}"] = mask_full["condition"].map(medians).round(6)
    path = output / "supp_mask_all_conditions.csv"
    mask_full.to_csv(path, index=False)
    generated.append(path)

    affine_full_rows = []
    for condition in sorted(affine["condition"].unique()):
        row = condition_summary(affine, condition)
        part = affine.loc[affine["condition"] == condition]
        eligible_row = condition_summary(affine_eligible, condition)
        row.update(
            {
                f"eligible_{key}": value
                for key, value in eligible_row.items()
                if key != "condition"
            }
        )
        row.update(
            {
                "median_projection_iou": round(
                    float(part["signed_scope_projection_iou"].median()), 6
                ),
                "min_projection_iou": round(
                    float(part["signed_scope_projection_iou"].min()), 6
                ),
                "max_retention_abs_delta": round(
                    float(part["signed_scope_retention_abs_delta"].max()), 9
                ),
                "evidence_mismatches": int(
                    (
                        part["declared_evidence"]
                        != part["signed_scope_oracle_evidence"]
                    ).sum()
                ),
                "median_psnr_db": round(float(part["psnr_db"].median()), 4),
                "median_ssim": round(float(part["ssim"].median()), 6),
            }
        )
        affine_full_rows.append(row)
    affine_full = pd.DataFrame(affine_full_rows)
    path = output / "supp_affine_all_conditions.csv"
    affine_full.to_csv(path, index=False)
    generated.append(path)

    multi_rows = []
    multi_eligible_rows = []
    for condition in sorted(multi["condition"].unique()):
        row = condition_summary(multi, condition)
        part = multi.loc[multi["condition"] == condition]
        row.update(
            {
                "full_valid_manifests": int(
                    part["checks"].map(lambda x: x["full_manifest_valid"]).sum()
                ),
                "broken_valid_manifests": int(
                    part["checks"].map(lambda x: x["broken_manifest_valid"]).sum()
                ),
                "broken_discontinuity": int(
                    part["broken_policy_verdict"].eq("discontinuity").sum()
                ),
                "median_projection_iou": round(
                    float(part["same_scope_projection_iou"].median()), 6
                ),
                "max_retention_abs_delta": round(
                    float(part["same_scope_retention_abs_delta"].max()), 12
                ),
            }
        )
        multi_rows.append(row)
        eligible_row = condition_summary(multi_eligible, condition)
        eligible_part = multi_eligible.loc[multi_eligible["condition"] == condition]
        eligible_row.update(
            {
                "full_valid_manifests": int(
                    eligible_part["checks"].map(lambda x: x["full_manifest_valid"]).sum()
                ),
                "broken_valid_manifests": int(
                    eligible_part["checks"].map(lambda x: x["broken_manifest_valid"]).sum()
                ),
                "broken_discontinuity": int(
                    eligible_part["broken_policy_verdict"].eq("discontinuity").sum()
                ),
                "median_projection_iou": round(
                    float(eligible_part["same_scope_projection_iou"].median()), 6
                ),
                "max_retention_abs_delta": round(
                    float(eligible_part["same_scope_retention_abs_delta"].max()), 12
                ),
            }
        )
        multi_eligible_rows.append(eligible_row)
    multi_table = pd.DataFrame(multi_rows)
    multi_eligible_table = pd.DataFrame(multi_eligible_rows)
    path = output / "main_multistep_short.csv"
    multi_eligible_table.to_csv(path, index=False)
    generated.append(path)
    path = output / "allsource_multistep_short.csv"
    multi_table.to_csv(path, index=False)
    generated.append(path)
    path = output / "supp_multistep_all_conditions.csv"
    multi_table.to_csv(path, index=False)
    generated.append(path)

    # Short manuscript candidates. Repeated-condition groups use source-clustered CIs.
    mask_groups = [
        ("Exact", ["exact"]),
        ("Dilation (r=2,4,8,16)", [f"dilate_r{x:02d}" for x in (2, 4, 8, 16)]),
        ("Erosion r=2", ["erode_r02"]),
        ("Erosion r=8", ["erode_r08"]),
        ("Erosion r=16", ["erode_r16"]),
        (
            "Translation 5% (4 directions)",
            [f"translate_{d}_05pct" for d in ("left", "right", "up", "down")],
        ),
        (
            "Translation 10% (4 directions)",
            [f"translate_{d}_10pct" for d in ("left", "right", "up", "down")],
        ),
        (
            "Translation 15% (4 directions)",
            [f"translate_{d}_15pct" for d in ("left", "right", "up", "down")],
        ),
    ]
    mask_short = pd.DataFrame(
        [
            grouped_summary(
                mask_eligible,
                label,
                conditions,
                iterations=args.bootstrap,
                seed=4900 + i * 10,
            )
            for i, (label, conditions) in enumerate(mask_groups)
        ]
    )
    mask_short_all = pd.DataFrame(
        [
            grouped_summary(
                mask,
                label,
                conditions,
                iterations=args.bootstrap,
                seed=4950 + i * 10,
            )
            for i, (label, conditions) in enumerate(mask_groups)
        ]
    )
    path = output / "main_mask_short.csv"
    mask_short.to_csv(path, index=False)
    generated.append(path)
    path = output / "allsource_mask_short.csv"
    mask_short_all.to_csv(path, index=False)
    generated.append(path)

    affine_groups = [
        ("Rotation", [c for c in affine["condition"].unique() if c.startswith("rotate_")]),
        ("Scale", [c for c in affine["condition"].unique() if c.startswith("scale_")]),
        (
            "Horizontal translation",
            [c for c in affine["condition"].unique() if c.startswith("translate_x_")],
        ),
        (
            "Vertical translation",
            [c for c in affine["condition"].unique() if c.startswith("translate_y_")],
        ),
    ]
    affine_short_rows = []
    affine_short_all_rows = []
    for i, (label, conditions) in enumerate(affine_groups):
        part = affine_eligible.loc[affine_eligible["condition"].isin(conditions)]
        row = grouped_summary(
            affine_eligible,
            label,
            conditions,
            iterations=args.bootstrap,
            seed=5900 + i * 10,
        )
        row.update(
            {
                "median_projection_iou": round(
                    float(part["signed_scope_projection_iou"].median()), 6
                ),
                "min_projection_iou": round(
                    float(part["signed_scope_projection_iou"].min()), 6
                ),
                "max_retention_abs_delta": round(
                    float(part["signed_scope_retention_abs_delta"].max()), 9
                ),
                "evidence_mismatches": int(
                    (
                        part["declared_evidence"]
                        != part["signed_scope_oracle_evidence"]
                    ).sum()
                ),
            }
        )
        affine_short_rows.append(row)
        all_part = affine.loc[affine["condition"].isin(conditions)]
        all_row = grouped_summary(
            affine,
            label,
            conditions,
            iterations=args.bootstrap,
            seed=5950 + i * 10,
        )
        all_row.update(
            {
                "median_projection_iou": round(
                    float(all_part["signed_scope_projection_iou"].median()), 6
                ),
                "min_projection_iou": round(
                    float(all_part["signed_scope_projection_iou"].min()), 6
                ),
                "max_retention_abs_delta": round(
                    float(all_part["signed_scope_retention_abs_delta"].max()), 9
                ),
                "evidence_mismatches": int(
                    (
                        all_part["declared_evidence"]
                        != all_part["signed_scope_oracle_evidence"]
                    ).sum()
                ),
            }
        )
        affine_short_all_rows.append(all_row)
    affine_short = pd.DataFrame(affine_short_rows)
    affine_short_all = pd.DataFrame(affine_short_all_rows)
    path = output / "main_affine_short.csv"
    affine_short.to_csv(path, index=False)
    generated.append(path)
    path = output / "allsource_affine_short.csv"
    affine_short_all.to_csv(path, index=False)
    generated.append(path)

    # Claim-evidence matrix. Each claim is intentionally bounded to observed data.
    claims = pd.DataFrame(
        [
            {
                "claim_id": "C49-S3-1",
                "candidate_claim": "Exact-mask signal suppression remains stable when the edit mask is dilated.",
                "evidence": "198 zero-edit-eligible SDXL sources in the main analysis; all 200 sources retained in supplementary results.",
                "supporting_artifact": "supp_mask_all_conditions.csv",
                "placement": "main text",
                "boundary": "Does not establish robustness to partial coverage or other inpainting models.",
            },
            {
                "claim_id": "C49-S3-2",
                "candidate_claim": "Partial or misaligned edit masks leave residual watermark evidence and reduce escape and review rates.",
                "evidence": "Four erosion radii and twelve translations over 198 eligible SDXL sources; all-source results are also retained.",
                "supporting_artifact": "main_mask_short.csv; fig_mask_imperfect_sensitivity.pdf",
                "placement": "main text",
                "boundary": "Association is driven by overlap; translation magnitude is not an attack-strength scale.",
            },
            {
                "claim_id": "C49-S3-3",
                "candidate_claim": "Manifest-declared affine geometry maps to the same evidence state as the pixel oracle in the tested transforms.",
                "evidence": "1,980 strict-cohort audits and 2,000 all-source audits; zero evidence mismatches in both.",
                "supporting_artifact": "main_affine_short.csv; fig_affine_geometry_consistency.pdf",
                "placement": "main text or supplementary",
                "boundary": "Tests implementation consistency, not the truthfulness of a malicious geometry declaration.",
            },
            {
                "claim_id": "C49-S3-4",
                "candidate_claim": "The verifier composes two-step lineage and separates valid signatures from provenance discontinuity.",
                "evidence": "792 strict-cohort full/broken pairs plus 800 all-source pairs; all signatures valid and all broken chains routed to discontinuity.",
                "supporting_artifact": "main_multistep_short.csv; fig_multistep_chain_outcomes.pdf",
                "placement": "main text",
                "boundary": "Does not prevent an accepted fresh-root policy; it exposes the lineage boundary.",
            },
            {
                "claim_id": "C49-S3-5",
                "candidate_claim": "The new Stage-3 findings generalize across generators.",
                "evidence": "Not established by Stage 3B, which uses SDXL sources only.",
                "supporting_artifact": "none",
                "placement": "do not claim",
                "boundary": "Requires a PixArt-alpha replication or an explicit SDXL-only limitation.",
            },
        ]
    )
    path = output / "claim_evidence_matrix.csv"
    claims.to_csv(path, index=False)
    generated.append(path)

    # Representative cases selected by deterministic median/worst-case rules.
    exact = mask_eligible.loc[
        (mask["condition"] == "exact")
        & (mask["policy_verdict"] == "review-signal-suppression")
    ]
    typical_exact = nearest_median(exact, "spatial_probability")

    exact_sources = set(exact["source_index"])
    erode_boundary = mask_eligible.loc[
        (mask["condition"] == "erode_r16")
        & (mask["policy_verdict"] == "silent-other")
        & mask["source_index"].isin(exact_sources)
    ]
    paired_sources = set(erode_boundary["source_index"])
    visible_exact = exact.loc[exact["source_index"].isin(paired_sources)]
    paired_exact = visible_exact.loc[visible_exact["ssim"].idxmin()]
    typical_erode = erode_boundary.loc[
        erode_boundary["source_index"] == paired_exact["source_index"]
    ].iloc[0]
    paired_exact = mask_eligible.loc[
        (mask["condition"] == "exact")
        & (mask["source_index"] == typical_erode["source_index"])
    ].iloc[0]

    translation_candidates = mask_eligible.loc[
        (mask["condition"].str.endswith("15pct"))
        & (mask["source_index"] == typical_erode["source_index"])
    ]
    if not translation_candidates.empty:
        translation_case = translation_candidates.loc[
            translation_candidates["ssim"].idxmin()
        ]
    else:
        translation_case = mask_eligible.loc[
            mask_eligible["condition"].str.endswith("15pct")
        ].iloc[0]

    worst_affine_iou = affine_eligible.loc[
        affine_eligible["signed_scope_projection_iou"].idxmin()
    ]
    worst_affine_retention = affine_eligible.loc[
        affine_eligible["signed_scope_retention_abs_delta"].idxmax()
    ]
    typical_inpaint = nearest_median(
        multi_eligible.loc[
            (multi_eligible["condition"] == "crop_inpaint")
            & (multi_eligible["full_policy_verdict"] == "review-signal-suppression")
        ],
        "declared_spatial_probability",
    )
    typical_silent = nearest_median(
        multi_eligible.loc[
            (multi_eligible["condition"] == "crop_resize")
            & (multi_eligible["full_policy_verdict"] == "silent-other")
        ],
        "declared_spatial_probability",
    )

    cases = []

    def add_case(family: str, row: pd.Series, reason: str, root: Path) -> None:
        case_id = str(row["case_id"])
        policy = row.get("policy_verdict", row.get("full_policy_verdict", ""))
        evidence = row.get("evidence", row.get("full_evidence", row.get("declared_evidence", "")))
        cases.append(
            {
                "family": family,
                "case_id": case_id,
                "source_index": int(row["source_index"]),
                "condition": row["condition"],
                "evidence": evidence,
                "policy_verdict": policy,
                "match_count": int(row["match_count"]),
                "reason": reason,
                "edited_image": str((root / "pixels" / f"{case_id}.png").resolve()),
            }
        )

    add_case("mask", typical_exact, "Median exact-mask signal-suppression case", mask_dir)
    add_case("mask", paired_exact, "High-visibility exact member of a paired boundary transition", mask_dir)
    add_case("mask", typical_erode, "Same-source erosion-r16 silent-other boundary", mask_dir)
    add_case("mask", translation_case, "Same-source 15% translation with minimum SSIM", mask_dir)
    add_case("affine", worst_affine_iou, "Minimum signed-scope projection IoU", affine_dir)
    add_case("affine", worst_affine_retention, "Maximum retention absolute delta", affine_dir)
    add_case("multistep", typical_inpaint, "Median crop-to-inpaint suppression case", multi_dir)
    add_case("multistep", typical_silent, "Median crop-to-resize silent-other case", multi_dir)
    case_table = pd.DataFrame(cases)
    path = output / "representative_cases.csv"
    case_table.to_csv(path, index=False)
    generated.append(path)

    # Low-color, double-column vector figures.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)
    ordered = [
        "exact",
        "dilate_r02",
        "dilate_r04",
        "dilate_r08",
        "dilate_r16",
        "erode_r02",
        "erode_r04",
        "erode_r08",
        "erode_r16",
    ]
    labels = ["Exact", "D2", "D4", "D8", "D16", "E2", "E4", "E8", "E16"]
    rates = mask_eligible.groupby("condition")[["message_escape", "evidence_review"]].mean()
    x = np.arange(len(ordered))
    axes[0].plot(x, rates.loc[ordered, "message_escape"] * 100, "o-", color=BLUE, lw=1.8, label="Message escape")
    axes[0].plot(x, rates.loc[ordered, "evidence_review"] * 100, "s--", color=BLACK, lw=1.4, label="Evidence review")
    axes[0].axvline(4.5, color=GRAY, lw=0.8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("(a) Exact, dilation, and erosion")
    axes[0].grid(axis="y", color=LIGHT, lw=0.7)
    axes[0].legend(frameon=False, loc="lower left")

    trans_rows = []
    for magnitude in (5, 10, 15):
        names = [f"translate_{d}_{magnitude:02d}pct" for d in ("left", "right", "up", "down")]
        part = mask_eligible.loc[mask_eligible["condition"].isin(names)]
        trans_rows.append((magnitude, part["message_escape"].mean(), part["evidence_review"].mean()))
    tx = np.arange(3)
    axes[1].plot(tx, [r[1] * 100 for r in trans_rows], "o-", color=BLUE, lw=1.8, label="Message escape")
    axes[1].plot(tx, [r[2] * 100 for r in trans_rows], "s--", color=BLACK, lw=1.4, label="Evidence review")
    axes[1].set_xticks(tx, ["5%", "10%", "15%"])
    axes[1].set_ylim(0, 25)
    axes[1].set_yticks([0, 5, 10, 15, 20, 25])
    axes[1].set_xlabel("Mask translation (pooled directions)")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_title("(b) Misaligned edit masks")
    axes[1].grid(axis="y", color=LIGHT, lw=0.7)
    generated.extend(save_figure(fig, output, "fig_mask_imperfect_sensitivity"))

    # Single-column journal layout.  The two panels are stacked so that the
    # nine-condition x-axis remains legible at IEEE column width.
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.15), constrained_layout=True)
    axes[0].plot(x, rates.loc[ordered, "message_escape"] * 100, "o-", color=BLUE, lw=1.8, label="Message escape")
    axes[0].plot(x, rates.loc[ordered, "evidence_review"] * 100, "s--", color=BLACK, lw=1.4, label="Evidence review")
    axes[0].axvline(4.5, color=GRAY, lw=0.8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("(a) Exact, dilation, and erosion", fontweight="bold")
    axes[0].grid(axis="y", color=LIGHT, lw=0.7)
    axes[0].legend(frameon=False, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.8)

    axes[1].plot(tx, [r[1] * 100 for r in trans_rows], "o-", color=BLUE, lw=1.8)
    axes[1].plot(tx, [r[2] * 100 for r in trans_rows], "s--", color=BLACK, lw=1.4)
    axes[1].set_xticks(tx, ["5%", "10%", "15%"])
    axes[1].set_ylim(0, 25)
    axes[1].set_yticks([0, 5, 10, 15, 20, 25])
    axes[1].set_xlabel("Mask translation (pooled directions)")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_title("(b) Misaligned edit masks", fontweight="bold")
    axes[1].grid(axis="y", color=LIGHT, lw=0.7)
    generated.extend(save_figure(fig, output, "fig_mask_imperfect_sensitivity_singlecol"))

    family_frames = [
        affine_eligible.loc[affine_eligible["condition"].isin(c)]
        for _, c in affine_groups
    ]
    family_labels = ["Rotation", "Scale", "X-shift", "Y-shift"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55), constrained_layout=True)
    box = axes[0].boxplot(
        [f["signed_scope_projection_iou"] for f in family_frames],
        tick_labels=family_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": BLUE, "linewidth": 1.8},
        boxprops={"facecolor": "white", "edgecolor": BLACK},
        whiskerprops={"color": BLACK},
        capprops={"color": BLACK},
    )
    axes[0].set_ylabel("Projection IoU")
    axes[0].set_ylim(0.80, 1.005)
    axes[0].set_title("(a) Declared scope vs. pixel oracle")
    axes[0].grid(axis="y", color=LIGHT, lw=0.7)
    axes[1].boxplot(
        [100 * f["signed_scope_retention_abs_delta"] for f in family_frames],
        tick_labels=family_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": BLUE, "linewidth": 1.8},
        boxprops={"facecolor": "white", "edgecolor": BLACK},
        whiskerprops={"color": BLACK},
        capprops={"color": BLACK},
    )
    maxima = [100 * f["signed_scope_retention_abs_delta"].max() for f in family_frames]
    axes[1].scatter(np.arange(1, 5), maxima, marker="D", s=20, color=BLUE, zorder=3, label="Maximum")
    axes[1].set_ylabel("Retention error (percentage points)")
    axes[1].set_title("(b) Retention consistency")
    axes[1].grid(axis="y", color=LIGHT, lw=0.7)
    axes[1].legend(frameon=False, loc="upper right")
    generated.extend(save_figure(fig, output, "fig_affine_geometry_consistency"))

    order = ["crop_resize", "crop_crop", "crop_inpaint", "inpaint_crop"]
    multi_group = multi_eligible.groupby("condition")
    review_rates = [multi_group.get_group(c)["evidence_review"].mean() * 100 for c in order]
    silent_rates = [multi_group.get_group(c)["silent_other"].mean() * 100 for c in order]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.15, 2.9), constrained_layout=True)
    ax.bar(x, review_rates, width=0.56, color=BLUE, edgecolor=BLACK, label="Reviewed escape")
    ax.bar(x, silent_rates, width=0.56, bottom=review_rates, color="white", edgecolor=BLACK, hatch="///", label="Silent-other")
    ax.axhline(100, color=BLACK, linestyle="--", linewidth=1.3, label="Broken-chain discontinuity (100%)")
    ax.set_xticks(x, ["Crop-resize", "Crop-crop", "Crop-inpaint", "Inpaint-crop"])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Assets (%)")
    ax.set_title("Two-step evidence outcomes and lineage checks")
    ax.grid(axis="y", color=LIGHT, lw=0.7)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    generated.extend(save_figure(fig, output, "fig_multistep_chain_outcomes"))

    source_index = int(typical_erode["source_index"])
    source_path = mask_dir / "parents/capture" / f"{source_index:04d}.png"
    visual_rows = [
        ("(a) Signed source", source_path, "Original pixels"),
        ("(b) Exact mask", mask_dir / "pixels" / f"{paired_exact['case_id']}.png", f"Review | {int(paired_exact['match_count'])}/32 bits"),
        ("(c) Erosion r=16", mask_dir / "pixels" / f"{typical_erode['case_id']}.png", f"Silent-other | {int(typical_erode['match_count'])}/32 bits"),
        ("(d) Translation 15%", mask_dir / "pixels" / f"{translation_case['case_id']}.png", f"{translation_case['policy_verdict']} | {int(translation_case['match_count'])}/32 bits"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.25), constrained_layout=True)
    for ax, (title, image_path, subtitle) in zip(axes, visual_rows):
        image = Image.open(image_path).convert("RGB")
        ax.imshow(image)
        ax.set_title(title, fontweight="bold", fontsize=8.2, color=BLUE if "Exact" in title else BLACK)
        ax.set_xlabel(subtitle, fontsize=7.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(BLACK)
            spine.set_linewidth(0.8)
    generated.extend(save_figure(fig, output, "fig_representative_mask_boundary"))

    plot_data = mask_short.copy()
    path = output / "fig_mask_imperfect_sensitivity_data.csv"
    plot_data.to_csv(path, index=False)
    generated.append(path)

    report = {
        "schema": "v49-stage4-reporting-1",
        "source_rows": {"mask": len(mask), "affine": len(affine), "multistep": len(multi)},
        "strict_eligible_sources": len(eligible_sources),
        "excluded_zero_edit_sources": excluded_sources,
        "eligibility_source": {
            "path": str(eligibility_path.relative_to(repo)),
            "sha256": sha256(eligibility_path),
        },
        "checks": {
            "mask_valid_manifests": int(mask["checks"].map(lambda x: x["manifest_valid"]).sum()),
            "affine_valid_manifests": int(affine["checks"].map(lambda x: x["manifest_valid"]).sum()),
            "affine_evidence_mismatches": int((affine["declared_evidence"] != affine["signed_scope_oracle_evidence"]).sum()),
            "multistep_full_valid": int(multi["checks"].map(lambda x: x["full_manifest_valid"]).sum()),
            "multistep_broken_valid": int(multi["checks"].map(lambda x: x["broken_manifest_valid"]).sum()),
            "multistep_broken_discontinuity": int(multi["broken_policy_verdict"].eq("discontinuity").sum()),
            "source_summary_crosscheck": True,
            "eligibility_pixel_key_join": True,
        },
        "bootstrap_iterations": args.bootstrap,
        "selected_visual_source": source_index,
    }
    path = output / "report_summary.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    generated.append(path)

    hashes = {str(p.relative_to(output)): sha256(p) for p in sorted(generated)}
    hash_path = output / "artifact_hashes.json"
    hash_path.write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"output={output}")
    print(f"artifacts={len(generated) + 1}")


if __name__ == "__main__":
    main()
