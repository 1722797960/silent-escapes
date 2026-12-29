"""Render the pooled v54 approximate-mask sensitivity figure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generation_common import ROOT, read_json

DEFAULT_CONFIG = ROOT / "configs/experiments/approx_mask.json"


BLUE = "#0072B2"
ORANGE = "#E69F00"
BLACK = "#111111"
GRAY = "#B8B8B8"
LIGHT = "#E8E8E8"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--analysis-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = read_json(args.config.resolve())
    analysis_root = (
        args.analysis_root.resolve()
        if args.analysis_root is not None
        else (ROOT / config["output_root"] / "analysis").resolve()
    )
    audit = read_json(analysis_root / "summary_audit.json")
    if audit.get("status") != "pass":
        raise RuntimeError("summary audit must pass before plotting")
    output = (
        args.output.resolve()
        if args.output is not None
        else (analysis_root / "fig08.pdf").resolve()
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    conditions = {
        row["condition"]: row
        for row in read_csv(analysis_root / "condition_summary.csv")
        if row["stratum"] == "pooled_all"
    }
    groups = {
        row["group"]: row
        for row in read_csv(analysis_root / "group_summary.csv")
        if row["stratum"] == "pooled_all"
    }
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


    def rates(rows: list[dict[str, str]], key: str) -> np.ndarray:
        return np.asarray([100.0 * float(row[key]) for row in rows], dtype=np.float64)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.64),
                                gridspec_kw={"width_ratios": [1.7, 1]})
    figure.subplots_adjust(wspace=.42, bottom=.26, top=.76, left=.115, right=.965)
    # Signed radius orders the measured masks by size, with the exact mask at zero.
    radii = [-16, -8, -4, -2, 0, 2, 4, 8, 16]
    names = list(reversed(ordered[5:])) + ordered[:5]
    ordered_rows = [conditions[name] for name in names]
    for key, style, color, label in [
        ("message_escape_rate", "o-", BLUE, "Message escape"),
        ("evidence_review_rate", "s-", ORANGE, "Evidence review"),
    ]:
        axes[0].plot(radii, rates(ordered_rows, key), style, color=color,
                     linewidth=1.25, markersize=3, label=label)
    axes[0].axvline(0, color=GRAY, linewidth=.65, zorder=0)
    axes[0].set_xticks([-16, -8, 0, 8, 16])
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Rate (%)")
    axes[0].text(
        0.5,
        -0.27,
        "(a) Mask radius (px)",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
        fontweight="bold",
    )
    axes[0].grid(axis="y", color=LIGHT, linewidth=0.65)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(.52, 1.0), frameon=False, ncol=2)

    translation_names = ["translation_05pct", "translation_10pct", "translation_15pct"]
    translation_rows = [groups[name] for name in translation_names]
    tx = np.arange(3)
    axes[1].plot(
        tx,
        rates(translation_rows, "message_escape_rate"),
        "o-",
        color=BLUE,
        linewidth=1.8,
        markersize=3.8,
    )
    axes[1].plot(
        tx,
        rates(translation_rows, "evidence_review_rate"),
        "s-",
        color=ORANGE,
        linewidth=1.35,
        markersize=3.4,
    )
    ymax = max(
        5.0,
        float(np.ceil(max(rates(translation_rows, "message_escape_rate")) / 5.0) * 5.0),
    )
    axes[1].set_xticks(tx, ["5%", "10%", "15%"])
    axes[1].set_ylim(0, ymax * 1.08)
    axes[1].set_yticks([0, 10, 20])
    for ax in axes:
        ax.tick_params(axis="both", labelsize=6.8, length=2.5, pad=1.5)
    axes[1].text(
        0.5,
        -0.27,
        "(b) Mask shift",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontweight="bold",
    )
    axes[1].grid(axis="y", color=LIGHT, linewidth=0.65)

    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
    metadata = {
        "figure": "v54_fig08_pooled_approx_mask",
        "source_audit": audit,
        "stratum": "pooled_all",
        "output": str(output),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
