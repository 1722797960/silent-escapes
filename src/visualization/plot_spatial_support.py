"""Render the audited pooled v54 spatial-support figure for the manuscript."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "subject_region": "SAM subject",
    "compact_equal_area": "Compact equal-area",
    "fullframe_native": "Native full-frame",
    "fullframe_integer_energy_matched": "Energy-matched full-frame",
}
STYLES = {
    "subject_region": dict(color="#0072B2", linestyle="-", marker="o", linewidth=2.2, zorder=5),
    "compact_equal_area": dict(color="#111111", linestyle="-", marker="s", linewidth=1.25, zorder=4),
    "fullframe_native": dict(color="#CC79A7", linestyle="-", marker="^", linewidth=1.15, zorder=3),
    "fullframe_integer_energy_matched": dict(color="#E69F00", linestyle="-", marker="D", linewidth=1.35, zorder=4),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", default="pooled_600")
    args = parser.parse_args()

    with args.summary.resolve().open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if summary["audit"]["detector_rerun_cases"] != summary["audit"]["cases"]:
        raise RuntimeError("summary is not backed by a complete detector rerun")

    rows = [row for row in summary["curves"] if row["group"] == args.group]
    conditions = [
        "subject_region",
        "fullframe_integer_energy_matched",
        "compact_equal_area",
        "fullframe_native",
    ]
    fig, ax = plt.subplots(figsize=(3.48, 2.45))
    for condition in conditions:
        points = sorted((row for row in rows if row["condition"] == condition), key=lambda row: row["rho"])
        if len(points) != 9:
            raise RuntimeError(f"incomplete curve for {condition}")
        x = np.asarray([row["rho"] for row in points], dtype=float)
        y = np.asarray([row["strict_escape_rate_pct"] for row in points], dtype=float)
        low = np.asarray([row["strict_escape_ci95_pct"][0] for row in points], dtype=float)
        high = np.asarray([row["strict_escape_ci95_pct"][1] for row in points], dtype=float)
        style = STYLES[condition]
        ax.plot(x, y, markersize=3.2, markerfacecolor="white", markeredgewidth=0.9,
                label=LABELS[condition], **style)
        if condition == "subject_region":
            ax.fill_between(x, low, high, color=style["color"], alpha=0.12, linewidth=0, zorder=1)
        else:
            ax.vlines(x, low, high, color=style["color"], alpha=0.30, linewidth=0.55, zorder=1)

    ax.set_xlabel(r"Removed image-area fraction $\rho$", fontsize=8)
    ax.set_ylabel("Strict escape rate (%)", fontsize=8)
    ax.set_xlim(-0.015, 0.815)
    ax.set_ylim(-2, 102)
    ax.set_xticks(np.arange(0.0, 0.81, 0.1))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(labelsize=7, length=2.5, width=0.7)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55)
    ax.grid(axis="x", visible=False)
    for spine in ax.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(0.7)
    ax.legend(loc="upper left", fontsize=6.4, frameon=False, ncol=1,
              handlelength=2.5, borderaxespad=0.35, labelspacing=0.25)
    fig.tight_layout(pad=0.45)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
