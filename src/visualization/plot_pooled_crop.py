"""Create vector pooled Fig. 5 and mixed raster/vector pooled Fig. 6."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREEN = "#009E73"
BLACK = "#111111"
GRAY = "#6f6f6f"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig5(summary: dict, out: Path) -> None:
    data = summary["strata"]["pooled_all"]["centered"]
    keys = [f"{x:.2f}" for x in np.arange(0, 0.401, 0.05)]
    cond = [data["conditions"][key] for key in keys]
    x = np.array([c["severity"] for c in cond])
    y = np.array([100 * c["detection_rate"] for c in cond])
    lo = np.array([100 * c["detection_source_bootstrap95"][0] for c in cond])
    hi = np.array([100 * c["detection_source_bootstrap95"][1] for c in cond])
    distributions = [c["bit_accuracy_values"] for c in cond]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), gridspec_kw={"wspace": 0.30})
    ax = axes[0]
    ax.plot(x, y, "o-", color=BLUE, linewidth=2.2, markersize=4.2, label="Detection rate")
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.14, linewidth=0, label="95% source-bootstrap CI")
    ax.set(xlabel="Crop fraction (each side)", ylabel="Watermark detection rate (%)", ylim=(-3, 103), xlim=(-0.01, 0.41))
    ax.grid(color="#d9d9d9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax.text(0.5, -0.30, "(a) Detection rate", transform=ax.transAxes,
            ha="center", va="top", fontsize=9.5, fontweight="bold")

    ax = axes[1]
    parts = ax.violinplot(distributions, positions=x, widths=0.04, showmedians=True, showextrema=True)
    for body in parts["bodies"]:
        body.set_facecolor(BLUE); body.set_edgecolor(BLUE); body.set_alpha(0.38)
    for name in ("cmedians", "cbars", "cmins", "cmaxes"):
        parts[name].set_color(BLUE); parts[name].set_linewidth(0.9)
    ax.axhline(0.75, color=ORANGE, linestyle="--", linewidth=1.1, label="Operating threshold $t=0.75$")
    ax.axhline(0.50, color=GRAY, linestyle=":", linewidth=1.0, label="Chance = 0.5")
    ax.set(xlabel="Crop fraction (each side)", ylabel="Bit accuracy", ylim=(0, 1.03), xlim=(-0.023, 0.423))
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    ax.text(0.5, -0.30, "(b) Per-image bit accuracy", transform=ax.transAxes,
            ha="center", va="top", fontsize=9.5, fontweight="bold")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


def transformed_mask(mask: Image.Image, box: list[int]) -> np.ndarray:
    return np.asarray(mask.crop(tuple(box)).resize((1024, 1024), Image.Resampling.NEAREST)) > 127


def overlay(ax, image_path: Path, mask: np.ndarray, title: str, label: str) -> None:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    ax.imshow(image)
    ax.contour(mask.astype(float), levels=[0.5], colors=[BLUE], linewidths=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(BLACK); spine.set_linewidth(0.8)
    ax.text(0.5, -0.08, label, transform=ax.transAxes, ha="center", va="top", fontsize=7.4,
            color=BLUE, fontweight="bold", bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": BLACK, "lw": 0.7})
    ax.text(0.5, -0.25, title, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.3, fontweight="bold")


def plot_fig6(summary: dict, out: Path) -> None:
    rows = [json.loads(line) for line in (ROOT / "results/position_aware_cropping/original/audit_rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = [r for r in rows if r["image_index"] == 38 and abs(float(r["rho_requested"]) - 0.4) < 1e-12]
    by_method = {r["method"]: r for r in candidates}
    mask_aware = min((by_method[k] for k in ("left", "right", "top", "bottom")), key=lambda r: (float(r["region_retention"]), ("left", "right", "top", "bottom").index(r["method"])))
    source = ROOT / "results/centered_cropping/sdxl_signed/watermarked_signed_ra" / by_method["center"]["signed_image"]
    center = ROOT / "results/position_aware_cropping/original" / by_method["center"]["output_relpath"]
    aware = ROOT / "results/position_aware_cropping/original" / mask_aware["output_relpath"]
    mask_path = ROOT / "datasets/masks/sdxl/0038_an_avocado_cat-Produce & Plants_chal-Basic_mask.png"
    mask = Image.open(mask_path).convert("L")
    source_mask = np.asarray(mask) > 127
    center_mask = transformed_mask(mask, by_method["center"]["crop_box_px"])
    aware_mask = transformed_mask(mask, mask_aware["crop_box_px"])

    fig = plt.figure(figsize=(7.15, 2.65))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.35, 1.72], wspace=0.16)
    overlay(fig.add_subplot(gs[0, 0]), source, source_mask, "(a) Source", "Signed scope $R$")
    overlay(fig.add_subplot(gs[0, 1]), center, center_mask, "(b) Center", "$r=100\\%$ | 32/32")
    overlay(fig.add_subplot(gs[0, 2]), aware, aware_mask, "(c) Mask-aware", "$r=23.6\\%$ | 19/32")

    ax = fig.add_subplot(gs[0, 4])
    data = summary["strata"]["pooled_all"]["position"]
    styles = {
        "center": (BLACK, "-", "o", 1.55), "left": (SKY, "-", "^", 1.15),
        "right": (PURPLE, "-", "v", 1.15), "top": (GREEN, "-", "s", 1.15),
        "bottom": (GRAY, "-", "D", 1.15),
        "random": (ORANGE, "-", "x", 1.40),
        "mask_aware": (BLUE, "-", "P", 2.60),
    }
    display = {"mask_aware": "mask-aware"}
    for method in ("center", "left", "right", "top", "bottom", "random", "mask_aware"):
        points = [data["conditions"][f"{method}|{rho:.2f}"] for rho in np.arange(0, 0.81, 0.1)]
        x = [p["rho"] for p in points]; y = [100 * p["strict_escape_rate"] for p in points]
        color, linestyle, marker, width = styles[method]
        ax.plot(x, y, color=color, linestyle=linestyle, marker=marker, markersize=3.2, linewidth=width, label=display.get(method, method))
    ax.set(xlabel="Removed area $\\rho$", ylabel="Strict escape (%)", xlim=(-0.02, 0.82), ylim=(-3, 103))
    ax.grid(color="#dddddd", linewidth=0.5)
    ax.text(0.5, -0.25, "(d) Placement curves ($N=593$)", transform=ax.transAxes,
            ha="center", va="top", fontsize=8.3, fontweight="bold")
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left", handlelength=2.1, columnspacing=0.8)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/pooled_crop.json")
    args = ap.parse_args()
    cfg = load(ROOT / args.config)
    out_dir = ROOT / cfg["output_dir"]
    summary_path, audit_path = out_dir / "summary.json", out_dir / "summary_audit.json"
    summary, audit = load(summary_path), load(audit_path)
    if audit.get("status") != "pass" or audit.get("summary_sha256") != digest(summary_path):
        raise RuntimeError("plotting requires a matching passing summary audit")
    fig5, fig6 = out_dir / "fig05.pdf", out_dir / "fig06.pdf"
    plot_fig5(summary, fig5)
    plot_fig6(summary, fig6)
    metadata = {
        "figure_5_sha256": digest(fig5), "figure_6_sha256": digest(fig6),
        "summary_sha256": digest(summary_path), "summary_audit_sha256": digest(audit_path),
        "stratum": "pooled_all", "source_count": 600, "qualified_source_count": 593,
    }
    (out_dir / "figures.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
