"""Shared definitions for the v54 approximate-mask expansion."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity

from generation_common import ROOT, read_json


DEFAULT_CONFIG = ROOT / "configs/experiments/approx_mask.json"
CONDITION_COUNT = 21


def load_config(path: Path) -> dict[str, Any]:
    return read_json(path.resolve())


def locked_rows(config: dict[str, Any]) -> list[dict[str, str]]:
    manifest = (ROOT / config["inputs"]["source_manifest"]).resolve()
    split = config["cohort"]["split"]
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    rows.sort(key=lambda row: int(row["global_index"]))
    expected = int(config["cohort"]["extension_sources"])
    if len(rows) != expected or len({row["source_id"] for row in rows}) != expected:
        raise RuntimeError(f"invalid locked cohort: expected {expected}, found {len(rows)}")
    return rows


def disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def translate(mask: np.ndarray, *, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    output = np.zeros_like(mask)
    source_x0 = max(0, -dx)
    source_x1 = min(width, width - dx)
    source_y0 = max(0, -dy)
    source_y1 = min(height, height - dy)
    destination_x0 = max(0, dx)
    destination_x1 = min(width, width + dx)
    destination_y0 = max(0, dy)
    destination_y1 = min(height, height + dy)
    if source_x1 > source_x0 and source_y1 > source_y0:
        output[destination_y0:destination_y1, destination_x0:destination_x1] = mask[
            source_y0:source_y1, source_x0:source_x1
        ]
    return output


def mask_conditions(
    mask: np.ndarray, config: dict[str, Any], *, include_exact: bool = True
) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    settings = config["conditions"]
    height, width = mask.shape
    output: list[tuple[str, np.ndarray, dict[str, Any]]] = []
    if include_exact:
        output.append(("exact", mask.copy(), {"family": "exact", "radius_px": 0}))
    for radius in settings["dilation_radii_px"]:
        radius = int(radius)
        output.append(
            (
                f"dilate_r{radius:02d}",
                ndimage.binary_dilation(mask, structure=disk(radius)),
                {"family": "dilation", "radius_px": radius, "structuring_element": "disk"},
            )
        )
    for radius in settings["erosion_radii_px"]:
        radius = int(radius)
        output.append(
            (
                f"erode_r{radius:02d}",
                ndimage.binary_erosion(mask, structure=disk(radius)),
                {"family": "erosion", "radius_px": radius, "structuring_element": "disk"},
            )
        )
    for fraction in settings["translation_fractions"]:
        fraction = float(fraction)
        for direction in settings["translation_directions"]:
            dx = dy = 0
            if direction == "left":
                dx = -int(round(width * fraction))
            elif direction == "right":
                dx = int(round(width * fraction))
            elif direction == "up":
                dy = -int(round(height * fraction))
            elif direction == "down":
                dy = int(round(height * fraction))
            else:
                raise ValueError(f"unknown translation direction: {direction}")
            output.append(
                (
                    f"translate_{direction}_{round(100 * fraction):02d}pct",
                    translate(mask, dx=dx, dy=dy),
                    {
                        "family": "translation",
                        "direction": direction,
                        "fraction": fraction,
                        "dx_px": dx,
                        "dy_px": dy,
                    },
                )
            )
    expected = CONDITION_COUNT if include_exact else CONDITION_COUNT - 1
    if len(output) != expected or len({name for name, _, _ in output}) != expected:
        raise AssertionError(f"expected {expected} unique mask conditions")
    return output


def overlap_metrics(signed_mask: np.ndarray, edit_mask: np.ndarray) -> dict[str, float | int]:
    signed_area = int(signed_mask.sum())
    edit_area = int(edit_mask.sum())
    intersection = int(np.count_nonzero(signed_mask & edit_mask))
    union = signed_area + edit_area - intersection
    return {
        "signed_mask_area": signed_area,
        "edit_mask_area": edit_area,
        "signed_region_coverage": intersection / signed_area,
        "mask_iou": intersection / max(union, 1),
        "edit_area_fraction": edit_area / edit_mask.size,
    }


def quality(source: np.ndarray, result: np.ndarray) -> tuple[float | None, float]:
    difference = source.astype(np.float64) - result.astype(np.float64)
    mse = float(np.mean(difference * difference))
    psnr = None if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    ssim = float(structural_similarity(source, result, channel_axis=2, data_range=255))
    return psnr, ssim


def case_id(source_id: str, condition: str) -> str:
    return f"{source_id}__{condition}"
