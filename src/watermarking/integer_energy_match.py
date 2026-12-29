"""Deterministic uint8 energy matching for the v54 spatial-support control."""
from __future__ import annotations

import hashlib

import numpy as np


def stable_seed(namespace: str) -> int:
    return int.from_bytes(hashlib.sha256(namespace.encode("utf-8")).digest()[:8], "big")


def squared_energy(left: np.ndarray, right: np.ndarray) -> int:
    delta = left.astype(np.int32) - right.astype(np.int32)
    return int(np.square(delta, dtype=np.int64).sum(dtype=np.int64))


def _select(indices: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if count < 0 or count > indices.size:
        raise ValueError("invalid deterministic selection count")
    if count == 0:
        return indices[:0]
    if count == indices.size:
        return indices
    priorities = rng.random(indices.size)
    chosen = np.argpartition(priorities, count - 1)[:count]
    return indices[chosen]


def _paired_residual_step(
    flat_q: np.ndarray,
    flat_max: np.ndarray,
    residual: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Use one increment and one decrement when no direct odd step fits."""
    increment_costs = 2 * flat_q.astype(np.int64) + 1
    decrement_costs = 2 * flat_q.astype(np.int64) - 1
    increment_indices = np.flatnonzero(flat_q < flat_max)
    decrement_indices = np.flatnonzero(flat_q > 0)
    if not increment_indices.size or not decrement_indices.size:
        raise RuntimeError(f"cannot form paired correction for residual {residual}")
    increment_values = np.unique(increment_costs[increment_indices])
    decrement_values = np.unique(decrement_costs[decrement_indices])
    best: tuple[int, int, int] | None = None
    best_error = abs(residual)
    for inc in increment_values.tolist():
        for dec in decrement_values.tolist():
            net = int(inc - dec)
            if net == 0 or net * residual <= 0:
                continue
            error = abs(residual - net)
            if error < best_error:
                best = (int(inc), int(dec), net)
                best_error = error
                if error <= 1:
                    break
        if best_error <= 1:
            break
    if best is None:
        raise RuntimeError(f"no paired correction improves residual {residual}")
    inc_cost, dec_cost, net = best
    inc_pool = increment_indices[increment_costs[increment_indices] == inc_cost]
    dec_pool = decrement_indices[decrement_costs[decrement_indices] == dec_cost]
    inc_index = int(_select(inc_pool, 1, rng)[0])
    if dec_pool.size == 1 and int(dec_pool[0]) == inc_index:
        alternatives = inc_pool[inc_pool != int(dec_pool[0])]
        if alternatives.size:
            inc_index = int(_select(alternatives, 1, rng)[0])
        else:
            raise RuntimeError("paired correction has only one shared component")
    dec_candidates = dec_pool[dec_pool != inc_index]
    if not dec_candidates.size:
        raise RuntimeError("paired correction lacks a distinct decrement component")
    dec_index = int(_select(dec_candidates, 1, rng)[0])
    flat_q[inc_index] += 1
    flat_q[dec_index] -= 1
    return residual - net, 2


def integer_energy_match(
    original: np.ndarray,
    candidate: np.ndarray,
    target_image: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Match target squared error within one integer energy unit.

    The initial point is a uniformly scaled candidate rounded to uint8.  A
    source-derived deterministic selection of one-level component corrections
    then reduces the quantization-energy residual to at most one squared-intensity
    unit. Every output component stays between the original and the native WAM
    candidate.
    """
    original = np.asarray(original, dtype=np.uint8)
    candidate = np.asarray(candidate, dtype=np.uint8)
    target_image = np.asarray(target_image, dtype=np.uint8)
    if original.shape != candidate.shape or original.shape != target_image.shape:
        raise ValueError("energy-match arrays must share one shape")
    delta = candidate.astype(np.int16) - original.astype(np.int16)
    magnitude = np.abs(delta).astype(np.int16)
    sign = np.sign(delta).astype(np.int16)
    target_energy = squared_energy(target_image, original)
    native_energy = int(np.square(magnitude, dtype=np.int64).sum(dtype=np.int64))
    if target_energy < 0 or target_energy > native_energy:
        raise ValueError("target energy exceeds the native candidate")
    if target_energy == 0 or native_energy == 0:
        output = original.copy()
        return output, {
            "target_energy": target_energy,
            "achieved_energy": 0,
            "native_energy": native_energy,
            "uniform_scale": 0.0,
            "initial_energy": 0,
            "correction_components": 0,
            "changed_components": 0,
            "changed_pixels": 0,
        }

    alpha = float(np.sqrt(target_energy / native_energy))
    scaled = alpha * magnitude.astype(np.float64)
    # Candidate tensors arrive from CHW->HWC permutation and may retain
    # non-C-contiguous strides.  Force contiguous storage so reshape(-1) below
    # is a writable view rather than an unlinked copy.
    quantized = np.ascontiguousarray(np.rint(scaled).astype(np.int16))
    np.minimum(quantized, magnitude, out=quantized)
    flat_q = quantized.reshape(-1)
    flat_max = magnitude.reshape(-1)
    initial_energy = int(np.square(flat_q, dtype=np.int64).sum(dtype=np.int64))
    residual = target_energy - initial_energy
    rng = np.random.default_rng(seed)
    corrected = 0

    # In WAM uint8 candidates, the residual is normally resolved entirely by
    # one-energy-unit toggles (0<->1).  The loop retains a fail-fast general
    # path for larger odd-square increments without relaxing exact equality.
    while abs(residual) > 1:
        if residual > 0:
            costs = (2 * flat_q.astype(np.int64) + 1)
            valid = np.flatnonzero((flat_q < flat_max) & (costs <= residual))
            if valid.size == 0:
                residual, changes = _paired_residual_step(flat_q, flat_max, residual, rng)
                corrected += changes
                continue
            unit = valid[costs[valid] == 1]
            if unit.size:
                take = min(int(residual), int(unit.size))
                selected = _select(unit, take, rng)
                flat_q[selected] += 1
                residual -= take
                corrected += take
                continue
            # Batch the largest admissible odd cost. A one-at-a-time update can
            # require hundreds of thousands of Python iterations on weak masks.
            max_cost = int(costs[valid].max())
            pool = valid[costs[valid] == max_cost]
            take = min(int(pool.size), int(residual // max_cost))
            if take < 1:
                residual, changes = _paired_residual_step(flat_q, flat_max, residual, rng)
                corrected += changes
                continue
            selected = _select(pool, take, rng)
            flat_q[selected] += 1
            residual -= take * max_cost
            corrected += take
        else:
            need = -residual
            costs = (2 * flat_q.astype(np.int64) - 1)
            valid = np.flatnonzero((flat_q > 0) & (costs <= need))
            if valid.size == 0:
                residual, changes = _paired_residual_step(flat_q, flat_max, residual, rng)
                corrected += changes
                continue
            unit = valid[costs[valid] == 1]
            if unit.size:
                take = min(int(need), int(unit.size))
                selected = _select(unit, take, rng)
                flat_q[selected] -= 1
                residual += take
                corrected += take
                continue
            max_cost = int(costs[valid].max())
            pool = valid[costs[valid] == max_cost]
            take = min(int(pool.size), int(need // max_cost))
            if take < 1:
                residual, changes = _paired_residual_step(flat_q, flat_max, residual, rng)
                corrected += changes
                continue
            selected = _select(pool, take, rng)
            flat_q[selected] -= 1
            residual += take * max_cost
            corrected += take

    allocated_energy = int(np.square(quantized, dtype=np.int64).sum(dtype=np.int64))
    if abs(allocated_energy - target_energy) > 1:
        raise AssertionError(
            f"allocator bookkeeping mismatch: target={target_energy} "
            f"allocated={allocated_energy} residual={residual} initial={initial_energy}"
        )
    signed = sign.astype(np.int32) * quantized.astype(np.int32)
    output_i32 = original.astype(np.int32) + signed
    if output_i32.min() < 0 or output_i32.max() > 255:
        raise AssertionError("energy-matched output left uint8 range")
    output = output_i32.astype(np.uint8)
    achieved = squared_energy(output, original)
    if abs(achieved - target_energy) > 1:
        raise AssertionError(f"integer energy mismatch: target={target_energy} achieved={achieved}")
    if np.any(np.abs(output.astype(np.int16) - original.astype(np.int16)) > magnitude):
        raise AssertionError("energy-matched output exceeded candidate magnitude")
    direction = (output.astype(np.int16) - original.astype(np.int16)) * delta
    if np.any(direction < 0):
        raise AssertionError("energy-matched output reversed candidate direction")
    component_changes = output != original
    pixel_changes = np.any(component_changes, axis=2)
    return output, {
        "target_energy": target_energy,
        "achieved_energy": achieved,
        "native_energy": native_energy,
        "uniform_scale": alpha,
        "initial_energy": initial_energy,
        "allocated_energy": allocated_energy,
        "correction_components": corrected,
        "changed_components": int(component_changes.sum()),
        "changed_pixels": int(pixel_changes.sum()),
    }
