"""Conduction-delay handling — Stage 2 curriculum (v0..v2).

Versions implemented (cmc_inverse_coder_prompt.md:243-251):
  v0  no delays                   — pass-through
  v1  global conduction velocity  — tau_ij = D_ij / v_global
  v2  distance-binned delays      — quantise per-edge delay to N bins, evenly
                                    spaced over the observed distance range,
                                    then convert to integer steps

v3 (subject-specific delay distribution) and v4 (learnable delay correction)
are explicitly deferred to v0.3 of the project plan.

Linear interpolation of non-integer delay steps is provided by
`fractional_delay_lookup` for callers that want sub-step temporal precision;
the default whole-brain simulator path uses zero-order-hold rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

DelayMode = Literal["v0", "v1", "v2"]


@dataclass(frozen=True)
class DelayConfig:
    mode: DelayMode = "v1"
    conduction_velocity: float = 10.0  # mm / ms
    num_bins: int = 4  # only used when mode == "v2"

    def __post_init__(self) -> None:
        if self.mode not in ("v0", "v1", "v2"):
            raise ValueError(f"unknown delay mode: {self.mode!r}")
        if self.conduction_velocity <= 0.0:
            raise ValueError(f"conduction_velocity must be > 0, got {self.conduction_velocity!r}")
        if self.num_bins < 1:
            raise ValueError(f"num_bins must be >= 1, got {self.num_bins!r}")


def delay_steps_from_config(
    distances: NDArray[np.float64],
    dt: float,
    config: DelayConfig,
) -> NDArray[np.int64]:
    """Build an integer delay-step matrix per the curriculum mode.

    Args:
        distances: [R, R] non-negative tract lengths in mm. Diagonal ignored.
        dt:        integration step in ms; must be > 0.
        config:    DelayConfig.

    Returns:
        delay_steps: [R, R] int64. Diagonal is forced to 0.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    R = distances.shape[0]
    if distances.shape != (R, R):
        raise ValueError(f"distances must be square, got {distances.shape}")
    if np.any(distances < 0):
        raise ValueError("distances must be >= 0")

    if config.mode == "v0":
        return np.zeros((R, R), dtype=np.int64)

    raw = distances / (config.conduction_velocity * dt)

    if config.mode == "v1":
        steps = np.round(raw).astype(np.int64)
    else:
        # v2: quantise to num_bins evenly-spaced bins across the raw range.
        flat = raw[~np.eye(R, dtype=bool)]
        if flat.size == 0 or flat.max() == flat.min():
            steps = np.round(raw).astype(np.int64)
        else:
            edges = np.linspace(flat.min(), flat.max(), config.num_bins + 1)
            centres = 0.5 * (edges[:-1] + edges[1:])
            # Assign each raw value to the nearest bin centre
            idx = np.argmin(np.abs(raw[..., None] - centres[None, None, :]), axis=-1)
            quantised = centres[idx]
            steps = np.round(quantised).astype(np.int64)

    np.fill_diagonal(steps, 0)
    return steps


def fractional_delay_lookup(
    history: NDArray[np.float64],
    raw_steps: NDArray[np.float64],
    current_idx: int,
    buf_size: int,
) -> NDArray[np.float64]:
    """Linearly-interpolate a delayed firing-rate buffer for non-integer delays.

    Args:
        history:    [buf_size, R, P] circular firing-rate history.
        raw_steps:  [R, R] float delay (in steps) — may be non-integer.
        current_idx: index of the most-recently-written slot in `history`.
        buf_size:   length of the circular buffer (>= max(raw_steps) + 1).

    Returns:
        delayed:    [R, R, P] linearly-interpolated firing rates per (target, source).
                    delayed[j, i] is the source-region i firing rate, delayed by
                    raw_steps[j, i] integration steps, intended for use at target j.
    """
    R, _ = raw_steps.shape
    P = history.shape[-1]
    floor = np.floor(raw_steps).astype(np.int64)
    frac = raw_steps - floor.astype(np.float64)
    out = np.zeros((R, R, P), dtype=np.float64)
    for j in range(R):
        for i in range(R):
            d_lo = int(floor[j, i])
            d_hi = d_lo + 1
            idx_lo = (current_idx - d_lo) % buf_size
            idx_hi = (current_idx - d_hi) % buf_size
            f = float(frac[j, i])
            out[j, i] = (1.0 - f) * history[idx_lo, i] + f * history[idx_hi, i]
    return out
