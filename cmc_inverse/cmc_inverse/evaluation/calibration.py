"""Posterior calibration metrics (Stage 8).

Implements the metrics required by cmc_inverse_coder_prompt.md:506-515:
  - simulation-based calibration (rank histogram)
  - credible interval coverage at chosen levels
  - expected calibration error binned over predicted quantile
  - posterior predictive checks (PPCs) on summary statistics

All functions accept numpy arrays so they're independent of the modelling
framework (torch / tinygrad / etc.). Pass posterior samples in shape
[n_samples, n_examples, ...]; targets in shape [n_examples, ...].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Simulation-based calibration (SBC)
# ---------------------------------------------------------------------------


def sbc_rank(
    posterior_samples: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.int64]:
    """Compute the SBC rank of `target` within posterior samples per example.

    The rank is the number of posterior samples strictly less than the target
    (per-example, per-coordinate). Under perfect calibration the rank is
    discrete-uniform on [0, n_samples].

    Args:
        posterior_samples: [n_samples, n_examples, ...] samples drawn from q(θ|y).
        target:            [n_examples, ...] true values used to generate y.

    Returns:
        ranks:             [n_examples, ...] int64.
    """
    if posterior_samples.shape[1:] != target.shape:
        raise ValueError(
            f"target shape {target.shape} must match posterior_samples[1:] "
            f"= {posterior_samples.shape[1:]}"
        )
    less = (posterior_samples < target[None, ...]).astype(np.int64)
    ranks: NDArray[np.int64] = less.sum(axis=0).astype(np.int64)
    return ranks


def sbc_uniformity_pvalue(ranks: NDArray[np.int64], n_bins: int = 20) -> float:
    """Chi-squared p-value testing rank-histogram uniformity over `n_bins`.

    p-value > 0.05 ⇒ ranks are statistically indistinguishable from uniform
    (well-calibrated). p-value < 0.01 ⇒ rank distribution skews systematically
    (mis-calibrated).
    """
    flat = ranks.ravel()
    if flat.size < n_bins:
        return float("nan")
    n_max = int(flat.max()) + 1
    edges = np.linspace(0, n_max, n_bins + 1)
    counts, _ = np.histogram(flat, bins=edges)
    expected = flat.size / n_bins
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    # Wilson-Hilferty approximation; robust for n_bins up to ~100
    df = n_bins - 1
    z = ((chi2 / df) ** (1.0 / 3.0) - (1 - 2 / (9 * df))) / np.sqrt(2 / (9 * df))
    return float(0.5 * (1.0 - _erf(z / np.sqrt(2.0))))


def _erf(x: float) -> float:
    # Abramowitz-Stegun 7.1.26 — accurate to 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * abs(x))
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t * np.exp(-x * x)
    return float(np.copysign(y, x))


# ---------------------------------------------------------------------------
# Credible-interval coverage
# ---------------------------------------------------------------------------


def credible_interval_coverage(
    posterior_samples: NDArray[np.float64],
    target: NDArray[np.float64],
    level: float = 0.9,
) -> float:
    """Empirical fraction of targets that lie within the equal-tailed CI.

    Args:
        posterior_samples: [n_samples, n_examples, ...]
        target:            [n_examples, ...]
        level:             nominal interval level, e.g. 0.9 for 90% CI.

    Returns:
        coverage: float in [0, 1].
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    alpha = (1.0 - level) / 2.0
    lo = np.quantile(posterior_samples, alpha, axis=0)
    hi = np.quantile(posterior_samples, 1.0 - alpha, axis=0)
    inside = (target >= lo) & (target <= hi)
    return float(inside.mean())


# ---------------------------------------------------------------------------
# Expected calibration error
# ---------------------------------------------------------------------------


@dataclass
class CalibrationCurve:
    """Predicted vs. empirical coverage at a sequence of nominal levels."""

    levels: NDArray[np.float64]
    empirical: NDArray[np.float64]
    ece: float


def calibration_curve(
    posterior_samples: NDArray[np.float64],
    target: NDArray[np.float64],
    levels: NDArray[np.float64] | None = None,
) -> CalibrationCurve:
    """Compute the empirical coverage at each nominal level and the ECE.

    ECE = mean_l |empirical(l) - l|.

    Args:
        posterior_samples: [n_samples, n_examples, ...]
        target:            [n_examples, ...]
        levels:            1-D array of nominal CI levels in (0, 1).

    Returns:
        CalibrationCurve
    """
    if levels is None:
        levels = np.linspace(0.05, 0.95, 19)
    emp = np.array(
        [credible_interval_coverage(posterior_samples, target, lev) for lev in levels],
        dtype=np.float64,
    )
    ece = float(np.mean(np.abs(emp - levels)))
    return CalibrationCurve(levels=levels.astype(np.float64), empirical=emp, ece=ece)


# ---------------------------------------------------------------------------
# Posterior predictive checks
# ---------------------------------------------------------------------------


def posterior_predictive_check(
    predicted_summaries: NDArray[np.float64],
    observed_summaries: NDArray[np.float64],
    bin_levels: NDArray[np.float64] | None = None,
) -> dict[str, float]:
    """Compare distributions of summary statistics (predicted vs. observed).

    Returns a dict of high-level distances:
      - ppc_quantile_distance: mean |q_pred - q_obs| over bin_levels.
      - ppc_in_predicted_90:   fraction of observed summaries inside the
                               predicted 90% interval.

    Args:
        predicted_summaries: [n_pred, n_summaries] or [n_pred] float64.
        observed_summaries:  [n_obs, n_summaries] or [n_obs] float64.
        bin_levels:          quantiles to compare. Defaults to [0.1, 0.5, 0.9].
    """
    if bin_levels is None:
        bin_levels = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    pred = predicted_summaries.reshape(predicted_summaries.shape[0], -1)
    obs = observed_summaries.reshape(observed_summaries.shape[0], -1)
    if pred.shape[1] != obs.shape[1]:
        raise ValueError(f"summary dim mismatch: pred has {pred.shape[1]}, obs has {obs.shape[1]}")

    q_pred = np.quantile(pred, bin_levels, axis=0)
    q_obs = np.quantile(obs, bin_levels, axis=0)
    quantile_distance = float(np.mean(np.abs(q_pred - q_obs)))

    lo = np.quantile(pred, 0.05, axis=0)
    hi = np.quantile(pred, 0.95, axis=0)
    inside = ((obs >= lo) & (obs <= hi)).mean()
    return {
        "ppc_quantile_distance": quantile_distance,
        "ppc_in_predicted_90": float(inside),
    }
