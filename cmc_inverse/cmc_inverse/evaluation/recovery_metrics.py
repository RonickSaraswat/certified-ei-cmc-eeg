"""Recovery metrics for global FF/FB inference.

Two evaluation surfaces, used by both ``run_map_baseline.py`` and
``run_amortized_g_recovery.py``:

1. Edge-level metrics on the complete coupling matrices ``g_ff/g_fb``, masked to
   nonzero structural support. These are the "is the inferred matrix close to
   the truth" numbers. Under the legacy ``scalar_times_sc`` synthetic, raw SC
   alone scores +1.0 on this metric; under ``edgewise`` synthetic it drops.

2. Residual-edge-gain metrics on ``g / sc`` (per-edge gain), masked to support.
   Under both synthetic modes, any predictor proportional to SC collapses to a
   constant on this metric, so its correlation is zero. This is the metric
   that actually tests edgewise FF/FB recovery from EEG, independent of
   structural geometry.

Three reference baselines are computed alongside any estimator:

- ``raw_sc``: predict ``g_hat = sc``. Confounded by structural geometry under
  the legacy synthetic; uninformative on residual gains.
- ``structural_base``: predict ``g_hat = G(SC)`` where G is the connectome
  operator. Same family as raw SC; differs only by row normalization plus
  polysynaptic mass. Also uninformative on residual gains.
- ``sample_mean``: predict the mean estimator output across the test set,
  applied identically to every sample. Reports how much "constant across
  samples" predicts.

The decisive recovery claim is that the estimator beats all three baselines
on the residual-edge-gain metric. Edge-level correlation alone can be
trivially saturated under ``scalar_times_sc`` synthetic and is reported only
for backward comparison.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def pearson(x: NDArray[np.floating], y: NDArray[np.floating]) -> float:
    """Pearson correlation; returns NaN if either side has zero variance."""
    x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
    y_flat = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_flat.size < 2 or x_flat.std() <= 1e-12 or y_flat.std() <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x_flat, y_flat)[0, 1])


def edge_metrics(
    truth: NDArray[np.floating],
    pred: NDArray[np.floating],
) -> dict[str, float]:
    """Edge-level metrics on the complete coupling matrix, masked to truth support.

    Returns corr and MAE both on all entries and on nonzero-truth entries, plus
    a sign-flag indicating positive nonzero correlation. NaN when no support.
    """
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mask = np.abs(truth) > 1e-12
    out: dict[str, float] = {
        "corr_all": pearson(truth, pred),
        "mae_all": float(np.abs(pred - truth).mean()),
        "truth_mean": float(truth.mean()),
        "pred_mean": float(pred.mean()),
    }
    if mask.any():
        out["corr_nonzero"] = pearson(truth[mask], pred[mask])
        out["mae_nonzero"] = float(np.abs(pred[mask] - truth[mask]).mean())
        out["positive_corr_nonzero"] = float(out["corr_nonzero"] > 0.0)
    else:
        out["corr_nonzero"] = float("nan")
        out["mae_nonzero"] = float("nan")
        out["positive_corr_nonzero"] = float("nan")
    return out


def residual_gain_metrics(
    truth: NDArray[np.floating],
    pred: NDArray[np.floating],
    sc: NDArray[np.floating],
    sc_floor: float = 1e-6,
) -> dict[str, float]:
    """Metrics on per-edge gain ``g / sc``, masked to structural support.

    Under ``edgewise`` synthetic truth this is the load-bearing metric: it
    cancels the structural-magnitude pattern that both raw SC and the
    structural base also carry, leaving only the per-edge gain variation that
    EEG-driven inference must recover.

    Edges with sc below ``sc_floor`` are excluded from the residual to avoid
    division blow-up. The mask is ``sc > sc_floor``.
    """
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    mask = sc > sc_floor
    if not mask.any():
        return {
            "corr_residual": float("nan"),
            "mae_residual": float("nan"),
            "n_edges": 0,
            "truth_residual_std": float("nan"),
            "pred_residual_std": float("nan"),
        }
    e_truth = truth[mask] / sc[mask]
    e_pred = pred[mask] / sc[mask]
    return {
        "corr_residual": pearson(e_truth, e_pred),
        "mae_residual": float(np.abs(e_pred - e_truth).mean()),
        "n_edges": int(mask.sum()),
        "truth_residual_std": float(e_truth.std()),
        "pred_residual_std": float(e_pred.std()),
    }


def all_metrics(
    truth: NDArray[np.floating],
    pred: NDArray[np.floating],
    sc: NDArray[np.floating],
) -> dict[str, float]:
    """Combined per-sample metrics: edge-level plus residual-edge-gain.

    Returned dict keys are prefixed: ``edge.*`` and ``residual.*``.
    """
    out: dict[str, float] = {}
    for k, v in edge_metrics(truth, pred).items():
        out[f"edge.{k}"] = v
    for k, v in residual_gain_metrics(truth, pred, sc).items():
        out[f"residual.{k}"] = v
    return out


def mean_metric(rows: list[dict], path: str) -> float:
    """Average a dotted metric path across rows, ignoring NaN."""
    keys = path.split(".")
    vals: list[float] = []
    for row in rows:
        cur: object = row
        for k in keys:
            cur = cur[k] if isinstance(cur, dict) else float("nan")  # type: ignore[index]
        try:
            v = float(cur)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")
