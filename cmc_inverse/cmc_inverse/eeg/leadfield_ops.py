"""Lead-field preprocessing and scale helpers for geometry-controlled comparisons."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _as_2d_float64(matrix: NDArray[np.floating], *, name: str) -> NDArray[np.float64]:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def apply_common_average_reference(
    lead_field: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Apply a channel-space common-average reference projection."""

    matrix = _as_2d_float64(lead_field, name="lead_field")
    return matrix - matrix.mean(axis=0, keepdims=True)


def frobenius_scale_factor(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
) -> float:
    """Return scalar ``a`` so ``||a * source||_F == ||target||_F``."""

    src = _as_2d_float64(source, name="source")
    tgt = _as_2d_float64(target, name="target")
    src_norm = float(np.linalg.norm(src))
    tgt_norm = float(np.linalg.norm(tgt))
    if src_norm <= 0.0:
        raise ValueError("source Frobenius norm must be positive")
    if tgt_norm <= 0.0:
        raise ValueError("target Frobenius norm must be positive")
    return tgt_norm / src_norm


def scale_to_frobenius_norm(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Scale ``source`` by one global scalar to match ``target`` Frobenius norm."""

    src = _as_2d_float64(source, name="source")
    return src * frobenius_scale_factor(src, target)


def scale_to_frobenius_value(
    source: NDArray[np.floating],
    *,
    target_norm: float,
) -> NDArray[np.float64]:
    """Scale ``source`` by one global scalar to match a scalar Frobenius norm."""

    src = _as_2d_float64(source, name="source")
    src_norm = float(np.linalg.norm(src))
    if src_norm <= 0.0:
        raise ValueError("source Frobenius norm must be positive")
    if not np.isfinite(target_norm) or target_norm <= 0.0:
        raise ValueError(f"target_norm must be finite and positive, got {target_norm}")
    return src * (float(target_norm) / src_norm)


def noise_std_from_snr(*, signal_std: float, snr: float) -> float:
    """Convert observable-space signal standard deviation and SNR to noise std."""

    if not np.isfinite(signal_std) or signal_std <= 0.0:
        raise ValueError(f"signal_std must be finite and positive, got {signal_std}")
    if not np.isfinite(snr) or snr <= 0.0:
        raise ValueError(f"snr must be finite and positive, got {snr}")
    return float(signal_std) / float(snr)
