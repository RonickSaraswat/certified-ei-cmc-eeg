"""Prior-aware Laplace diagnostics for certified non-estimable contrasts.

B0 asks whether a local Gaussian/Laplace approximation adds data information or
mostly returns the prior along a contrast direction. All inputs here are in the
same raw parameter coordinate system as the Fisher information matrix.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    THETA_PRIOR_LOG_STD,
    constrain_params,
    _PARAM_RANGE,
)


@dataclass(frozen=True)
class ContrastLaplaceDiagnostic:
    """Variance diagnostics for one scalar contrast.

    Attributes:
        pinv_trap_variance: ``c^T pinv(F) c``. This is intentionally labelled as
            a trap diagnostic, not a posterior covariance.
        posterior_variance: ``c^T (F + Pi)^-1 c`` using the prior precision.
        prior_variance: ``c^T Pi^-1 c``.
        contraction_ratio: ``posterior_variance / prior_variance``.
    """

    pinv_trap_variance: float
    posterior_variance: float
    prior_variance: float
    contraction_ratio: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def local_theta_prior_precision_diag(n_regions: int) -> np.ndarray:
    """Return diagonal prior precision for the ``R * N_PARAMS`` local theta block.

    The local CMC theta block uses the data-matched raw-space prior defined by
    ``THETA_PRIOR_MEAN`` / ``THETA_PRIOR_LOG_STD``. It is not an identity prior.
    """

    if n_regions <= 0:
        raise ValueError(f"n_regions must be positive, got {n_regions}")
    log_std = THETA_PRIOR_LOG_STD.detach().cpu().numpy().astype(np.float64, copy=False)
    single_region_precision = np.exp(-2.0 * log_std)
    return np.tile(single_region_precision, int(n_regions))


def raw_physical_derivative(theta_raw: np.ndarray) -> np.ndarray:
    """Return ``d constrained_theta / d raw_theta`` at ``theta_raw``.

    Args:
        theta_raw: Array shaped ``[..., N_PARAMS]`` in raw unconstrained
            coordinates.

    Returns:
        Array with the same shape as ``theta_raw``.
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.shape[-1] != N_PARAMS:
        raise ValueError(
            f"last dimension must be N_PARAMS={N_PARAMS}, got shape {raw.shape}"
        )
    param_range = _PARAM_RANGE.detach().cpu().numpy().astype(np.float64, copy=False)
    sigmoid = 1.0 / (1.0 + np.exp(-raw))
    return param_range * sigmoid * (1.0 - sigmoid)


def _flat_index(region: int, param_idx: int) -> int:
    return region * N_PARAMS + param_idx


def global_physical_difference_contrast(
    theta_raw: np.ndarray,
    *,
    positive: Sequence[int],
    negative: Sequence[int],
) -> np.ndarray:
    """Gradient of a global mean physical difference in raw theta coordinates.

    The scalar contrast is:

        mean_r mean_{p in positive} theta_phys[r, p]
        -
        mean_r mean_{p in negative} theta_phys[r, p]

    The returned vector is the gradient of that scalar with respect to flattened
    raw theta coordinates. This is the correct coordinate for ``c^T(F+Pi)^-1c``
    when ``F`` is built with respect to raw theta.
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(
            f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}"
        )
    if not positive:
        raise ValueError("positive parameter list must be non-empty")
    if not negative:
        raise ValueError("negative parameter list must be non-empty")
    n_regions = int(raw.shape[0])
    deriv = raw_physical_derivative(raw).reshape(-1)
    contrast = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
    pos_weight = 1.0 / (n_regions * len(positive))
    neg_weight = 1.0 / (n_regions * len(negative))
    for region in range(n_regions):
        for param_idx in positive:
            contrast[_flat_index(region, int(param_idx))] += (
                pos_weight * deriv[_flat_index(region, int(param_idx))]
            )
        for param_idx in negative:
            contrast[_flat_index(region, int(param_idx))] -= (
                neg_weight * deriv[_flat_index(region, int(param_idx))]
            )
    return contrast


def global_log_ratio_contrast(
    theta_raw: np.ndarray,
    *,
    numerator: Sequence[int],
    denominator: Sequence[int],
) -> np.ndarray:
    """Gradient of a global mean log physical ratio in raw theta coordinates.

    The scalar contrast is:

        mean_r mean_{p in numerator} log(theta_phys[r, p])
        -
        mean_r mean_{p in denominator} log(theta_phys[r, p])
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(
            f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}"
        )
    if not numerator:
        raise ValueError("numerator parameter list must be non-empty")
    if not denominator:
        raise ValueError("denominator parameter list must be non-empty")
    n_regions = int(raw.shape[0])
    deriv = raw_physical_derivative(raw).reshape(-1)
    import torch

    phys = (
        constrain_params(torch.as_tensor(raw, dtype=torch.float64))
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )
    contrast = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
    num_weight = 1.0 / (n_regions * len(numerator))
    den_weight = 1.0 / (n_regions * len(denominator))
    for region in range(n_regions):
        for param_idx in numerator:
            j = _flat_index(region, int(param_idx))
            contrast[j] += num_weight * deriv[j] / max(float(phys[j]), 1e-30)
        for param_idx in denominator:
            j = _flat_index(region, int(param_idx))
            contrast[j] -= den_weight * deriv[j] / max(float(phys[j]), 1e-30)
    return contrast


def confounder_scaled_prior_precision(
    prior_precision_diag: np.ndarray,
    contrast: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Scale prior precision orthogonal to a contrast while preserving target prior.

    Let ``Pi`` be the diagonal prior precision and ``c`` the raw-coordinate
    contrast. The scalar prior variance is ``v = c^T Pi^-1 c``. The rank-one
    target precision ``c c^T / v`` preserves that variance. The remaining PSD
    precision ``Pi - c c^T / v`` regularizes confounder directions. This helper
    returns:

        ``Pi_target + scale * (Pi - Pi_target)``

    ``scale=1`` reproduces the original prior. ``scale=0`` keeps only the target
    contrast prior and makes orthogonal/confounding directions flat.
    """

    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError(f"scale must be finite and non-negative, got {scale}")
    prior_diag = np.asarray(prior_precision_diag, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    if prior_diag.ndim != 1:
        raise ValueError(f"prior_precision_diag must be 1-D, got {prior_diag.shape}")
    if c.shape != prior_diag.shape:
        raise ValueError(
            f"contrast shape must match prior precision, got {c.shape} vs {prior_diag.shape}"
        )
    if not np.all(np.isfinite(prior_diag)) or np.any(prior_diag <= 0.0):
        raise ValueError("prior precision diagonal must be finite and positive")
    if not np.all(np.isfinite(c)) or float(np.linalg.norm(c)) <= 0.0:
        raise ValueError("contrast must be finite and non-zero")

    prior_variance = float(np.sum((c * c) / prior_diag))
    target_precision = np.outer(c, c) / max(prior_variance, 1e-300)
    confounder_precision = np.diag(prior_diag) - target_precision
    out = target_precision + float(scale) * confounder_precision
    return _project_symmetric_psd(out)


def laplace_contrast_diagnostic(
    fim: np.ndarray,
    prior_precision_diag: np.ndarray,
    contrast: np.ndarray,
    *,
    rcond: float = 1e-8,
) -> ContrastLaplaceDiagnostic:
    """Compute prior-aware Laplace variance diagnostics for one contrast.

    The posterior covariance is ``(F + Pi)^-1``. The pseudoinverse term is
    returned only to expose the null-space trap and must not be interpreted as
    the posterior covariance.
    """

    fim_np = np.asarray(fim, dtype=np.float64)
    prior_precision = np.asarray(prior_precision_diag, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    if fim_np.ndim != 2 or fim_np.shape[0] != fim_np.shape[1]:
        raise ValueError(f"fim must be square, got shape {fim_np.shape}")
    n_params = fim_np.shape[0]
    if prior_precision.shape == (n_params,):
        prior_precision_matrix = np.diag(prior_precision)
    elif prior_precision.shape == (n_params, n_params):
        prior_precision_matrix = _project_symmetric_psd(prior_precision)
    else:
        raise ValueError(
            "prior precision shape must match FIM dimension; "
            f"got {prior_precision.shape}, expected {(n_params,)} or {(n_params, n_params)}"
        )
    if c.shape != (n_params,):
        raise ValueError(f"contrast shape must be {(n_params,)}, got {c.shape}")
    if not np.all(np.isfinite(fim_np)):
        raise ValueError("fim contains non-finite values")
    if not np.all(np.isfinite(prior_precision_matrix)):
        raise ValueError("prior precision must be finite")
    if not np.all(np.isfinite(c)) or float(np.linalg.norm(c)) <= 0.0:
        raise ValueError("contrast must be finite and non-zero")

    fim_sym = _project_symmetric_psd(fim_np)
    posterior_precision = _project_symmetric_psd(fim_sym + prior_precision_matrix)
    prior_variance = _precision_inverse_quadratic(prior_precision_matrix, c, rcond=rcond)
    posterior_variance = _precision_inverse_quadratic(
        posterior_precision,
        c,
        rcond=rcond,
    )
    pinv_trap_variance = max(float(c @ (np.linalg.pinv(fim_sym, rcond=rcond) @ c)), 0.0)
    contraction = posterior_variance / max(prior_variance, 1e-300)
    return ContrastLaplaceDiagnostic(
        pinv_trap_variance=pinv_trap_variance,
        posterior_variance=posterior_variance,
        prior_variance=prior_variance,
        contraction_ratio=float(contraction),
    )


def _project_symmetric_psd(matrix: np.ndarray) -> np.ndarray:
    """Symmetrize a Fisher matrix and clip negative eigenvalues to zero."""

    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    return (eigvecs * eigvals) @ eigvecs.T


def _precision_inverse_quadratic(
    precision: np.ndarray,
    contrast: np.ndarray,
    *,
    rcond: float,
) -> float:
    """Return ``c^T precision^-1 c`` for PSD precision, allowing singularity."""

    p = _project_symmetric_psd(precision)
    c = np.asarray(contrast, dtype=np.float64)
    # This solve is deliberately not the Fisher rank certificate. The caller may
    # pass a rank-one target prior whose eigenvalue is tiny relative to unrelated
    # likelihood curvature, and dropping it with the FIM rcond would create a
    # false infinite variance. Use LAPACK's machine-precision rank decision, then
    # separately verify that the contrast is in the numerical range.
    solution, *_ = np.linalg.lstsq(p, c, rcond=None)
    residual = p @ solution - c
    max_eig = float(np.linalg.eigvalsh(p).max(initial=0.0))
    residual_tol = (
        1000.0
        * np.finfo(np.float64).eps
        * max(float(p.shape[0]), 1.0)
        * max(max_eig, 1.0)
        * max(float(np.linalg.norm(solution)), 1.0)
    )
    if float(np.linalg.norm(residual)) > residual_tol:
        return float("inf")
    value = float(c @ solution)
    if not np.isfinite(value):
        return float("inf")
    return max(value, 0.0)
