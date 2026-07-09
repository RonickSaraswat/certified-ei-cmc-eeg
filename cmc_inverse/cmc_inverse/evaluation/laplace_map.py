"""B3 Laplace/MAP math: analytic linear-Gaussian anchor and Gauss-Newton fitters.

This module is intentionally numpy-only at import time. The Torch Gauss-Newton
fitter imports torch lazily inside the function so the analytic anchor and the
linear-Gaussian closed form can be tested without a torch install.

The B3 posterior precision is always ``J.T @ J / noise_std**2 + prior_precision``
(Gauss-Newton data term + Gaussian prior precision). The full residual Hessian is
never used because its second-order term can be indefinite and would break the
PSD Laplace comparison. ``pinv(F)`` is never used as a posterior covariance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Callable

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


@dataclass(frozen=True)
class GaussianPrior:
    mean: Array
    precision: Array


@dataclass(frozen=True)
class LinearGaussianPosterior:
    posterior_mean: Array
    posterior_covariance: Array
    posterior_precision: Array


@dataclass(frozen=True)
class LaplaceMapResult:
    theta_map: Array
    posterior_precision: Array
    posterior_covariance: Array
    objective_initial: float
    objective_final: float
    gradient_norm: float
    n_iter: int
    converged: bool


@dataclass(frozen=True)
class ContrastGaussianSummary:
    prior_mean: float
    posterior_mean: float
    truth: float
    prior_sd: float
    posterior_sd: float
    contraction_ratio: float
    truth_z_score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _as_vector(value: Array, *, name: str) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_square(value: Array, *, name: str, n: int | None = None) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got {arr.shape}")
    if n is not None and arr.shape != (n, n):
        raise ValueError(f"{name} must have shape {(n, n)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return 0.5 * (arr + arr.T)


def _solve_spd(precision: Array, rhs: Array) -> Array:
    try:
        return np.linalg.solve(precision, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(precision, rhs, rcond=None)[0]


def _inverse_spd(precision: Array) -> Array:
    eye = np.eye(precision.shape[0], dtype=np.float64)
    return _solve_spd(precision, eye)


def linear_gaussian_closed_form(
    *,
    design: Array,
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
) -> LinearGaussianPosterior:
    a = np.asarray(design, dtype=np.float64)
    obs = _as_vector(y, name="y")
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(
        prior.precision,
        name="prior.precision",
        n=prior_mean.size,
    )
    if a.ndim != 2 or a.shape[1] != prior_mean.size or a.shape[0] != obs.size:
        raise ValueError(
            "design must have shape [n_observations, n_parameters] matching y and prior"
        )
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")
    data_precision = (a.T @ a) / float(noise_std**2)
    posterior_precision = 0.5 * (
        data_precision + prior_precision + data_precision.T + prior_precision.T
    )
    rhs = (a.T @ obs) / float(noise_std**2) + prior_precision @ prior_mean
    posterior_mean = _solve_spd(posterior_precision, rhs)
    posterior_covariance = _inverse_spd(posterior_precision)
    return LinearGaussianPosterior(
        posterior_mean=posterior_mean,
        posterior_covariance=0.5 * (posterior_covariance + posterior_covariance.T),
        posterior_precision=posterior_precision,
    )


def gauss_newton_precision(
    *,
    jacobian: Array,
    noise_std: float,
    prior_precision: Array,
) -> Array:
    j = np.asarray(jacobian, dtype=np.float64)
    if j.ndim != 2:
        raise ValueError(f"jacobian must be 2-D, got {j.shape}")
    prior_p = _as_square(prior_precision, name="prior_precision", n=j.shape[1])
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")
    data_precision = (j.T @ j) / float(noise_std**2)
    return 0.5 * (data_precision + prior_p + data_precision.T + prior_p.T)


def negative_log_posterior_gradient(
    *,
    theta: Array,
    prediction: Array,
    jacobian: Array,
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
) -> Array:
    th = _as_vector(theta, name="theta")
    pred = _as_vector(prediction, name="prediction")
    obs = _as_vector(y, name="y")
    j = np.asarray(jacobian, dtype=np.float64)
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(prior.precision, name="prior.precision", n=th.size)
    if pred.shape != obs.shape or j.shape != (obs.size, th.size):
        raise ValueError("prediction, jacobian, y, and theta shapes are inconsistent")
    residual = pred - obs
    return (j.T @ residual) / float(noise_std**2) + prior_precision @ (th - prior_mean)


def fit_gauss_newton_map_numpy(
    *,
    predict: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
    initial_theta: Array,
    max_iter: int = 100,
    gradient_tol: float = 1e-8,
) -> LaplaceMapResult:
    theta = _as_vector(initial_theta, name="initial_theta").copy()
    obs = _as_vector(y, name="y")
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(prior.precision, name="prior.precision", n=theta.size)
    if prior_mean.shape != theta.shape:
        raise ValueError("prior mean and initial theta shapes differ")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")

    def objective(th: Array) -> float:
        residual = _as_vector(predict(th), name="prediction") - obs
        delta = th - prior_mean
        return float(
            0.5 * np.dot(residual, residual) / float(noise_std**2)
            + 0.5 * delta @ (prior_precision @ delta)
        )

    objective_initial = objective(theta)
    converged = False
    last_grad_norm = float("inf")
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        pred = _as_vector(predict(theta), name="prediction")
        j = np.asarray(jacobian(theta), dtype=np.float64)
        grad = negative_log_posterior_gradient(
            theta=theta,
            prediction=pred,
            jacobian=j,
            y=obs,
            noise_std=noise_std,
            prior=prior,
        )
        last_grad_norm = float(np.linalg.norm(grad))
        if last_grad_norm <= gradient_tol:
            converged = True
            break
        precision = gauss_newton_precision(
            jacobian=j,
            noise_std=noise_std,
            prior_precision=prior_precision,
        )
        step = _solve_spd(precision, grad)
        candidate = theta - step
        old_obj = objective(theta)
        step_scale = 1.0
        accepted = False
        for _ in range(30):
            trial = theta - step_scale * step
            if objective(trial) <= old_obj:
                candidate = trial
                accepted = True
                break
            step_scale *= 0.5
        theta = candidate
        if not accepted:
            break

    final_j = np.asarray(jacobian(theta), dtype=np.float64)
    posterior_precision = gauss_newton_precision(
        jacobian=final_j,
        noise_std=noise_std,
        prior_precision=prior_precision,
    )
    posterior_covariance = _inverse_spd(posterior_precision)
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
    objective_final = objective(theta)
    if not converged:
        final_grad = negative_log_posterior_gradient(
            theta=theta,
            prediction=_as_vector(predict(theta), name="prediction"),
            jacobian=final_j,
            y=obs,
            noise_std=noise_std,
            prior=prior,
        )
        last_grad_norm = float(np.linalg.norm(final_grad))
        converged = last_grad_norm <= gradient_tol
    return LaplaceMapResult(
        theta_map=theta,
        posterior_precision=posterior_precision,
        posterior_covariance=posterior_covariance,
        objective_initial=objective_initial,
        objective_final=objective_final,
        gradient_norm=last_grad_norm,
        n_iter=n_iter,
        converged=converged,
    )


def contrast_gaussian_summary(
    *,
    contrast: Array,
    prior_mean: Array,
    prior_covariance: Array,
    posterior_mean: Array,
    posterior_covariance: Array,
    truth: Array,
) -> ContrastGaussianSummary:
    c = _as_vector(contrast, name="contrast")
    prior_m = _as_vector(prior_mean, name="prior_mean")
    post_m = _as_vector(posterior_mean, name="posterior_mean")
    true_v = _as_vector(truth, name="truth")
    prior_cov = _as_square(prior_covariance, name="prior_covariance", n=c.size)
    post_cov = _as_square(posterior_covariance, name="posterior_covariance", n=c.size)
    if prior_m.shape != c.shape or post_m.shape != c.shape or true_v.shape != c.shape:
        raise ValueError("contrast, means, and truth must share shape")
    prior_var = max(float(c @ (prior_cov @ c)), 0.0)
    post_var = max(float(c @ (post_cov @ c)), 0.0)
    prior_sd = float(np.sqrt(prior_var))
    post_sd = float(np.sqrt(post_var))
    prior_scalar = float(c @ prior_m)
    post_scalar = float(c @ post_m)
    truth_scalar = float(c @ true_v)
    return ContrastGaussianSummary(
        prior_mean=prior_scalar,
        posterior_mean=post_scalar,
        truth=truth_scalar,
        prior_sd=prior_sd,
        posterior_sd=post_sd,
        contraction_ratio=post_var / max(prior_var, 1e-300),
        truth_z_score=(truth_scalar - post_scalar) / max(post_sd, 1e-300),
    )


@dataclass(frozen=True)
class TorchGaussNewtonConfig:
    max_iter: int = 200
    gradient_tol: float = 1e-4
    line_search_shrink: float = 0.5
    min_step_scale: float = 1e-6
    noise_floor_min_fraction: float = 0.0


@dataclass(frozen=True)
class TorchMapResult:
    theta_map: Array
    posterior_precision: Array
    objective_initial: float
    objective_final: float
    gradient_norm: float
    prediction_mse: float
    noise_variance: float
    overfit_noise_floor_flag: bool
    n_iter: int
    converged: bool


def fit_torch_gauss_newton_map(
    *,
    predict: Callable[["torch.Tensor"], "torch.Tensor"],  # noqa: F821
    y: "torch.Tensor",  # noqa: F821
    noise_std: float,
    prior_mean: "torch.Tensor",  # noqa: F821
    prior_std: "torch.Tensor",  # noqa: F821
    initial_theta: "torch.Tensor",  # noqa: F821
    config: TorchGaussNewtonConfig,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> TorchMapResult:
    import torch

    if config.max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if not 0.0 < config.line_search_shrink < 1.0:
        raise ValueError("line_search_shrink must be in (0, 1)")
    if not 0.0 < config.min_step_scale <= 1.0:
        raise ValueError("min_step_scale must be in (0, 1]")
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")

    def emit_progress(item: dict[str, object]) -> None:
        if progress_callback is not None:
            progress_callback(item)

    target = y.detach().float()
    mean = prior_mean.detach().float()
    std = prior_std.detach().float()
    if torch.any(std <= 0.0):
        raise ValueError("prior_std must be positive")
    theta = initial_theta.detach().float().clone().requires_grad_(True)
    prior_precision_diag = 1.0 / std.pow(2)

    def objective(th: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        pred = predict(th)
        residual = pred - target
        data_nll = 0.5 * residual.pow(2).sum() / float(noise_std**2)
        z = (th - mean) / std
        prior_nll = 0.5 * z.pow(2).sum()
        return data_nll + prior_nll, residual.pow(2).mean()

    def prediction_and_jacobian(
        th: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        th_req = th.detach().clone().requires_grad_(True)

        def wrapped(raw: "torch.Tensor") -> "torch.Tensor":
            return predict(raw).reshape(-1)

        pred = wrapped(th_req)
        jac = torch.autograd.functional.jacobian(
            wrapped,
            th_req,
            strict=False,
            vectorize=False,
        ).reshape(pred.numel(), th_req.numel())
        return pred.detach(), jac.detach()

    def precision_and_gradient(
        th: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        pred, jac = prediction_and_jacobian(th)
        residual = pred - target.reshape(-1)
        data_precision = jac.T @ jac / float(noise_std**2)
        prior_precision = torch.diag(prior_precision_diag)
        precision = 0.5 * (
            data_precision
            + prior_precision
            + data_precision.T
            + prior_precision.T
        )
        gradient = jac.T @ residual / float(noise_std**2)
        gradient = gradient + prior_precision_diag * (th.detach() - mean)
        return precision, gradient, pred, residual

    with torch.enable_grad():
        first_obj, _ = objective(theta)
        objective_initial = float(first_obj.detach().cpu())
        final_obj = first_obj.detach()
        final_mse = torch.tensor(float("nan"))
        gradient_norm = float("inf")
        converged = False
        n_iter = 0
        for n_iter in range(1, config.max_iter + 1):
            emit_progress(
                {
                    "event": "gn_iter_start",
                    "iteration": int(n_iter),
                    "max_iter": int(config.max_iter),
                }
            )
            precision, gradient, _, _ = precision_and_gradient(theta)
            gradient_norm = float(gradient.detach().norm().cpu())
            current_obj, current_mse = objective(theta)
            final_obj = current_obj.detach()
            final_mse = current_mse.detach()
            emit_progress(
                {
                    "event": "gn_iter_linearized",
                    "iteration": int(n_iter),
                    "max_iter": int(config.max_iter),
                    "objective": float(current_obj.detach().cpu()),
                    "gradient_norm": float(gradient_norm),
                    "prediction_mse": float(current_mse.detach().cpu()),
                    "converged": bool(gradient_norm <= config.gradient_tol),
                }
            )
            if gradient_norm <= config.gradient_tol:
                converged = True
                break
            jitter = 1e-6 * torch.eye(
                precision.shape[0],
                dtype=precision.dtype,
                device=precision.device,
            )
            step = torch.linalg.solve(precision + jitter, gradient)
            step_scale = 1.0
            accepted = False
            n_line_search = 0
            while step_scale >= config.min_step_scale:
                n_line_search += 1
                candidate = (theta.detach() - step_scale * step).requires_grad_(True)
                candidate_obj, candidate_mse = objective(candidate)
                if float(candidate_obj.detach().cpu()) <= float(current_obj.detach().cpu()):
                    theta = candidate
                    final_obj = candidate_obj.detach()
                    final_mse = candidate_mse.detach()
                    accepted = True
                    break
                step_scale *= config.line_search_shrink
            emit_progress(
                {
                    "event": "gn_iter_done",
                    "iteration": int(n_iter),
                    "max_iter": int(config.max_iter),
                    "accepted": bool(accepted),
                    "step_scale": float(step_scale),
                    "line_search_evaluations": int(n_line_search),
                    "objective": float(final_obj.detach().cpu()),
                    "prediction_mse": float(final_mse.detach().cpu()),
                    "gradient_norm": float(gradient_norm),
                }
            )
            if not accepted:
                break
        posterior_precision, final_gradient, _, _ = precision_and_gradient(theta)
        gradient_norm = float(final_gradient.detach().norm().cpu())
        if gradient_norm <= config.gradient_tol:
            converged = True
        final_obj, final_mse = objective(theta)
    prediction_mse = float(final_mse.detach().cpu())
    noise_variance = float(noise_std**2)
    return TorchMapResult(
        theta_map=theta.detach().cpu().numpy().astype(np.float64),
        posterior_precision=posterior_precision.detach().cpu().numpy().astype(np.float64),
        objective_initial=objective_initial,
        objective_final=float(final_obj.detach().cpu()),
        gradient_norm=float(gradient_norm),
        prediction_mse=prediction_mse,
        noise_variance=noise_variance,
        overfit_noise_floor_flag=(
            config.noise_floor_min_fraction > 0.0
            and prediction_mse < config.noise_floor_min_fraction * noise_variance
        ),
        n_iter=int(n_iter),
        converged=bool(converged),
    )


class PriorRegime(StrEnum):
    MATCHED_SIMULATOR = "matched_simulator"
    TIGHT_DCM_REALISTIC = "tight_dcm_realistic"


@dataclass(frozen=True)
class LocalThetaPrior:
    mean: Array
    std: Array
    precision: Array
    regime: str
    source: str
    scale: float


def build_local_theta_prior(
    *,
    n_regions: int,
    regime: PriorRegime,
    tight_scale: float,
    tight_source: str | None = None,
    tight_std_override: Array | None = None,
) -> LocalThetaPrior:
    from cmc_inverse.cmc.node_torch import THETA_PRIOR_MEAN, THETA_PRIOR_STD

    if n_regions <= 0:
        raise ValueError("n_regions must be positive")
    if not np.isfinite(tight_scale) or tight_scale <= 0.0:
        raise ValueError("tight_scale must be finite and positive")
    mean = THETA_PRIOR_MEAN.detach().cpu().numpy().astype(np.float64)
    std = THETA_PRIOR_STD.detach().cpu().numpy().astype(np.float64)
    source = "simulator_raw_theta_moments"
    scale = 1.0
    if regime == PriorRegime.TIGHT_DCM_REALISTIC:
        if tight_std_override is None:
            std = std * float(tight_scale)
        else:
            override = np.asarray(tight_std_override, dtype=np.float64)
            if override.shape != std.shape:
                raise ValueError(
                    "tight_std_override must have shape "
                    f"{std.shape}, got {override.shape}"
                )
            if not np.all(np.isfinite(override)) or np.any(override <= 0.0):
                raise ValueError("tight_std_override must be finite and positive")
            std = override
        source = (
            "dcm_realistic_placeholder_requires_source_before_manuscript"
            if tight_source is None
            else str(tight_source).strip()
        )
        if not source:
            raise ValueError("tight_source must be non-empty when provided")
        scale = float(tight_scale)
    elif regime != PriorRegime.MATCHED_SIMULATOR:
        raise ValueError(f"unknown prior regime {regime!r}")
    full_mean = np.tile(mean, int(n_regions))
    full_std = np.tile(std, int(n_regions))
    precision = np.diag(1.0 / np.square(full_std))
    return LocalThetaPrior(
        mean=full_mean,
        std=full_std,
        precision=precision,
        regime=str(regime),
        source=source,
        scale=scale,
    )


def make_contrast_row(**kwargs: object) -> dict[str, object]:
    required = {
        "method",
        "operator",
        "snr",
        "sample_index",
        "contrast",
        "contrast_kind",
        "control_type",
        "coordinate_system",
        "prior_regime",
        "prior_source",
        "prior_scale",
        "certificate_contraction_ratio",
        "posterior_contraction_ratio",
        "prior_sd",
        "posterior_sd",
        "truth_z_score",
        "posterior_shape_flag",
        "verdict",
    }
    missing = sorted(required.difference(kwargs))
    if missing:
        raise ValueError(f"missing contrast row fields: {missing}")
    return dict(kwargs)
