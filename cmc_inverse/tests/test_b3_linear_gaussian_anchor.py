from __future__ import annotations

import numpy as np

from cmc_inverse.evaluation.laplace_map import (
    GaussianPrior,
    contrast_gaussian_summary,
    fit_gauss_newton_map_numpy,
    linear_gaussian_closed_form,
)


def test_linear_gaussian_b3_matches_closed_form_posterior() -> None:
    """The generic B3 math must reproduce analytic Bayesian linear regression."""

    a = np.array(
        [
            [1.0, -1.0],
            [0.25, 0.50],
        ],
        dtype=np.float64,
    )
    theta_true = np.array([0.8, -0.3], dtype=np.float64)
    noise_std = 0.2
    y = a @ theta_true + np.array([0.05, -0.02], dtype=np.float64)
    prior = GaussianPrior(
        mean=np.array([0.1, -0.2], dtype=np.float64),
        precision=np.diag([2.0, 0.5]).astype(np.float64),
    )

    closed = linear_gaussian_closed_form(
        design=a,
        y=y,
        noise_std=noise_std,
        prior=prior,
    )
    fitted = fit_gauss_newton_map_numpy(
        predict=lambda theta: a @ theta,
        jacobian=lambda theta: a,
        y=y,
        noise_std=noise_std,
        prior=prior,
        initial_theta=np.zeros(2, dtype=np.float64),
        max_iter=200,
        gradient_tol=1e-10,
    )

    np.testing.assert_allclose(fitted.theta_map, closed.posterior_mean, atol=1e-9)
    np.testing.assert_allclose(
        fitted.posterior_covariance,
        closed.posterior_covariance,
        atol=1e-9,
    )
    assert fitted.gradient_norm < 1e-8
    assert fitted.objective_final <= fitted.objective_initial


def test_confounded_contrast_stays_prior_limited_under_matched_prior() -> None:
    """A contrast in the null direction must remain calibrated and uninformative."""

    design = np.array([[1.0, -1.0]], dtype=np.float64)
    theta_true = np.array([0.3, -0.1], dtype=np.float64)
    y = design @ theta_true
    prior = GaussianPrior(
        mean=np.zeros(2, dtype=np.float64),
        precision=np.eye(2, dtype=np.float64),
    )
    fitted = fit_gauss_newton_map_numpy(
        predict=lambda theta: design @ theta,
        jacobian=lambda theta: design,
        y=y,
        noise_std=0.05,
        prior=prior,
        initial_theta=np.zeros(2, dtype=np.float64),
    )

    blind = np.array([1.0, 1.0], dtype=np.float64)
    summary = contrast_gaussian_summary(
        contrast=blind,
        prior_mean=prior.mean,
        prior_covariance=np.linalg.inv(prior.precision),
        posterior_mean=fitted.theta_map,
        posterior_covariance=fitted.posterior_covariance,
        truth=theta_true,
    )

    assert np.isclose(summary.prior_sd, np.sqrt(2.0), atol=1e-10)
    assert np.isclose(summary.posterior_sd, summary.prior_sd, atol=1e-8)
    assert np.isclose(summary.contraction_ratio, 1.0, atol=1e-8)


def test_tight_prior_false_confidence_signature_is_narrow_but_data_empty() -> None:
    """Narrow posterior alone proves nothing; it must be narrow because prior is narrow."""

    design = np.array([[1.0, -1.0]], dtype=np.float64)
    theta_true = np.array([0.2, -0.2], dtype=np.float64)
    y = design @ theta_true
    prior_sd = 0.025
    prior = GaussianPrior(
        mean=np.zeros(2, dtype=np.float64),
        precision=np.eye(2, dtype=np.float64) / (prior_sd**2),
    )
    fitted = fit_gauss_newton_map_numpy(
        predict=lambda theta: design @ theta,
        jacobian=lambda theta: design,
        y=y,
        noise_std=0.05,
        prior=prior,
        initial_theta=np.zeros(2, dtype=np.float64),
    )

    blind = np.array([1.0, 1.0], dtype=np.float64)
    summary = contrast_gaussian_summary(
        contrast=blind,
        prior_mean=prior.mean,
        prior_covariance=np.linalg.inv(prior.precision),
        posterior_mean=fitted.theta_map,
        posterior_covariance=fitted.posterior_covariance,
        truth=theta_true,
    )

    assert summary.posterior_sd < 0.04
    assert np.isclose(summary.posterior_sd, summary.prior_sd, rtol=1e-6)
    assert np.isclose(summary.posterior_mean, summary.prior_mean, atol=1e-8)
    assert np.isclose(summary.contraction_ratio, 1.0, atol=1e-8)


def test_same_snr_eigenmode_control_contracts_while_named_blind_contrast_does_not() -> None:
    """The same design can identify algebraic modes while missing named contrasts."""

    design = np.array([[1.0, -1.0]], dtype=np.float64)
    theta_true = np.array([0.6, -0.4], dtype=np.float64)
    y = design @ theta_true
    prior = GaussianPrior(
        mean=np.zeros(2, dtype=np.float64),
        precision=np.eye(2, dtype=np.float64),
    )
    fitted = fit_gauss_newton_map_numpy(
        predict=lambda theta: design @ theta,
        jacobian=lambda theta: design,
        y=y,
        noise_std=0.05,
        prior=prior,
        initial_theta=np.zeros(2, dtype=np.float64),
    )

    identified = np.array([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
    blind = np.array([1.0, 1.0], dtype=np.float64) / np.sqrt(2.0)
    prior_cov = np.linalg.inv(prior.precision)
    id_summary = contrast_gaussian_summary(
        contrast=identified,
        prior_mean=prior.mean,
        prior_covariance=prior_cov,
        posterior_mean=fitted.theta_map,
        posterior_covariance=fitted.posterior_covariance,
        truth=theta_true,
    )
    blind_summary = contrast_gaussian_summary(
        contrast=blind,
        prior_mean=prior.mean,
        prior_covariance=prior_cov,
        posterior_mean=fitted.theta_map,
        posterior_covariance=fitted.posterior_covariance,
        truth=theta_true,
    )

    assert id_summary.contraction_ratio < 0.01
    assert np.isclose(blind_summary.contraction_ratio, 1.0, atol=1e-8)
