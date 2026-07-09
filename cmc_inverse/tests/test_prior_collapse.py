import numpy as np

from cmc_inverse.cmc.node_torch import N_PARAMS, THETA_PRIOR_LOG_STD
from cmc_inverse.evaluation.prior_collapse import (
    confounder_scaled_prior_precision,
    global_log_ratio_contrast,
    global_physical_difference_contrast,
    laplace_contrast_diagnostic,
    local_theta_prior_precision_diag,
)
from cmc_inverse.scripts.run_b0_prior_collapse import parse_noise_stds, parse_prior_scales


def test_laplace_diagnostic_keeps_prior_variance_in_fim_nullspace() -> None:
    fim = np.diag([10.0, 0.0])
    prior_precision = np.array([1.0, 4.0])

    null_contrast = np.array([0.0, 1.0])
    null_diag = laplace_contrast_diagnostic(fim, prior_precision, null_contrast)

    assert null_diag.pinv_trap_variance == 0.0
    assert np.isclose(null_diag.posterior_variance, 0.25)
    assert np.isclose(null_diag.prior_variance, 0.25)
    assert np.isclose(null_diag.contraction_ratio, 1.0)

    identified_contrast = np.array([1.0, 0.0])
    identified_diag = laplace_contrast_diagnostic(fim, prior_precision, identified_contrast)

    assert np.isclose(identified_diag.posterior_variance, 1.0 / 11.0)
    assert np.isclose(identified_diag.prior_variance, 1.0)
    assert identified_diag.contraction_ratio < 0.1


def test_laplace_diagnostic_projects_small_negative_fim_eigenvalues() -> None:
    fim = np.diag([-2.0, 0.0])
    prior_precision = np.array([1.0, 1.0])
    contrast = np.array([1.0, 0.0])

    diag = laplace_contrast_diagnostic(fim, prior_precision, contrast)

    assert diag.posterior_variance >= 0.0
    assert diag.contraction_ratio >= 0.0
    assert np.isclose(diag.contraction_ratio, 1.0)


def test_confounder_scaled_prior_preserves_contrast_prior_variance() -> None:
    prior_precision = np.array([2.0, 8.0])
    contrast = np.array([1.0, 1.0])
    full = confounder_scaled_prior_precision(prior_precision, contrast, scale=1.0)
    target_only = confounder_scaled_prior_precision(prior_precision, contrast, scale=0.0)

    np.testing.assert_allclose(full, np.diag(prior_precision))

    prior_var_full = laplace_contrast_diagnostic(
        np.zeros((2, 2)),
        prior_precision,
        contrast,
    ).prior_variance
    prior_var_target_only = laplace_contrast_diagnostic(
        np.zeros((2, 2)),
        target_only,
        contrast,
    ).prior_variance

    assert np.isclose(prior_var_target_only, prior_var_full)
    eigvals = np.linalg.eigvalsh(target_only)
    assert np.isclose(eigvals[0], 0.0)
    assert eigvals[1] > 0.0


def test_confounder_prior_sweep_separates_prior_imported_contraction() -> None:
    # Data identify only the confounder direction [1, -1]. The target [1, 1]
    # contracts when confounder priors are present, but returns to the target
    # prior as confounder priors are flattened.
    target = np.array([1.0, 1.0])
    confounder = np.array([1.0, -1.0])
    fim = 1000.0 * np.outer(confounder, confounder)
    prior_precision = np.array([1.0, 1.0])

    full_prior = confounder_scaled_prior_precision(prior_precision, target, scale=1.0)
    target_only_prior = confounder_scaled_prior_precision(
        prior_precision, target, scale=0.0
    )

    full_diag = laplace_contrast_diagnostic(fim, full_prior, target)
    target_only_diag = laplace_contrast_diagnostic(fim, target_only_prior, target)

    assert full_diag.contraction_ratio < 1.0
    assert np.isclose(target_only_diag.contraction_ratio, 1.0)


def test_rank_one_target_prior_survives_large_likelihood_eigenvalues() -> None:
    # The target prior can be tiny relative to unrelated likelihood curvature.
    # B0 must still keep c in the range of F + Pi_target; otherwise the
    # confounder-prior sweep falsely reports infinite posterior variance.
    contrast = np.array([1.0, 0.0])
    fim = np.diag([0.0, 1e12])
    target_prior = np.array([[1.0, 0.0], [0.0, 0.0]])

    diag = laplace_contrast_diagnostic(fim, target_prior, contrast)

    assert np.isfinite(diag.posterior_variance)
    assert np.isclose(diag.posterior_variance, 1.0)
    assert np.isclose(diag.contraction_ratio, 1.0)


def test_local_theta_prior_precision_repeats_data_matched_prior_by_region() -> None:
    precision = local_theta_prior_precision_diag(n_regions=2)
    expected_single = np.exp(-2.0 * THETA_PRIOR_LOG_STD.detach().cpu().numpy())

    assert precision.shape == (2 * N_PARAMS,)
    np.testing.assert_allclose(precision[:N_PARAMS], expected_single)
    np.testing.assert_allclose(precision[N_PARAMS:], expected_single)
    assert not np.allclose(precision[:4], np.ones(4))


def test_physical_difference_contrast_uses_raw_chain_rule() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    contrast = global_physical_difference_contrast(raw, positive=(2,), negative=(3,))

    expected = np.zeros(N_PARAMS, dtype=np.float64)
    expected[2] = 1.5  # d H_e / d raw at midpoint: (8 - 2) * 0.25
    expected[3] = -11.25  # d H_i / d raw at midpoint: (60 - 15) * 0.25

    np.testing.assert_allclose(contrast, expected)


def test_log_ratio_contrast_uses_physical_gradient_in_raw_coordinates() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    contrast = global_log_ratio_contrast(raw, numerator=(2,), denominator=(3,))

    expected = np.zeros(N_PARAMS, dtype=np.float64)
    expected[2] = 0.3  # (d H_e / d raw) / H_e = 1.5 / 5.0
    expected[3] = -0.3  # -(d H_i / d raw) / H_i = -11.25 / 37.5

    np.testing.assert_allclose(contrast, expected)


def test_parse_noise_stds_rejects_non_positive_values() -> None:
    assert parse_noise_stds("0.025,0.05,0.1") == [0.025, 0.05, 0.1]

    try:
        parse_noise_stds("0.05,0")
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected non-positive noise std to be rejected")


def test_parse_prior_scales_allows_zero_but_rejects_negative_values() -> None:
    assert parse_prior_scales("1,0.1,0") == [1.0, 0.1, 0.0]

    try:
        parse_prior_scales("1,-0.1")
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("expected negative prior scale to be rejected")
