import numpy as np
import pytest

from cmc_inverse.cmc.node_torch import N_PARAMS
from cmc_inverse.evaluation.estimable_directions import (
    complete_physical_template_vectors,
    eigenmode_aligned_template_scale0_contraction_rows,
    eigenmode_target_only_diagnostics,
    global_physical_mean_contrast,
    noise_contraction_monotonicity,
    physical_template_vectors,
    project_direction_onto_templates,
    regional_physical_parameter_contrast,
    structural_curvature_rows,
    summarize_eigen_directions,
    template_projection_rows,
    template_projection_sweep_rows,
    template_scale0_contraction_rows,
)


def test_global_physical_mean_contrast_uses_region_average_chain_rule() -> None:
    raw = np.zeros((2, N_PARAMS), dtype=np.float64)

    contrast = global_physical_mean_contrast(raw, param_idx=2)

    expected = np.zeros(2 * N_PARAMS, dtype=np.float64)
    expected[2] = 0.75
    expected[N_PARAMS + 2] = 0.75
    np.testing.assert_allclose(contrast, expected)


def test_regional_physical_parameter_contrast_uses_one_region_chain_rule() -> None:
    raw = np.zeros((2, N_PARAMS), dtype=np.float64)

    contrast = regional_physical_parameter_contrast(raw, region=1, param_idx=3)

    expected = np.zeros(2 * N_PARAMS, dtype=np.float64)
    expected[N_PARAMS + 3] = 11.25
    np.testing.assert_allclose(contrast, expected)


def test_summarize_eigen_directions_names_physical_loadings() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[2, 2] = 10.0
    fim[0, 0] = 2.0

    summaries = summarize_eigen_directions(
        fim,
        raw,
        n_directions=2,
        top_k=3,
        threshold_frac=1e-8,
    )

    assert summaries[0]["rank"] == 1
    assert summaries[0]["top_physical_loadings"][0]["label"] == "region0.H_e"
    assert summaries[0]["top_physical_loadings"][0]["abs_value"] > 0.0
    assert summaries[1]["top_physical_loadings"][0]["label"] == "region0.tau_e"


def test_project_direction_onto_templates_identifies_uniform_h_e_mode() -> None:
    physical_direction = np.zeros(2 * N_PARAMS, dtype=np.float64)
    physical_direction[2] = 1.0
    physical_direction[N_PARAMS + 2] = 1.0
    templates = physical_template_vectors(n_regions=2)

    projections = project_direction_onto_templates(physical_direction, templates)

    by_name = {row["template"]: row for row in projections}
    assert np.isclose(by_name["global_H_e"]["cosine"], 1.0)
    assert np.isclose(by_name["global_H_i"]["cosine"], 0.0)


def test_complete_template_basis_includes_global_pairwise_and_regional_terms() -> None:
    templates = complete_physical_template_vectors(n_regions=2)

    assert "global_physical_mean_H_e" in templates
    assert "global_pair_H_e_minus_H_i" in templates
    assert "global_pair_tau_e_plus_tau_i" in templates
    assert "region1_physical_g8_E_d_to_I_d" in templates
    assert templates["region1_physical_g8_E_d_to_I_d"].shape == (2 * N_PARAMS,)


def test_template_projection_rows_use_full_estimable_subspace_not_max_cosine() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[0, 0] = 10.0
    fim[2, 2] = 10.0
    template = np.zeros(N_PARAMS, dtype=np.float64)
    template[0] = 1.0
    template[2] = 1.0
    templates = {"tau_e_plus_H_e": template, "H_i": np.eye(N_PARAMS)[3]}

    rows = template_projection_rows(
        fim,
        raw,
        templates=templates,
        threshold_frac=0.5,
        rcond=1e-12,
    )

    by_name = {row["template"]: row for row in rows}
    assert np.isclose(by_name["tau_e_plus_H_e"]["projection_fraction"], 1.0)
    assert by_name["tau_e_plus_H_e"]["max_abs_cosine"] < 1.0
    assert np.isclose(by_name["H_i"]["projection_fraction"], 0.0)


def test_template_projection_sweep_rows_report_each_threshold_fraction() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[0, 0] = 10.0
    fim[2, 2] = 0.01
    templates = {"H_e": np.eye(N_PARAMS)[2]}

    rows = template_projection_sweep_rows(
        fim,
        raw,
        templates=templates,
        threshold_fracs=[0.5, 0.001],
        rcond=1e-12,
    )

    by_threshold = {row["threshold_frac"]: row for row in rows}
    assert set(by_threshold) == {0.5, 0.001}
    assert np.isclose(by_threshold[0.5]["projection_fraction"], 0.0)
    assert np.isclose(by_threshold[0.001]["projection_fraction"], 1.0)


def test_template_scale0_contraction_separates_identifiable_and_null_templates() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[2, 2] = 19.0
    prior_precision = np.ones(N_PARAMS, dtype=np.float64)
    templates = {
        "global_H_e": np.eye(N_PARAMS)[2],
        "global_H_i": np.eye(N_PARAMS)[3],
    }

    rows = template_scale0_contraction_rows(
        fim,
        raw,
        prior_precision,
        templates=templates,
        noise_stds=[1.0],
        rcond=1e-12,
    )

    by_name = {row["template"]: row for row in rows}
    assert by_name["global_H_e"]["contraction_ratio"] < 0.1
    assert np.isclose(by_name["global_H_i"]["contraction_ratio"], 1.0)


def test_structural_curvature_rows_classify_noise_invariant_null_direction() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[2, 2] = 25.0
    templates = {
        "global_H_e": np.eye(N_PARAMS)[2],
        "global_H_i": np.eye(N_PARAMS)[3],
    }

    rows = structural_curvature_rows(
        fim,
        raw,
        templates=templates,
        noise_stds=[1.0, 0.5],
        relative_tol=1e-10,
        absolute_tol=1e-12,
    )

    by_name_noise = {(row["template"], row["noise_std"]): row for row in rows}
    assert by_name_noise[("global_H_i", 1.0)]["classification"] == "structural_null"
    assert by_name_noise[("global_H_i", 0.5)]["scaled_normalized_curvature"] == 0.0
    assert by_name_noise[("global_H_i", 1.0)]["conditional_over_direct"] == 0.0
    assert by_name_noise[("global_H_e", 1.0)]["classification"] == "data_curved"
    assert np.isclose(by_name_noise[("global_H_e", 1.0)]["conditional_over_direct"], 1.0)
    assert by_name_noise[("global_H_e", 0.5)]["scaled_normalized_curvature"] > (
        by_name_noise[("global_H_e", 1.0)]["scaled_normalized_curvature"]
    )


def test_structural_curvature_rows_classify_high_direct_confounding_as_structural() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[2, 2] = 25.0
    fim[2, 3] = 25.0
    fim[3, 2] = 25.0
    fim[3, 3] = 25.0
    templates = {"confounded_H_e": np.eye(N_PARAMS)[2]}

    rows = structural_curvature_rows(
        fim,
        raw,
        templates=templates,
        noise_stds=[1.0, 0.25],
        relative_tol=1e-10,
        absolute_tol=1e-12,
        structural_ratio_tol=1e-8,
        rcond=1e-12,
    )

    assert {row["classification"] for row in rows} == {"structural_null"}
    assert all(row["direct_curvature_unscaled"] > 0.0 for row in rows)
    assert all(row["range_residual_fraction"] > 0.0 for row in rows)
    assert all(row["marginal_precision_unscaled"] == 0.0 for row in rows)
    assert all(row["conditional_over_direct"] == 0.0 for row in rows)


def test_eigenmode_target_only_diagnostics_separates_data_and_null_modes() -> None:
    fim = np.diag([10.0, 0.0])
    prior_precision = np.ones(2, dtype=np.float64)

    rows = eigenmode_target_only_diagnostics(
        fim,
        prior_precision,
        noise_stds=[1.0],
        n_modes=2,
        rcond=1e-8,
    )

    assert rows[0]["mode_rank"] == 1
    assert rows[0]["contraction_ratio"] < 0.1
    assert rows[1]["mode_rank"] == 2
    assert np.isclose(rows[1]["contraction_ratio"], 1.0)


def test_eigenmode_aligned_template_contracts_as_named_positive_control() -> None:
    raw = np.zeros((1, N_PARAMS), dtype=np.float64)
    fim = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
    fim[2, 2] = 25.0
    prior_precision = np.ones(N_PARAMS, dtype=np.float64)

    rows = eigenmode_aligned_template_scale0_contraction_rows(
        fim,
        raw,
        prior_precision,
        noise_stds=[1.0],
        n_modes=1,
        rcond=1e-12,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["template"] == "eigenmode_aligned_template_0"
    assert row["contrast_kind"] == "eigenmode_aligned_physical_template_scale0"
    assert row["aligned_mode_rank"] == 1
    assert row["eigenvalue_unscaled"] == pytest.approx(25.0)
    assert row["raw_alignment_abs_cosine"] == pytest.approx(1.0)
    assert row["contraction_ratio"] < 0.1


def test_noise_contraction_monotonicity_flags_decreasing_with_noise() -> None:
    rows = [
        {
            "contrast": "x",
            "confounder_prior_scale": 1.0,
            "noise_std": 0.1,
            "contraction_ratio_median": 0.7,
        },
        {
            "contrast": "x",
            "confounder_prior_scale": 1.0,
            "noise_std": 0.2,
            "contraction_ratio_median": 0.8,
        },
        {
            "contrast": "y",
            "confounder_prior_scale": 1.0,
            "noise_std": 0.1,
            "contraction_ratio_median": 0.9,
        },
        {
            "contrast": "y",
            "confounder_prior_scale": 1.0,
            "noise_std": 0.2,
            "contraction_ratio_median": 0.85,
        },
    ]

    checks = noise_contraction_monotonicity(rows, tolerance=1e-12)

    by_contrast = {row["contrast"]: row for row in checks}
    assert by_contrast["x"]["is_non_decreasing"] is True
    assert by_contrast["y"]["is_non_decreasing"] is False
