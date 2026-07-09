from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    THETA_PRIOR_MEAN,
    THETA_PRIOR_STD,
    _PARAM_LOW,
    _PARAM_RANGE,
)
from cmc_inverse.evaluation.fisher_information import (
    compute_fim,
    compute_theta_fim_at_raw,
    observable_signal_std,
    theta_observable_at_raw,
    theta_raw_from_physical,
)
from cmc_inverse.evaluation.laplace_map import (
    PriorRegime,
    TorchGaussNewtonConfig,
    build_local_theta_prior,
    fit_torch_gauss_newton_map,
    make_contrast_row,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.run_b3_laplace_map_contrasts import (
    load_tight_prior_manifest,
    main as b3_main,
    parse_args,
    resolve_b3_lead_fields,
    resolve_tight_prior_source,
    tight_prior_std_override_from_manifest,
)
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _one_small_sample() -> tuple[InverseModel, object]:
    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.n_steps = min(int(sim_cfg.n_steps), 24)
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    sample = simulate_batch(sim_cfg, n_samples=1, rng=rng)[0]
    model = InverseModel.from_config(
        cfg,
        lead_field=sample.lead_field,
        n_sim_steps=sim_cfg.n_steps,
        dt=sim_cfg.dt,
    )
    return model, sample


def test_theta_raw_from_physical_inverts_constrain_params_midrange() -> None:
    physical = (_PARAM_LOW + 0.5 * _PARAM_RANGE).reshape(1, N_PARAMS)

    raw = theta_raw_from_physical(physical)

    assert raw.shape == physical.shape
    torch.testing.assert_close(raw, torch.zeros_like(raw), atol=1e-6, rtol=0.0)


def test_compute_theta_fim_at_raw_truth_matches_certificate_compute_fim() -> None:
    model, sample = _one_small_sample()
    theta_raw = theta_raw_from_physical(sample.params.float())

    fim_truth = compute_fim(
        model,
        sample,
        wrt="theta",
        observable="csd",
        n_steps=24,
        band=(1.0, 45.0),
        fs=1000.0 / float(model.simulator.dt),
    )
    fim_at_raw = compute_theta_fim_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_raw.reshape(-1),
        observable="csd",
        n_steps=24,
        band=(1.0, 45.0),
        fs=1000.0 / float(model.simulator.dt),
    )

    torch.testing.assert_close(fim_at_raw, fim_truth, atol=1e-4, rtol=1e-4)
    eigvals = torch.linalg.eigvalsh(0.5 * (fim_at_raw + fim_at_raw.T))
    # J^T J is PSD by construction; allow float32 roundoff relative to the
    # spectrum scale (the forward model and Jacobian are float32).
    psd_floor = -1e-5 * float(eigvals.abs().max().clamp(min=1.0))
    assert float(eigvals.min()) >= psd_floor


def test_torch_gn_map_reports_stationarity_and_psd_precision() -> None:
    model, sample = _one_small_sample()
    fs = 1000.0 / float(model.simulator.dt)
    n_steps = 24
    theta_true_raw = theta_raw_from_physical(sample.params.float()).reshape(-1)
    target = theta_observable_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_true_raw,
        observable="csd",
        n_steps=n_steps,
        band=(1.0, 45.0),
        fs=fs,
    ).detach()
    signal_std = observable_signal_std(
        sample.eeg.float(),
        observable="csd",
        band=(1.0, 45.0),
        fs=fs,
    )
    noise_std = signal_std / 100.0
    prior_mean = THETA_PRIOR_MEAN.repeat(sample.sc.shape[0]).float()
    prior_std = THETA_PRIOR_STD.repeat(sample.sc.shape[0]).float()
    progress_events: list[dict[str, object]] = []

    result = fit_torch_gauss_newton_map(
        predict=lambda raw: theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=raw,
            observable="csd",
            n_steps=n_steps,
            band=(1.0, 45.0),
            fs=fs,
        ),
        y=target,
        noise_std=noise_std,
        prior_mean=prior_mean,
        prior_std=prior_std,
        initial_theta=prior_mean.clone(),
        config=TorchGaussNewtonConfig(max_iter=5, gradient_tol=1e-2),
        progress_callback=progress_events.append,
    )

    assert result.theta_map.shape == theta_true_raw.shape
    assert result.objective_final <= result.objective_initial
    assert np.isfinite(result.gradient_norm)
    assert result.posterior_precision.shape == (
        theta_true_raw.numel(),
        theta_true_raw.numel(),
    )
    eigvals = np.linalg.eigvalsh(result.posterior_precision)
    psd_floor = -1e-6 * float(max(abs(eigvals).max(), 1.0))
    assert float(eigvals.min()) >= psd_floor
    assert result.prediction_mse >= 0.0
    assert result.prediction_mse <= max(10.0 * noise_std**2, 1e-12)
    event_names = {str(item["event"]) for item in progress_events}
    assert "gn_iter_start" in event_names
    assert "gn_iter_linearized" in event_names
    assert all("iteration" in item for item in progress_events)


def test_torch_gn_map_flags_noisy_target_fit_below_noise_floor() -> None:
    model, sample = _one_small_sample()
    fs = 1000.0 / float(model.simulator.dt)
    n_steps = 24
    theta_true_raw = theta_raw_from_physical(sample.params.float()).reshape(-1)
    clean = theta_observable_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_true_raw,
        observable="csd",
        n_steps=n_steps,
        band=(1.0, 45.0),
        fs=fs,
    ).detach()
    signal_std = observable_signal_std(
        sample.eeg.float(),
        observable="csd",
        band=(1.0, 45.0),
        fs=fs,
    )
    noise_std = signal_std / 40.0
    generator = torch.Generator().manual_seed(99)
    noisy_target = clean + noise_std * torch.randn(
        clean.shape,
        generator=generator,
        dtype=clean.dtype,
    )
    prior_mean = THETA_PRIOR_MEAN.repeat(sample.sc.shape[0]).float()
    prior_std = THETA_PRIOR_STD.repeat(sample.sc.shape[0]).float()

    result = fit_torch_gauss_newton_map(
        predict=lambda raw: theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=raw,
            observable="csd",
            n_steps=n_steps,
            band=(1.0, 45.0),
            fs=fs,
        ),
        y=noisy_target,
        noise_std=noise_std,
        prior_mean=prior_mean,
        prior_std=prior_std,
        initial_theta=prior_mean.clone(),
        config=TorchGaussNewtonConfig(
            max_iter=5,
            gradient_tol=1e-2,
            noise_floor_min_fraction=0.05,
        ),
    )

    assert result.prediction_mse >= 0.0
    assert result.noise_variance == noise_std**2
    assert result.overfit_noise_floor_flag == (
        result.prediction_mse < 0.05 * result.noise_variance
    )


def test_build_local_theta_prior_records_matched_and_tight_regimes() -> None:
    n_regions = 2

    matched = build_local_theta_prior(
        n_regions=n_regions,
        regime=PriorRegime.MATCHED_SIMULATOR,
        tight_scale=1.0,
    )
    tight = build_local_theta_prior(
        n_regions=n_regions,
        regime=PriorRegime.TIGHT_DCM_REALISTIC,
        tight_scale=0.1,
    )

    assert matched.mean.shape == (n_regions * N_PARAMS,)
    assert matched.std.shape == (n_regions * N_PARAMS,)
    assert tight.std.shape == matched.std.shape
    assert np.all(tight.std < matched.std)
    assert tight.source.startswith("dcm_realistic_placeholder_requires_source")


def test_build_local_theta_prior_accepts_explicit_tight_source() -> None:
    tight = build_local_theta_prior(
        n_regions=2,
        regime=PriorRegime.TIGHT_DCM_REALISTIC,
        tight_scale=0.1,
        tight_source="dcm_prior_literature_anchor",
    )

    assert tight.source == "dcm_prior_literature_anchor"
    assert tight.scale == pytest.approx(0.1)


def test_make_contrast_row_includes_claim_boundary_columns() -> None:
    row = make_contrast_row(
        method="b3_laplace_map",
        operator="random",
        snr=40.0,
        sample_index=0,
        contrast="toy_blind",
        contrast_kind="toy",
        control_type="named_blind",
        coordinate_system="raw_theta",
        prior_regime="matched_simulator",
        prior_source="simulator_raw_theta_moments",
        prior_scale=1.0,
        certificate_contraction_ratio=1.0,
        posterior_contraction_ratio=1.0,
        prior_sd=1.0,
        posterior_sd=1.0,
        truth_z_score=0.0,
        posterior_shape_flag="gaussian_laplace",
        verdict="calibrated_uninformative",
    )

    for key in (
        "method",
        "operator",
        "snr",
        "sample_index",
        "contrast",
        "control_type",
        "coordinate_system",
        "prior_regime",
        "prior_source",
        "posterior_shape_flag",
        "verdict",
    ):
        assert key in row


def test_b3_cli_accepts_required_logging_arguments(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "1",
            "--n-steps",
            "24",
            "--snrs",
            "3,40",
            "--observable",
            "csd",
            "--band",
            "1,45",
            "--seed",
            "0",
            "--max-iters",
            "10",
            "--gradient-tol",
            "1e-2",
            "--line-search-shrink",
            "0.5",
            "--noise-floor-min-fraction",
            "0.05",
            "--target-noise-mode",
            "noisy",
            "--target-noise-seed",
            "123",
            "--prior-regimes",
            "matched_simulator,tight_dcm_realistic",
            "--tight-prior-scale",
            "0.1",
            "--tight-prior-source",
            "dcm_prior_literature_anchor",
        ]
    )

    assert args.output_dir == tmp_path
    assert args.snrs == [3.0, 40.0]
    assert args.band == (1.0, 45.0)
    assert args.gradient_tol == 1e-2
    assert args.line_search_shrink == 0.5
    assert args.noise_floor_min_fraction == 0.05
    assert args.target_noise_mode == "noisy"
    assert args.target_noise_seed == 123
    assert args.prior_regimes == ["matched_simulator", "tight_dcm_realistic"]
    assert args.tight_prior_source == "dcm_prior_literature_anchor"
    assert args.lead_field_provider == "sample"
    assert args.lead_field_reference == "none"
    assert args.lead_field_scale == "none"


def test_tight_prior_manifest_source_is_structured_and_scale_checked(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings, checked 2026-07-01",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "notes": "Test manifest; replace with actual DCM prior source before paper claims.",
            }
        ),
        encoding="utf-8",
    )

    manifest = load_tight_prior_manifest(
        manifest_path,
        expected_tight_prior_scale=0.1,
    )

    assert manifest.source == "manifest:spm_dcm_cmc_prior_v1"
    assert manifest.data["prior_family"] == "raw_theta_gaussian_scale"
    assert manifest.data["tight_prior_scale"] == pytest.approx(0.1)
    assert manifest.data["parameter_space"] == "raw_theta"
    assert manifest.data["date_checked"] == "2026-07-01"


def test_tight_prior_manifest_requires_raw_theta_parameter_space(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    base_manifest = {
        "source_id": "spm_dcm_cmc_prior_v1",
        "citation": "Documented DCM CMC prior settings",
        "prior_family": "raw_theta_gaussian_scale",
        "tight_prior_scale": 0.1,
        "date_checked": "2026-07-01",
    }

    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="parameter_space"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )

    physical_manifest = {**base_manifest, "parameter_space": "physical"}
    manifest_path.write_text(json.dumps(physical_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="raw_theta"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )


def test_tight_prior_manifest_requires_real_date_checked(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    base_manifest = {
        "source_id": "spm_dcm_cmc_prior_v1",
        "citation": "Documented DCM CMC prior settings",
        "prior_family": "raw_theta_gaussian_scale",
        "tight_prior_scale": 0.1,
        "parameter_space": "raw_theta",
    }

    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="date_checked"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )

    manifest_path.write_text(
        json.dumps({**base_manifest, "date_checked": "YYYY-MM-DD"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="date_checked"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )

    manifest = {**base_manifest, "date_checked": "2026-07-01"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_tight_prior_manifest(
        manifest_path,
        expected_tight_prior_scale=0.1,
    )
    assert loaded.data["date_checked"] == "2026-07-01"


def test_tight_prior_manifest_validates_diag_raw_theta_widths(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    width_sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "explicit H mapping protocol v1",
        "H_i": "explicit H mapping protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    anchor_scope = {
        "tau_e": "dcm_spm_cmc",
        "tau_i": "dcm_spm_cmc",
        "H_e": "sensitivity",
        "H_i": "sensitivity",
        **{f"g{i}": "dcm_spm_cmc" for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": width_sources,
                "anchor_scope_by_param": anchor_scope,
            }
        ),
        encoding="utf-8",
    )

    manifest = load_tight_prior_manifest(
        manifest_path,
        expected_tight_prior_scale=1.0,
    )
    override = tight_prior_std_override_from_manifest(manifest.data)

    assert override is not None
    assert override.shape == (N_PARAMS,)
    assert override[0] == pytest.approx(0.1767766953)
    assert override[2] == pytest.approx(0.25)
    assert override[4] == pytest.approx(0.1767766953)
    assert manifest.data["raw_theta_std_by_param"]["g8"] == pytest.approx(
        0.1767766953
    )
    assert manifest.data["raw_theta_std_source_by_param"]["H_e"] == (
        "explicit H mapping protocol v1"
    )
    assert manifest.data["anchor_scope_by_param"]["H_e"] == "sensitivity"
    assert manifest.data["anchor_scope_by_param"]["g8"] == "dcm_spm_cmc"


def test_tight_prior_manifest_rejects_incomplete_diag_widths(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": {
                    "tau_e": 0.1767766953,
                    "tau_i": 0.1767766953,
                    "H_e": "NEEDS_MAPPING",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="raw_theta_std_by_param"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=1.0,
        )


def test_tight_prior_manifest_rejects_missing_diag_width_sources(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": {
                    "tau_e": "SPM spm_cmc_priors V.T=1/32",
                    "H_e": "EXCLUDE_OR_SENSITIVITY_ONLY",
                },
                "anchor_scope_by_param": {
                    "tau_e": "dcm_spm_cmc",
                    "H_e": "sensitivity",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="raw_theta_std_source_by_param"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=1.0,
        )


def test_tight_prior_manifest_rejects_exclude_placeholder_diag_source(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "EXCLUDE_OR_SENSITIVITY_ONLY",
        "H_i": "explicit H mapping protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    anchor_scope = {
        "tau_e": "dcm_spm_cmc",
        "tau_i": "dcm_spm_cmc",
        "H_e": "sensitivity",
        "H_i": "sensitivity",
        **{f"g{i}": "dcm_spm_cmc" for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": sources,
                "anchor_scope_by_param": anchor_scope,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=1.0,
        )


def test_tight_prior_manifest_rejects_missing_anchor_scope(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "explicit H mapping protocol v1",
        "H_i": "explicit H mapping protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": sources,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="anchor_scope_by_param"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=1.0,
        )


def test_tight_prior_manifest_rejects_h_marked_spm_cmc_anchored(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "explicit H mapping protocol v1",
        "H_i": "explicit H mapping protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    anchor_scope = {
        "tau_e": "dcm_spm_cmc",
        "tau_i": "dcm_spm_cmc",
        "H_e": "dcm_spm_cmc",
        "H_i": "sensitivity",
        **{f"g{i}": "dcm_spm_cmc" for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": sources,
                "anchor_scope_by_param": anchor_scope,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="H_e"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=1.0,
        )


def test_build_local_theta_prior_uses_manifest_std_override() -> None:
    override = np.linspace(0.11, 0.23, N_PARAMS)

    prior = build_local_theta_prior(
        n_regions=2,
        regime=PriorRegime.TIGHT_DCM_REALISTIC,
        tight_scale=1.0,
        tight_source="manifest:diag",
        tight_std_override=override,
    )

    assert prior.source == "manifest:diag"
    assert prior.scale == pytest.approx(1.0)
    np.testing.assert_allclose(prior.std[:N_PARAMS], override)
    np.testing.assert_allclose(prior.std[N_PARAMS:], override)
    np.testing.assert_allclose(
        np.diag(prior.precision)[:N_PARAMS],
        1.0 / np.square(override),
    )


def test_tight_prior_manifest_rejects_scale_mismatch(tmp_path: Path) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.2,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="tight_prior_scale"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )


def test_tight_prior_manifest_rejects_placeholder_like_strings(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "tight_prior_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "REPLACE_WITH_REAL_SOURCE_ID",
                "citation": "Documented DCM CMC prior settings",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=0.1,
        )


def test_resolve_tight_prior_source_copies_manifest_and_blocks_free_label_mix(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "source.json"
    output_dir = tmp_path / "out"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
            }
        ),
        encoding="utf-8",
    )
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(output_dir),
            "--snrs",
            "40",
            "--tight-prior-scale",
            "0.1",
            "--tight-prior-manifest",
            str(manifest_path),
        ]
    )

    source = resolve_tight_prior_source(args)

    assert source == "manifest:spm_dcm_cmc_prior_v1"
    copied = json.loads((output_dir / "tight_prior_manifest.json").read_text())
    assert copied["source_id"] == "spm_dcm_cmc_prior_v1"
    assert copied["parameter_space"] == "raw_theta"

    args_with_both = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(output_dir),
            "--snrs",
            "40",
            "--tight-prior-source",
            "free_text_label",
            "--tight-prior-manifest",
            str(manifest_path),
        ]
    )
    with pytest.raises(ValueError, match="not be combined"):
        resolve_tight_prior_source(args_with_both)


def test_b3_cli_validate_tight_prior_manifest_only_stops_before_b3_outputs(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "source.json"
    output_dir = tmp_path / "out"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
            }
        ),
        encoding="utf-8",
    )

    code = b3_main(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(output_dir),
            "--snrs",
            "40",
            "--tight-prior-scale",
            "0.1",
            "--tight-prior-manifest",
            str(manifest_path),
            "--validate-tight-prior-manifest-only",
        ]
    )

    assert code == 0
    copied = json.loads((output_dir / "tight_prior_manifest.json").read_text())
    assert copied["source_id"] == "spm_dcm_cmc_prior_v1"
    assert copied["tight_prior_scale"] == pytest.approx(0.1)
    validation = json.loads(
        (output_dir / "tight_prior_manifest_validation.json").read_text()
    )
    assert validation["status"] == "valid"
    assert validation["mode"] == "validate_only"
    assert validation["prior_source"] == "manifest:spm_dcm_cmc_prior_v1"
    assert validation["source_id"] == "spm_dcm_cmc_prior_v1"
    assert validation["citation"] == "Documented DCM CMC prior settings"
    assert validation["prior_family"] == "raw_theta_gaussian_scale"
    assert validation["tight_prior_scale"] == pytest.approx(0.1)
    assert validation["parameter_space"] == "raw_theta"
    assert validation["date_checked"] == "2026-07-01"
    assert (output_dir / "run_manifest.json").exists()
    assert not (output_dir / "progress.jsonl").exists()
    assert not (output_dir / "b3_laplace_map_summary.json").exists()
    assert not (output_dir / "b3_laplace_map_contrast_rows.csv").exists()


def test_b3_cli_validate_diag_manifest_only_records_anchor_scope(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "diag_source.json"
    output_dir = tmp_path / "out"
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    width_sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "explicit H sensitivity protocol v1",
        "H_i": "explicit H sensitivity protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    anchor_scope = {
        "tau_e": "dcm_spm_cmc",
        "tau_i": "dcm_spm_cmc",
        "H_e": "sensitivity",
        "H_i": "sensitivity",
        **{f"g{i}": "dcm_spm_cmc" for i in range(9)},
    }
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H sensitivity protocol",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": width_sources,
                "anchor_scope_by_param": anchor_scope,
            }
        ),
        encoding="utf-8",
    )

    code = b3_main(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(output_dir),
            "--snrs",
            "40",
            "--tight-prior-scale",
            "1.0",
            "--tight-prior-manifest",
            str(manifest_path),
            "--validate-tight-prior-manifest-only",
        ]
    )

    assert code == 0
    validation = json.loads(
        (output_dir / "tight_prior_manifest_validation.json").read_text()
    )
    assert validation["prior_family"] == "raw_theta_gaussian_diag"
    assert validation["date_checked"] == "2026-07-01"
    assert validation["has_raw_theta_std_by_param"] is True
    assert validation["has_anchor_scope_by_param"] is True
    assert validation["anchor_scope_by_param"]["H_e"] == "sensitivity"
    assert validation["anchor_scope_by_param"]["g8"] == "dcm_spm_cmc"
    assert validation["anchor_scope_counts"] == {
        "dcm_spm_cmc": 11,
        "sensitivity": 2,
    }


def test_resolve_tight_prior_source_and_validation_writer_support_production_mode(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "source.json"
    output_dir = tmp_path / "out"
    manifest_path.write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
                "date_checked": "2026-07-01",
            }
        ),
        encoding="utf-8",
    )
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(output_dir),
            "--snrs",
            "40",
            "--tight-prior-scale",
            "0.1",
            "--tight-prior-manifest",
            str(manifest_path),
        ]
    )

    source = resolve_tight_prior_source(args)
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import (
        write_tight_prior_manifest_validation,
    )

    assert source is not None
    write_tight_prior_manifest_validation(
        output_dir=output_dir,
        prior_source=source,
        mode="production",
    )

    validation = json.loads(
        (output_dir / "tight_prior_manifest_validation.json").read_text()
    )
    assert validation["mode"] == "production"
    assert validation["prior_source"] == "manifest:spm_dcm_cmc_prior_v1"
    assert validation["parameter_space"] == "raw_theta"
    assert validation["date_checked"] == "2026-07-01"


def test_b3_cli_validate_tight_prior_manifest_only_requires_manifest(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="requires --tight-prior-manifest"):
        b3_main(
            [
                "--config",
                "cmc_inverse/configs/small_synthetic.yaml",
                "--output-dir",
                str(tmp_path / "out"),
                "--snrs",
                "40",
                "--validate-tight-prior-manifest-only",
            ]
        )


def test_resolve_b3_lead_fields_applies_sample_common_average(tmp_path: Path) -> None:
    sample_lead_field = torch.tensor(
        [[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]],
        dtype=torch.float32,
    )
    sample = SimpleNamespace(lead_field=sample_lead_field)
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--snrs",
            "40",
            "--lead-field-reference",
            "common-average",
        ]
    )

    lead_fields, metadata = resolve_b3_lead_fields(
        args=args,
        samples=[sample],
        n_regions=2,
    )

    expected = sample_lead_field.numpy().astype(np.float64)
    expected = expected - expected.mean(axis=0, keepdims=True)
    assert len(lead_fields) == 1
    assert lead_fields[0].dtype == torch.float32
    np.testing.assert_allclose(lead_fields[0].numpy(), expected, atol=1e-7)
    np.testing.assert_allclose(lead_fields[0].numpy().mean(axis=0), 0.0, atol=1e-7)
    assert metadata is not None
    assert metadata["lead_field_provider"] == "sample"
    assert metadata["lead_field_reference"] == "common-average"
    assert metadata["lead_field_scale"] == "none"
    assert metadata["n_channels"] == 3
    assert metadata["n_regions"] == 2
    assert metadata["random_reference_frobenius_norm"] == pytest.approx(
        float(np.linalg.norm(expected))
    )


def test_resolve_b3_lead_fields_rejects_sample_scaling(tmp_path: Path) -> None:
    sample = SimpleNamespace(lead_field=torch.ones((3, 2), dtype=torch.float32))
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--snrs",
            "40",
            "--lead-field-scale",
            "match-random-median-frobenius",
        ]
    )

    with pytest.raises(ValueError, match="scaling is only defined"):
        resolve_b3_lead_fields(args=args, samples=[sample], n_regions=2)


def test_resolve_b3_lead_fields_wires_mocked_bem_reference_scale_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cmc_inverse.eeg.bem_leadfield as bem_module

    sample_raw = np.array(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, 4.0]],
        dtype=np.float64,
    )
    sample = SimpleNamespace(lead_field=torch.tensor(sample_raw, dtype=torch.float32))
    bem_raw = np.array(
        [[1.0, 3.0], [2.0, 5.0], [4.0, 9.0]],
        dtype=np.float64,
    )

    def fake_build_fsaverage_bem_lead_field(spec):
        assert len(spec.label_names) == 2
        return bem_raw.copy(), {"label_names": list(spec.label_names)}

    monkeypatch.setattr(
        bem_module,
        "build_fsaverage_bem_lead_field",
        fake_build_fsaverage_bem_lead_field,
    )
    metadata_path = tmp_path / "bem_metadata.json"
    args = parse_args(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--snrs",
            "40",
            "--lead-field-provider",
            "fsaverage-bem",
            "--lead-field-reference",
            "common-average",
            "--lead-field-scale",
            "match-random-median-frobenius",
            "--bem-metadata-output",
            str(metadata_path),
        ]
    )

    lead_fields, metadata = resolve_b3_lead_fields(
        args=args,
        samples=[sample],
        n_regions=2,
    )

    sample_ref = sample_raw - sample_raw.mean(axis=0, keepdims=True)
    target_norm = float(np.linalg.norm(sample_ref))
    assert len(lead_fields) == 1
    resolved = lead_fields[0].numpy().astype(np.float64)
    assert resolved.shape == (3, 2)
    np.testing.assert_allclose(resolved.mean(axis=0), 0.0, atol=1e-7)
    assert float(np.linalg.norm(resolved)) == pytest.approx(target_norm)
    assert metadata is not None
    assert metadata["lead_field_provider"] == "fsaverage-bem"
    assert metadata["lead_field_reference"] == "common-average"
    assert metadata["lead_field_scale"] == "match-random-median-frobenius"
    assert metadata["n_channels"] == 3
    assert metadata["n_regions"] == 2
    assert metadata_path.exists()
    on_disk = json.loads(metadata_path.read_text())
    assert on_disk["lead_field_provider"] == "fsaverage-bem"
    assert on_disk["final_frobenius_norm"] == pytest.approx(target_norm)


def test_b3_cli_writes_manifest_summary_rows_and_logs(tmp_path: Path) -> None:
    code = b3_main(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "1",
            "--n-steps",
            "24",
            "--snrs",
            "40",
            "--observable",
            "csd",
            "--band",
            "1,45",
            "--seed",
            "7",
            "--max-iters",
            "5",
            "--gradient-tol",
            "1e-2",
            "--noise-floor-min-fraction",
            "0.05",
            "--target-noise-mode",
            "noisy",
            "--target-noise-seed",
            "7",
            "--prior-regimes",
            "matched_simulator",
        ]
    )

    assert code == 0
    assert (tmp_path / "run_manifest.json").exists()
    assert (tmp_path / "environment.log").exists()
    assert (tmp_path / "git_status_short.log").exists()
    diagnostics_path = tmp_path / "map_diagnostics.jsonl"
    assert diagnostics_path.exists()
    diagnostics_text = diagnostics_path.read_text()
    assert "gradient_norm" in diagnostics_text
    assert "overfit_noise_floor_flag" in diagnostics_text
    assert "target_noise_mode" in diagnostics_text
    progress_path = tmp_path / "progress.jsonl"
    assert progress_path.exists()
    progress_text = progress_path.read_text()
    assert '"event": "job_start"' in progress_text
    assert '"event": "gn_iter_start"' in progress_text
    assert '"event": "gn_iter_linearized"' in progress_text
    assert '"event": "job_done"' in progress_text
    assert "elapsed_seconds" in progress_text
    assert (tmp_path / "b3_laplace_map_summary.json").exists()
    rows_csv = tmp_path / "b3_laplace_map_contrast_rows.csv"
    assert rows_csv.exists()
    rows_text = rows_csv.read_text()
    assert "global_H_e_minus_H_i" in rows_text
    assert "eigenmode_0" in rows_text
    import json as _json

    summary = _json.loads((tmp_path / "b3_laplace_map_summary.json").read_text())
    assert summary["n_samples"] == 1
    assert summary["snrs"] == [40.0]


def test_b3_cli_snr_noise_uses_clean_observable_signal_std(tmp_path: Path) -> None:
    seed = 11
    n_steps = 24
    snr = 40.0
    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.n_steps = min(int(sim_cfg.n_steps), n_steps)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sample = simulate_batch(sim_cfg, n_samples=1, rng=rng)[0]
    model = InverseModel.from_config(
        cfg,
        lead_field=sample.lead_field,
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    fs = 1000.0 / float(model.simulator.dt)
    theta_true_raw = theta_raw_from_physical(sample.params.float()).reshape(-1)
    clean_observable = theta_observable_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_true_raw,
        observable="csd",
        n_steps=n_steps,
        band=(1.0, 45.0),
        fs=fs,
    ).detach()
    centered = clean_observable - clean_observable.mean()
    clean_signal_std = float(torch.sqrt(torch.mean(centered * centered)).cpu())

    b3_main(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "1",
            "--n-steps",
            str(n_steps),
            "--snrs",
            str(snr),
            "--observable",
            "csd",
            "--band",
            "1,45",
            "--seed",
            str(seed),
            "--max-iters",
            "2",
            "--gradient-tol",
            "1e9",
            "--target-noise-mode",
            "noisy",
            "--target-noise-seed",
            "11",
            "--prior-regimes",
            "matched_simulator",
        ]
    )

    diagnostics = [
        json.loads(line)
        for line in (tmp_path / "map_diagnostics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert diagnostics
    expected_noise_std = clean_signal_std / snr
    assert diagnostics[0]["noise_variance"] == pytest.approx(expected_noise_std**2)


def test_b3_same_snr_control_contracts_more_than_named_blind_contrast(tmp_path: Path) -> None:
    b3_main(
        [
            "--config",
            "cmc_inverse/configs/small_synthetic.yaml",
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "1",
            "--n-steps",
            "24",
            "--snrs",
            "40",
            "--observable",
            "csd",
            "--band",
            "1,45",
            "--seed",
            "11",
            "--max-iters",
            "10",
            "--gradient-tol",
            "1e-2",
            "--prior-regimes",
            "matched_simulator",
        ]
    )

    with (tmp_path / "b3_laplace_map_contrast_rows.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    eigen_rows = [r for r in rows if r["control_type"] == "eigenmode_positive_control"]
    h_rows = [r for r in rows if r["contrast"] == "global_H_e_minus_H_i"]

    assert eigen_rows
    assert h_rows
    eigen_contraction = min(float(r["posterior_contraction_ratio"]) for r in eigen_rows)
    h_contraction = max(float(r["posterior_contraction_ratio"]) for r in h_rows)
    assert eigen_contraction < 0.95
    assert h_contraction >= 0.50
