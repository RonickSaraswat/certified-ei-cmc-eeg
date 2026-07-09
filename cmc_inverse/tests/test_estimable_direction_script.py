from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from cmc_inverse.evaluation.fisher_information import (
    theta_observable_at_raw,
    theta_raw_from_physical,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.run_estimable_direction_naming import (
    _flat_observable_std,
    _parse_band,
    _theta_raw_from_sample,
    _summarize_rows,
    main,
    run_analysis,
)
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def test_summarize_rows_groups_by_snr_when_available() -> None:
    rows = [
        {
            "noise_std": 0.1,
            "snr": 10.0,
            "contrast": "x",
            "contrast_kind": "complete_physical_template_scale0",
            "direct_info": 1.0,
            "pinv_trap_variance": 2.0,
            "posterior_variance": 3.0,
            "prior_variance": 4.0,
            "contraction_ratio": 0.75,
            "prior_sd_delta": 2.0,
            "posterior_sd_delta": np.sqrt(3.0),
        },
        {
            "noise_std": 0.2,
            "snr": 10.0,
            "contrast": "x",
            "contrast_kind": "complete_physical_template_scale0",
            "direct_info": 5.0,
            "pinv_trap_variance": 6.0,
            "posterior_variance": 7.0,
            "prior_variance": 8.0,
            "contraction_ratio": 0.875,
            "prior_sd_delta": np.sqrt(8.0),
            "posterior_sd_delta": np.sqrt(7.0),
        },
    ]

    summary = _summarize_rows(rows)

    assert len(summary) == 1
    assert summary[0]["contrast"] == "x"
    assert summary[0]["snr"] == 10.0
    assert np.isclose(summary[0]["noise_std_median"], 0.15)
    assert np.isclose(summary[0]["direct_info_median"], 3.0)


def test_bem_provider_requires_snr_axis() -> None:
    with pytest.raises(ValueError, match="--snrs is required"):
        main(
            [
                "--config",
                "unused.yaml",
                "--output",
                "unused.json",
                "--lead-field-provider",
                "fsaverage-bem",
            ]
        )


def test_run_analysis_snr_uses_clean_theta_observable_signal_std() -> None:
    seed = 11
    n_steps = 24
    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = make_simulation_config(cfg)
    sim_cfg = replace(sim_cfg, n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sample = simulate_batch(sim_cfg, 1, rng)[0]
    model = InverseModel.from_config(
        cfg,
        lead_field=sample.lead_field,
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    fs = 1000.0 / float(model.simulator.dt)
    theta_raw = theta_raw_from_physical(sample.params.float()).reshape(-1)
    expected_observable = theta_observable_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_raw,
        observable="csd",
        n_steps=n_steps,
        band=_parse_band("1,45"),
        fs=fs,
    )
    expected_signal_std = _flat_observable_std(expected_observable)

    out = run_analysis(
        config=Path("cmc_inverse/configs/small_synthetic.yaml"),
        n_anatomies=1,
        n_steps=n_steps,
        seed=seed,
        observable="csd",
        band_text="1,45",
        noise_stds=[0.025],
        snrs=[40.0],
        threshold_fracs=[0.01],
        n_directions=1,
        top_k=1,
        rcond=1e-8,
        b0_report=None,
        lead_field_provider="sample",
        lead_field_reference="none",
        lead_field_scale="none",
        bem_metadata_output=None,
    )

    actual_signal_std = out["sample_summaries"][0]["observable_signal_std"]
    actual_noise_std = out["sample_summaries"][0]["noise_stds"][0]
    assert actual_signal_std == pytest.approx(expected_signal_std)
    assert actual_noise_std == pytest.approx(expected_signal_std / 40.0)
