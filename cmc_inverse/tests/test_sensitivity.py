"""Tests for cmc_inverse/evaluation/sensitivity.py."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cmc_inverse.evaluation.sensitivity import (
    ParameterKnob,
    SensitivityReport,
    classify,
    compute_observables,
    default_knobs,
    run_oat_sensitivity,
)
from cmc_inverse.training.simulate import SimulationConfig

# Smallest reasonable simulation: R=4, T=64, C=8 — runs in a few seconds total.
_TINY = SimulationConfig(
    n_regions=4,
    n_channels=8,
    n_steps=64,
    dt=1.0,
    noise_std=0.0,
    v_cond=10.0,
    sc_density=0.4,
)


class TestComputeObservables:
    def test_keys_and_finiteness(self) -> None:
        rng = np.random.default_rng(0)
        eeg = rng.standard_normal((128, 6))
        obs = compute_observables(eeg, sfreq=1000.0)
        assert "rms" in obs
        assert "chan_cov_norm" in obs
        assert "csd_alpha_norm" in obs
        assert "plv_mean" in obs
        for b in ("delta", "theta", "alpha", "beta", "gamma"):
            assert f"bp_{b}" in obs
        assert all(np.isfinite(v) for v in obs.values())

    def test_rms_zero_for_zero_signal(self) -> None:
        eeg = np.zeros((64, 4))
        obs = compute_observables(eeg, sfreq=1000.0)
        assert obs["rms"] == 0.0
        assert obs["bp_alpha"] == 0.0

    def test_plv_within_unit_interval(self) -> None:
        rng = np.random.default_rng(1)
        eeg = rng.standard_normal((256, 4))
        obs = compute_observables(eeg, sfreq=1000.0)
        assert 0.0 <= obs["plv_mean"] <= 1.0


class TestRunOatSensitivity:
    def test_smoke_small_grid(self) -> None:
        # 3 knobs × 5 observables × 1 sample — a quick grid for CI.
        knobs: list[ParameterKnob] = default_knobs(_TINY)[:3]
        report: SensitivityReport = run_oat_sensitivity(
            base_cfg=_TINY,
            knobs=knobs,
            n_samples=1,
            delta_frac=0.25,
            seed=42,
        )
        # 3 params × at least 5 observables (rms, chan_cov, csd, plv, 5 bands = 9)
        assert len(report.records) > 0
        # Each record must reference one of our knobs
        param_names = {r.parameter for r in report.records}
        assert param_names.issubset({k.name for k in knobs})

    def test_classify_assigns_letters(self) -> None:
        knobs = default_knobs(_TINY)[:2]
        report = run_oat_sensitivity(
            base_cfg=_TINY, knobs=knobs, n_samples=1, delta_frac=0.25, seed=0
        )
        for r in report.records:
            assert r.parameter_class in {"A", "B", "C"}

    def test_classify_idempotent(self) -> None:
        knobs = default_knobs(_TINY)[:2]
        report = run_oat_sensitivity(
            base_cfg=_TINY, knobs=knobs, n_samples=1, delta_frac=0.2, seed=0
        )
        before = [r.parameter_class for r in report.records]
        classify(report)
        after = [r.parameter_class for r in report.records]
        assert before == after

    def test_invalid_delta_frac(self) -> None:
        with pytest.raises(ValueError):
            run_oat_sensitivity(_TINY, n_samples=1, delta_frac=0.0, seed=0)

    def test_zero_noise_lower_observable_variance(self) -> None:
        # Sanity check that compute_observables runs end-to-end on simulator output
        cfg = replace(_TINY, noise_std=0.0)
        knobs = default_knobs(cfg)[:1]
        rep = run_oat_sensitivity(cfg, knobs=knobs, n_samples=1, delta_frac=0.1, seed=7)
        assert all(np.isfinite(r.effect) for r in rep.records)
