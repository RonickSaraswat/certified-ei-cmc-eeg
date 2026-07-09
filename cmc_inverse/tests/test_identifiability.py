"""Tests for cmc_inverse/evaluation/identifiability.py.

Designed to be fast: very small R, T, batch — we are checking the plumbing,
not training quality. Recovery quality is checked in the dedicated calibration
suite (test_posterior_calibration.py).
"""

from __future__ import annotations

import pytest
import torch

from cmc_inverse.evaluation.identifiability import (
    DEFAULT_TARGETS,
    PARAM_INDEX,
    _classify,
    run_identifiability,
)
from cmc_inverse.training.simulate import SimulationConfig

_TINY = SimulationConfig(
    n_regions=4,
    n_channels=8,
    n_steps=32,
    dt=1.0,
    noise_std=0.0,
    sc_density=0.4,
)


class TestClassifier:
    def test_class_a_high_coverage_low_contraction(self) -> None:
        assert _classify(coverage=0.9, contraction=0.4) == "A"

    def test_class_b_borderline(self) -> None:
        assert _classify(coverage=0.8, contraction=0.6) == "B"

    def test_class_c_low_coverage(self) -> None:
        assert _classify(coverage=0.3, contraction=0.4) == "C"

    def test_class_c_high_contraction(self) -> None:
        assert _classify(coverage=0.9, contraction=1.5) == "C"


class TestRunIdentifiability:
    def test_default_targets_present(self) -> None:
        for t in DEFAULT_TARGETS:
            assert t in PARAM_INDEX

    def test_smoke_runs_to_completion(self) -> None:
        torch.manual_seed(0)
        report = run_identifiability(
            cfg=_TINY,
            targets=("tau_e", "H_e"),
            n_train=4,
            n_test=2,
            n_epochs=1,
            batch_size=2,
            hidden_dim=8,
            n_iterations=1,
            lr=1e-3,
            seed=0,
        )
        assert len(report.targets) == 2
        names = {t.name for t in report.targets}
        assert names == {"tau_e", "H_e"}
        for t in report.targets:
            assert t.parameter_class in {"A", "B", "C"}
            assert t.n_samples == 2
            assert t.posterior_std >= 0.0
            assert t.prior_std > 0.0
            assert t.contraction >= 0.0

    def test_unknown_target_raises(self) -> None:
        with pytest.raises(ValueError):
            run_identifiability(
                cfg=_TINY,
                targets=("not_a_real_param",),
                n_train=2,
                n_test=1,
                n_epochs=1,
                batch_size=1,
                hidden_dim=8,
            )
