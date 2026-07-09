"""Regression tests for same-anatomy batching in training scripts."""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.train_reduced_inverse import _stack_batch
from cmc_inverse.training.simulate import SimulationConfig, simulate_grouped_batches


def test_stack_batch_accepts_same_anatomy_group() -> None:
    rng = np.random.default_rng(0)
    cfg = SimulationConfig(n_regions=3, n_channels=5, n_steps=8)
    group = simulate_grouped_batches(cfg, n_anatomies=1, samples_per_anatomy=2, rng=rng)[0]

    stacked = _stack_batch(group)

    assert stacked["eeg"].shape[0] == 2
    assert stacked["trajectory"].shape[0] == 2
    assert stacked["sc"].shape == (3, 3)
    assert stacked["lead_field"].shape == (5, 3)


def test_stack_batch_rejects_mixed_anatomies() -> None:
    rng = np.random.default_rng(1)
    cfg = SimulationConfig(n_regions=3, n_channels=5, n_steps=8)
    groups = simulate_grouped_batches(cfg, n_anatomies=2, samples_per_anatomy=1, rng=rng)

    with pytest.raises(ValueError, match="different SC matrix"):
        _stack_batch([groups[0][0], groups[1][0]])


def test_model_lead_field_rotation_does_not_mutate_samples() -> None:
    rng = np.random.default_rng(2)
    cfg = SimulationConfig(n_regions=3, n_channels=5, n_steps=8)
    groups = simulate_grouped_batches(cfg, n_anatomies=2, samples_per_anatomy=2, rng=rng)
    first_lead_before = groups[0][0].lead_field.clone()

    model = InverseModel(
        n_eeg_channels=5,
        n_regions=3,
        hidden_dim=8,
        lead_field=groups[0][0].lead_field,
        n_sim_steps=8,
    )
    model.set_lead_field(groups[1][0].lead_field)

    assert np.allclose(groups[0][0].lead_field.numpy(), first_lead_before.numpy())
    _stack_batch(groups[0])
