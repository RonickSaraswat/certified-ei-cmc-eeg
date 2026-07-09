"""Tests for cmc_inverse/wholebrain/delays.py — curriculum modes v0/v1/v2.

These complement (not replace) the existing test_network.py legacy delay tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.wholebrain.delays import (
    DelayConfig,
    delay_steps_from_config,
    fractional_delay_lookup,
)


class TestDelayConfig:
    def test_invalid_mode(self) -> None:
        with pytest.raises(ValueError):
            DelayConfig(mode="v9")  # type: ignore[arg-type]

    def test_invalid_velocity(self) -> None:
        with pytest.raises(ValueError):
            DelayConfig(mode="v1", conduction_velocity=0.0)

    def test_invalid_bins(self) -> None:
        with pytest.raises(ValueError):
            DelayConfig(mode="v2", num_bins=0)


class TestDelaySteps:
    def test_v0_zero_delays(self) -> None:
        D = np.array([[0.0, 50.0, 80.0], [50.0, 0.0, 30.0], [80.0, 30.0, 0.0]])
        cfg = DelayConfig(mode="v0", conduction_velocity=10.0)
        steps = delay_steps_from_config(D, dt=1.0, config=cfg)
        assert steps.dtype == np.int64
        assert steps.shape == (3, 3)
        assert (steps == 0).all()

    def test_v1_global_velocity(self) -> None:
        D = np.array([[0.0, 50.0, 100.0], [50.0, 0.0, 30.0], [100.0, 30.0, 0.0]])
        cfg = DelayConfig(mode="v1", conduction_velocity=10.0)
        steps = delay_steps_from_config(D, dt=1.0, config=cfg)
        # 50mm / (10 mm/ms * 1ms) = 5 steps
        assert steps[0, 1] == 5
        assert steps[0, 2] == 10
        assert steps[1, 2] == 3
        # Diagonal forced to 0
        assert steps[0, 0] == 0

    def test_v2_quantises_to_bins(self) -> None:
        # 6 distinct distances; with 2 bins they should compress to 2 unique step values.
        D = np.zeros((4, 4))
        D[0, 1] = D[1, 0] = 10.0
        D[0, 2] = D[2, 0] = 20.0
        D[0, 3] = D[3, 0] = 30.0
        D[1, 2] = D[2, 1] = 40.0
        D[1, 3] = D[3, 1] = 50.0
        D[2, 3] = D[3, 2] = 60.0
        cfg = DelayConfig(mode="v2", conduction_velocity=10.0, num_bins=2)
        steps = delay_steps_from_config(D, dt=1.0, config=cfg)
        off_diag = steps[~np.eye(4, dtype=bool)]
        unique_vals = np.unique(off_diag)
        assert len(unique_vals) <= 2

    def test_invalid_dt(self) -> None:
        D = np.zeros((3, 3))
        cfg = DelayConfig(mode="v1", conduction_velocity=10.0)
        with pytest.raises(ValueError):
            delay_steps_from_config(D, dt=0.0, config=cfg)

    def test_negative_distance_raises(self) -> None:
        D = -np.ones((3, 3))
        cfg = DelayConfig(mode="v1", conduction_velocity=10.0)
        with pytest.raises(ValueError):
            delay_steps_from_config(D, dt=1.0, config=cfg)


class TestFractionalDelayLookup:
    def test_integer_delay_passthrough(self) -> None:
        buf_size = 4
        R = 2
        P = 3
        history = np.zeros((buf_size, R, P))
        history[2, 0, :] = 1.0  # source 0's firing rate at slot 2 is all-ones
        raw = np.zeros((R, R), dtype=np.float64)
        raw[1, 0] = 0.0  # zero delay for target 1 from source 0
        out = fractional_delay_lookup(history, raw, current_idx=2, buf_size=buf_size)
        assert np.allclose(out[1, 0], np.array([1.0, 1.0, 1.0]))

    def test_half_integer_interpolates(self) -> None:
        buf_size = 4
        R = 1
        P = 1
        history = np.zeros((buf_size, R, P))
        history[2, 0, 0] = 1.0
        history[1, 0, 0] = 0.0
        # current_idx=2; delay=0.5 ⇒ between slot 2 (value 1) and slot 1 (value 0) ⇒ 0.5
        raw = np.array([[0.5]])
        out = fractional_delay_lookup(history, raw, current_idx=2, buf_size=buf_size)
        assert abs(out[0, 0, 0] - 0.5) < 1e-9
