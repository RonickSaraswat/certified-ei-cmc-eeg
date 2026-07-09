"""Tests for cmc_inverse/cmc/node.py — shape, stability, and scientific correctness."""

import numpy as np
import pytest

from cmc_inverse.cmc.integrate import rk4
from cmc_inverse.cmc.node import CMCNode, CorticalType, _build_weight_matrix

DT = 1.0  # ms
T_SIM = 1000  # steps → 1 second of simulation


class TestWeightMatrix:
    def test_shape(self) -> None:
        gains = np.full(9, 128.0)
        W = _build_weight_matrix(gains, CorticalType.GRANULAR)
        assert W.shape == (6, 6)

    def test_known_signs(self) -> None:
        gains = np.ones(9, dtype=np.float64) * 10.0
        W = _build_weight_matrix(gains, CorticalType.GRANULAR)
        # Inhibitory projections must be negative
        assert W[0, 1] < 0  # I_s → E_s
        assert W[2, 3] < 0  # I_g → E_g
        assert W[4, 5] < 0  # I_d → E_d
        # Excitatory projections must be positive
        assert W[0, 2] > 0  # E_g → E_s
        assert W[0, 4] > 0  # E_d → E_s
        assert W[1, 0] > 0  # E_s → I_s

    def test_agranular_zeros_l4(self) -> None:
        gains = np.ones(9, dtype=np.float64) * 128.0
        W = _build_weight_matrix(gains, CorticalType.AGRANULAR)
        assert np.all(W[2, :] == 0)
        assert np.all(W[3, :] == 0)
        assert np.all(W[:, 2] == 0)
        assert np.all(W[:, 3] == 0)

    def test_diagonal_is_zero(self) -> None:
        gains = np.ones(9, dtype=np.float64) * 128.0
        W = _build_weight_matrix(gains, CorticalType.GRANULAR)
        np.testing.assert_array_equal(np.diag(W), np.zeros(6))

    def test_zero_gains_gives_zero_matrix(self) -> None:
        gains = np.zeros(9, dtype=np.float64)
        W = _build_weight_matrix(gains, CorticalType.GRANULAR)
        np.testing.assert_array_equal(W, np.zeros((6, 6)))


class TestCMCNodeInit:
    def test_default_construction(self) -> None:
        node = CMCNode()
        assert node.tau_e == 4.0
        assert node.tau_i == 16.0
        assert node.W.shape == (6, 6)

    def test_invalid_tau(self) -> None:
        with pytest.raises(ValueError):
            CMCNode(tau_e=-1.0)
        with pytest.raises(ValueError):
            CMCNode(tau_i=0.0)

    def test_invalid_gains(self) -> None:
        bad_gains = np.full(9, -1.0)
        with pytest.raises(ValueError):
            CMCNode(gains=bad_gains)

    def test_zero_state_shape(self) -> None:
        node = CMCNode()
        s = node.zero_state()
        assert s.shape == (12,)
        assert s.dtype == np.float64
        np.testing.assert_array_equal(s, np.zeros(12))


class TestCMCDerivatives:
    def test_output_shape(self) -> None:
        node = CMCNode()
        ds = node.derivatives(node.zero_state())
        assert ds.shape == (12,)

    def test_zero_state_derivatives_finite(self) -> None:
        node = CMCNode()
        ds = node.derivatives(node.zero_state())
        assert np.all(np.isfinite(ds))

    def test_external_input_shape_error(self) -> None:
        node = CMCNode()
        with pytest.raises(ValueError):
            node.derivatives(node.zero_state(), external_input=np.zeros(5))

    def test_firing_rates_bounded(self) -> None:
        node = CMCNode()
        r = node.firing_rates(node.zero_state())
        assert r.shape == (6,)
        assert np.all(r >= 0)
        assert np.all(r <= node.r_max)


class TestCMCStability:
    """Scientific checks — simulate 1 second and verify physiological plausibility."""

    def _simulate(
        self,
        node: CMCNode,
        external_input: np.ndarray | None = None,
    ) -> np.ndarray:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            return node.derivatives(y, external_input)

        return rk4(f, node.zero_state(), dt=DT, n_steps=T_SIM)

    def test_zero_input_bounded(self) -> None:
        node = CMCNode()
        traj = self._simulate(node)
        v = traj[:, :6]
        assert np.all(np.abs(v) < 100.0), f"v exceeded ±100 mV; max={np.abs(v).max():.2f}"

    def test_zero_input_finite(self) -> None:
        node = CMCNode()
        traj = self._simulate(node)
        assert np.all(np.isfinite(traj))

    def test_step_input_does_not_diverge(self) -> None:
        node = CMCNode()
        ext = np.zeros(6, dtype=np.float64)
        ext[0] = node.r_max  # step drive at maximal physiological level (r_max in ms⁻¹)
        traj = self._simulate(node, external_input=ext)
        v = traj[:, :6]
        assert np.all(np.isfinite(traj))
        assert np.all(np.abs(v) < 100.0), "State diverged under maximal step input"

    def test_agranular_l4_state_frozen(self) -> None:
        # In agranular cortex, L4 (E_g=index 2, I_g=index 3) populations receive no drive.
        # Their state (v and u) must remain at zero throughout — they have no dynamics.
        # Note: firing_rates(v=0) = sigmoid(0) ≈ resting rate, which is nonzero;
        #       testing the state (not firing rate) is the correct silence criterion.
        node = CMCNode(cortical_type=CorticalType.AGRANULAR)
        traj = self._simulate(node)
        np.testing.assert_array_equal(traj[:, 2], 0.0, err_msg="v_Eg should stay at zero")
        np.testing.assert_array_equal(traj[:, 3], 0.0, err_msg="v_Ig should stay at zero")
        np.testing.assert_array_equal(traj[:, 8], 0.0, err_msg="u_Eg should stay at zero")
        np.testing.assert_array_equal(traj[:, 9], 0.0, err_msg="u_Ig should stay at zero")

    def test_firing_rates_bounded_during_sim(self) -> None:
        node = CMCNode()
        traj = self._simulate(node)
        r_full = np.array([node.firing_rates(traj[t]) for t in range(T_SIM + 1)])
        assert np.all(r_full >= 0)
        assert np.all(r_full <= node.r_max)
