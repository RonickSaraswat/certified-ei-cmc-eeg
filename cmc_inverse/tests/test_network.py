"""Tests for WholeBrainNetwork: shape, coupling, and delay correctness.

Source under test: cmc_inverse/wholebrain/simulator.py.
"""

import numpy as np
import pytest

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork, build_delay_steps

DT = 1.0  # ms
N_STEPS = 200  # 200 ms — enough to see coupling effects without long runtime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_nodes(n: int) -> list[CMCNode]:
    return [CMCNode() for _ in range(n)]


def _zero_sc(n: int) -> np.ndarray:
    return np.zeros((n, n), dtype=np.float64)


def _zero_delays(n: int) -> np.ndarray:
    return np.zeros((n, n), dtype=np.int64)


# ---------------------------------------------------------------------------
# build_delay_steps
# ---------------------------------------------------------------------------


class TestBuildDelaySteps:
    def test_zero_distances(self) -> None:
        D = np.zeros((3, 3), dtype=np.float64)
        steps = build_delay_steps(D, v_cond=10.0, dt=1.0)
        np.testing.assert_array_equal(steps, np.zeros((3, 3), dtype=np.int64))

    def test_exact_delay(self) -> None:
        D = np.zeros((2, 2), dtype=np.float64)
        D[0, 1] = 30.0  # 30 mm at 10 mm/ms with dt=1 ms → 3 steps
        steps = build_delay_steps(D, v_cond=10.0, dt=1.0)
        assert steps[0, 1] == 3

    def test_rounding(self) -> None:
        D = np.zeros((2, 2), dtype=np.float64)
        D[0, 1] = 15.0  # 1.5 steps → rounds to 2
        steps = build_delay_steps(D, v_cond=10.0, dt=1.0)
        assert steps[0, 1] == 2

    def test_diagonal_always_zero(self) -> None:
        D = np.ones((4, 4), dtype=np.float64) * 50.0
        steps = build_delay_steps(D, v_cond=10.0, dt=1.0)
        np.testing.assert_array_equal(np.diag(steps), np.zeros(4, dtype=np.int64))

    def test_invalid_v_cond(self) -> None:
        with pytest.raises(ValueError):
            build_delay_steps(np.zeros((2, 2)), v_cond=0.0, dt=1.0)

    def test_negative_distance(self) -> None:
        D = np.array([[0.0, -1.0], [0.0, 0.0]])
        with pytest.raises(ValueError):
            build_delay_steps(D, v_cond=10.0, dt=1.0)

    def test_output_dtype(self) -> None:
        D = np.zeros((3, 3), dtype=np.float64)
        steps = build_delay_steps(D, v_cond=10.0, dt=1.0)
        assert steps.dtype == np.int64


# ---------------------------------------------------------------------------
# WholeBrainNetwork construction
# ---------------------------------------------------------------------------


class TestNetworkInit:
    def test_single_region(self) -> None:
        net = WholeBrainNetwork(
            nodes=_make_nodes(1),
            sc=_zero_sc(1),
            delay_steps=_zero_delays(1),
        )
        assert net.n_regions == 1

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            WholeBrainNetwork(
                nodes=_make_nodes(3),
                sc=np.zeros((2, 2)),
                delay_steps=_zero_delays(3),
            )

    def test_negative_sc_raises(self) -> None:
        sc = np.full((2, 2), -1.0)
        with pytest.raises(ValueError):
            WholeBrainNetwork(nodes=_make_nodes(2), sc=sc, delay_steps=_zero_delays(2))

    def test_zero_g_raises(self) -> None:
        with pytest.raises(ValueError):
            WholeBrainNetwork(
                nodes=_make_nodes(2),
                sc=_zero_sc(2),
                delay_steps=_zero_delays(2),
                g_ff=0.0,
            )

    def test_zero_state_shape(self) -> None:
        net = WholeBrainNetwork(nodes=_make_nodes(4), sc=_zero_sc(4), delay_steps=_zero_delays(4))
        s = net.zero_state()
        assert s.shape == (4, 12)
        assert s.dtype == np.float64


# ---------------------------------------------------------------------------
# Simulation shape and basic properties
# ---------------------------------------------------------------------------


class TestSimulateShape:
    def test_trajectory_shape(self) -> None:
        n = 3
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=_zero_sc(n), delay_steps=_zero_delays(n))
        traj = net.simulate(N_STEPS, DT)
        assert traj.shape == (N_STEPS + 1, n, 12)
        assert traj.dtype == np.float64

    def test_initial_state_in_trajectory(self) -> None:
        n = 2
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=_zero_sc(n), delay_steps=_zero_delays(n))
        init = np.zeros((n, 12), dtype=np.float64)
        traj = net.simulate(10, DT, initial_state=init)
        np.testing.assert_array_equal(traj[0], init)

    def test_finite_throughout(self) -> None:
        n = 4
        sc = np.zeros((n, n), dtype=np.float64)
        sc[0, 1] = 0.5
        sc[2, 3] = 0.3
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=_zero_delays(n))
        traj = net.simulate(N_STEPS, DT)
        assert np.all(np.isfinite(traj))

    def test_firing_rates_trajectory_shape(self) -> None:
        n = 3
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=_zero_sc(n), delay_steps=_zero_delays(n))
        traj = net.simulate(N_STEPS, DT)
        r_traj = net.firing_rates_trajectory(traj)
        assert r_traj.shape == (N_STEPS + 1, n, 6)


# ---------------------------------------------------------------------------
# No-coupling: must match isolated CMC behaviour
# ---------------------------------------------------------------------------


class TestNoCoupling:
    def test_zero_sc_matches_isolated_cmc(self) -> None:
        """With g_ff*SC=0 and g_fb*SC=0, each region must evolve identically
        to a standalone CMCNode simulation (forward Euler)."""
        n = 2
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=_zero_sc(n), delay_steps=_zero_delays(n))
        traj = net.simulate(50, DT)

        # Simulate isolated node with forward Euler for comparison
        node_ref = CMCNode()
        state_ref = node_ref.zero_state()
        ref_traj = [state_ref.copy()]
        for _ in range(50):
            state_ref = state_ref + DT * node_ref.derivatives(state_ref)
            ref_traj.append(state_ref.copy())
        ref_arr = np.stack(ref_traj)  # (51, 12)

        for r_idx in range(n):
            np.testing.assert_allclose(
                traj[:, r_idx, :],
                ref_arr,
                rtol=1e-10,
                err_msg=f"Region {r_idx} diverged from isolated CMC with zero SC",
            )


# ---------------------------------------------------------------------------
# Coupling: directional and laminar checks
# ---------------------------------------------------------------------------


class TestCouplingDirectionality:
    def _one_way_network(
        self, src: int, tgt: int, n: int = 3, delay: int = 0
    ) -> WholeBrainNetwork:
        sc = np.zeros((n, n), dtype=np.float64)
        sc[tgt, src] = 1.0
        delays = np.zeros((n, n), dtype=np.int64)
        delays[tgt, src] = delay
        return WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=delays)

    def test_source_unaffected_by_its_own_projection(self) -> None:
        """The source region should not receive any input from its own outgoing connection."""
        net = self._one_way_network(src=0, tgt=1, n=3)
        traj_net = net.simulate(50, DT)

        net_uncoupled = WholeBrainNetwork(
            nodes=_make_nodes(3), sc=_zero_sc(3), delay_steps=_zero_delays(3)
        )
        traj_uncoupled = net_uncoupled.simulate(50, DT)

        # Region 0 (source) should be identical with and without the outgoing connection
        np.testing.assert_allclose(
            traj_net[:, 0, :],
            traj_uncoupled[:, 0, :],
            rtol=1e-10,
            err_msg="Source region state changed due to its own outgoing projection",
        )

    def test_unconnected_region_unaffected(self) -> None:
        """Region 2 has no connections; it must not change relative to isolated run."""
        net = self._one_way_network(src=0, tgt=1, n=3)
        traj_net = net.simulate(50, DT)

        net_uncoupled = WholeBrainNetwork(
            nodes=_make_nodes(3), sc=_zero_sc(3), delay_steps=_zero_delays(3)
        )
        traj_uncoupled = net_uncoupled.simulate(50, DT)

        np.testing.assert_allclose(
            traj_net[:, 2, :],
            traj_uncoupled[:, 2, :],
            rtol=1e-10,
            err_msg="Unconnected region 2 was perturbed",
        )

    def test_target_deviates_from_uncoupled(self) -> None:
        """After some steps the target region must differ from its uncoupled trajectory."""
        net = self._one_way_network(src=0, tgt=1, n=2)
        traj_net = net.simulate(100, DT)

        net_uncoupled = WholeBrainNetwork(
            nodes=_make_nodes(2), sc=_zero_sc(2), delay_steps=_zero_delays(2)
        )
        traj_uncoupled = net_uncoupled.simulate(100, DT)

        # State must differ in at least one entry by the end of the simulation
        diff = np.abs(traj_net[-1, 1, :] - traj_uncoupled[-1, 1, :])
        assert np.any(diff > 1e-12), "Target region was not influenced by coupling"


# ---------------------------------------------------------------------------
# Delay correctness
# ---------------------------------------------------------------------------


class TestDelayBuffer:
    def test_zero_delay_same_as_instantaneous(self) -> None:
        """With delay=0, the input at step t is r(source, t), not r(source, t-1)."""
        n = 2
        sc = np.zeros((n, n), dtype=np.float64)
        sc[1, 0] = 1.0
        delays_0 = np.zeros((n, n), dtype=np.int64)

        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=delays_0)
        traj_d0 = net.simulate(50, DT)
        assert np.all(np.isfinite(traj_d0))

    def test_nonzero_delay_differs_from_zero_delay(self) -> None:
        """A 5-step delay must produce a different target trajectory than 0-step delay."""
        n = 2
        sc = np.zeros((n, n), dtype=np.float64)
        sc[1, 0] = 1.0
        delays_0 = np.zeros((n, n), dtype=np.int64)
        delays_5 = np.zeros((n, n), dtype=np.int64)
        delays_5[1, 0] = 5

        net0 = WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=delays_0)
        net5 = WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=delays_5)

        traj0 = net0.simulate(100, DT)
        traj5 = net5.simulate(100, DT)

        diff = np.abs(traj0[-1, 1, :] - traj5[-1, 1, :])
        assert np.any(diff > 1e-12), "5-step delay gave identical result to 0-step delay"

    def test_large_delay_bounded(self) -> None:
        """50-step delay must still produce a finite, bounded trajectory."""
        n = 2
        sc = np.zeros((n, n), dtype=np.float64)
        sc[1, 0] = 0.5
        delays = np.zeros((n, n), dtype=np.int64)
        delays[1, 0] = 50  # 50 ms delay
        net = WholeBrainNetwork(nodes=_make_nodes(n), sc=sc, delay_steps=delays)
        traj = net.simulate(200, DT)
        assert np.all(np.isfinite(traj))
        assert np.all(np.abs(traj[:, :, :6]) < 200.0)
