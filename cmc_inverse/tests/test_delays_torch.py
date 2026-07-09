"""Tests for differentiable conduction-delay support (delays_torch.py).

Covers:
- FractionalDelayBuffer: output shapes, zero-delay identity, linear interpolation.
- compute_tau: gradient flows through v_cond.
- DelayedCMCSimulator: shapes, finite outputs, gradient w.r.t. v_cond.
- SC^2 fix verification: CMCSimulator no longer multiplies by SC internally.
"""

import numpy as np
import pytest
import torch

from cmc_inverse.cmc.delays_torch import (
    DelayedCMCSimulator,
    FractionalDelayBuffer,
    compute_tau,
)
from cmc_inverse.cmc.node_torch import (
    CMCSimulator,
    N_PARAMS,
    N_STATE,
    constrain_params,
)
from cmc_inverse.wholebrain.delays import fractional_delay_lookup

B = 2
R = 4
P = 6
T = 10


# ---------------------------------------------------------------------------
# FractionalDelayBuffer
# ---------------------------------------------------------------------------


class TestFractionalDelayBuffer:
    def test_zero_delay_is_identity(self) -> None:
        """A delay of 0 should return the most recently pushed tensor."""
        buf = FractionalDelayBuffer(max_delay=5)
        r = torch.randn(B, R, P)
        buf.push(r)
        tau = torch.zeros(R, R)
        r_delayed = buf.read_delayed(tau)
        assert r_delayed.shape == (B, R, R, P)
        # delay=0 for all pairs → each source returns its own current value
        for src in range(R):
            torch.testing.assert_close(
                r_delayed[:, :, src, :],
                r[:, src, :].unsqueeze(1).expand(B, R, P),
                atol=1e-5, rtol=1e-5,
            )

    def test_output_shape(self) -> None:
        buf = FractionalDelayBuffer(max_delay=3)
        for _ in range(5):
            buf.push(torch.randn(B, R, P))
        tau = torch.ones(R, R) * 2.0
        out = buf.read_delayed(tau)
        assert out.shape == (B, R, R, P)

    def test_interpolation_midpoint(self) -> None:
        """frac=0.5 should interpolate halfway between two history steps."""
        buf = FractionalDelayBuffer(max_delay=3)
        r0 = torch.zeros(B, R, P)
        r1 = torch.ones(B, R, P)
        buf.push(r0)  # t=0
        buf.push(r1)  # t=1
        # delay=0.5: frac=0.5, floor=0 → 0.5*r1 + 0.5*r0 = 0.5
        tau = torch.full((R, R), 0.5)
        out = buf.read_delayed(tau)
        torch.testing.assert_close(out, torch.full((B, R, R, P), 0.5), atol=1e-5, rtol=1e-5)

    def test_push_required_before_read(self) -> None:
        buf = FractionalDelayBuffer(max_delay=3)
        tau = torch.zeros(R, R)
        with pytest.raises(RuntimeError, match="push"):
            buf.read_delayed(tau)


# ---------------------------------------------------------------------------
# compute_tau
# ---------------------------------------------------------------------------


class TestComputeTau:
    def test_shape_and_values(self) -> None:
        dist = torch.rand(R, R) * 50.0
        v_cond = torch.tensor(10.0)
        dt = 1.0
        tau = compute_tau(dist, v_cond, dt)
        assert tau.shape == (R, R)
        torch.testing.assert_close(tau, dist / 10.0, atol=1e-5, rtol=1e-5)

    def test_gradient_flows_through_v_cond(self) -> None:
        dist = torch.rand(R, R) * 50.0
        v_cond = torch.tensor(10.0, requires_grad=True)
        tau = compute_tau(dist, v_cond, dt=1.0)
        loss = tau.sum()
        loss.backward()
        assert v_cond.grad is not None
        assert v_cond.grad.isfinite()
        assert v_cond.grad.abs() > 0


# ---------------------------------------------------------------------------
# DelayedCMCSimulator
# ---------------------------------------------------------------------------


class TestDelayedCMCSimulator:
    def _make_inputs(self) -> tuple:
        x0 = torch.zeros(B, R, N_STATE)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)
        return x0, params, g_ff, g_fb

    def test_output_shape_no_delays(self) -> None:
        sim = DelayedCMCSimulator(dt=1.0)
        x0, params, g_ff, g_fb = self._make_inputs()
        traj = sim(x0, params, g_ff, g_fb, n_steps=T)
        assert traj.shape == (B, T + 1, R, N_STATE)

    def test_output_shape_with_delays(self) -> None:
        sim = DelayedCMCSimulator(dt=1.0, v_cond_init=10.0)
        x0, params, g_ff, g_fb = self._make_inputs()
        distances = torch.rand(R, R) * 50.0
        distances.fill_diagonal_(0.0)
        traj = sim(x0, params, g_ff, g_fb, n_steps=T, distances=distances)
        assert traj.shape == (B, T + 1, R, N_STATE)

    def test_finite_with_delays(self) -> None:
        sim = DelayedCMCSimulator(dt=1.0)
        x0, params, g_ff, g_fb = self._make_inputs()
        distances = torch.rand(R, R) * 30.0
        distances.fill_diagonal_(0.0)
        traj = sim(x0, params, g_ff, g_fb, n_steps=20, distances=distances)
        assert traj.isfinite().all()

    def test_grad_wrt_x0(self) -> None:
        sim = DelayedCMCSimulator(dt=1.0)
        x0 = torch.randn(B, R, N_STATE) * 0.01
        x0.requires_grad_(True)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)
        traj = sim(x0, params, g_ff, g_fb, n_steps=5)
        traj.sum().backward()
        assert x0.grad is not None and x0.grad.isfinite().all()

    def test_grad_wrt_v_cond(self) -> None:
        """Key test: gradient must flow from trajectory loss back through v_cond."""
        sim = DelayedCMCSimulator(dt=1.0, v_cond_init=10.0)
        x0 = torch.randn(B, R, N_STATE) * 0.01
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.full((B, R, R), 0.01)
        g_fb = torch.full((B, R, R), 0.01)
        distances = torch.rand(R, R) * 30.0
        distances.fill_diagonal_(0.0)
        traj = sim(x0, params, g_ff, g_fb, n_steps=5, distances=distances)
        traj.sum().backward()
        assert sim.v_cond.grad is not None
        assert sim.v_cond.grad.isfinite()

    def test_no_delay_matches_cmc_simulator(self) -> None:
        """Without distances, DelayedCMCSimulator should match CMCSimulator."""
        torch.manual_seed(42)
        x0 = torch.randn(B, R, N_STATE) * 0.01
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.rand(B, R, R) * 0.1
        g_fb = torch.rand(B, R, R) * 0.1

        sim_base = CMCSimulator(dt=1.0)
        sim_delay = DelayedCMCSimulator(dt=1.0)

        traj_base = sim_base(x0, params, g_ff, g_fb, n_steps=T)
        traj_delay = sim_delay(x0, params, g_ff, g_fb, n_steps=T, distances=None)

        torch.testing.assert_close(traj_base, traj_delay, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# SC^2 fix verification
# ---------------------------------------------------------------------------


class TestSC2Fix:
    def test_no_double_sc_multiplication(self) -> None:
        """CMCSimulator should NOT re-multiply by SC — g_ff must be trusted as-is."""
        sim = CMCSimulator(dt=1.0)
        # SC with one strong connection
        sc = torch.zeros(R, R)
        sc[0, 1] = 1.0
        sc[1, 0] = 1.0

        x0 = torch.randn(B, R, N_STATE) * 0.01
        params = constrain_params(torch.zeros(B, R, N_PARAMS))

        # g_ff already encodes SC (as the predictive loop now does)
        g_ff = sc.unsqueeze(0).expand(B, -1, -1).clone() * 0.5
        g_fb = sc.unsqueeze(0).expand(B, -1, -1).clone() * 0.5

        # After the fix, the simulator uses g_ff directly — no extra *sc.
        traj = sim(x0, params, g_ff, g_fb, n_steps=5)

        from cmc_inverse.cmc.node_torch import (
            N_POPS, _IDX_EG, _IDX_ES, _IDX_ED, sigmoid_cmc, cmc_derivatives
        )
        r = sigmoid_cmc(x0[:, :, :N_POPS])
        r_es = r[:, :, _IDX_ES]
        r_ed = r[:, :, _IDX_ED]
        ext = torch.zeros(B, R, N_POPS)
        ext[:, :, _IDX_EG] += torch.bmm(g_ff, r_es.unsqueeze(2)).squeeze(2)
        ext[:, :, _IDX_ES] += torch.bmm(g_fb, r_ed.unsqueeze(2)).squeeze(2)
        expected_step1 = x0 + 1.0 * cmc_derivatives(x0, ext, params)
        torch.testing.assert_close(traj[:, 1], expected_step1, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# NumPy / torch equivalence
# ---------------------------------------------------------------------------


class TestNumpyTorchEquivalence:
    """The torch FractionalDelayBuffer must match the NumPy reference
    fractional_delay_lookup for the same inputs, including fractional delays."""

    def test_matches_numpy_at_integer_delay(self) -> None:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        R_local, P_local = 5, 3
        n_history = 8
        # Build a single batch (B=1) so the comparison is direct.
        history_torch = [torch.from_numpy(rng.standard_normal((1, R_local, P_local)).astype(np.float32))
                         for _ in range(n_history)]
        # NumPy circular buffer: [buf_size, R, P]
        history_np = np.stack([h[0].numpy().astype(np.float64) for h in history_torch], axis=0)
        # Use integer delays 0..3 across all pairs
        tau_np = (rng.integers(0, 4, size=(R_local, R_local))).astype(np.float64)
        tau_torch = torch.from_numpy(tau_np.astype(np.float32))

        buf = FractionalDelayBuffer(max_delay=n_history)
        for h in history_torch:
            buf.push(h)
        out_torch = buf.read_delayed(tau_torch)[0]  # [R, R, P]

        out_np = fractional_delay_lookup(
            history_np, tau_np, current_idx=n_history - 1, buf_size=n_history
        )
        # Convert to torch for assert_close
        torch.testing.assert_close(
            out_torch.float(), torch.from_numpy(out_np.astype(np.float32)),
            atol=1e-4, rtol=1e-4,
        )

    def test_matches_numpy_at_fractional_delay(self) -> None:
        torch.manual_seed(11)
        rng = np.random.default_rng(11)
        R_local, P_local = 4, 6
        n_history = 6
        history_torch = [torch.from_numpy(rng.standard_normal((1, R_local, P_local)).astype(np.float32))
                         for _ in range(n_history)]
        history_np = np.stack([h[0].numpy().astype(np.float64) for h in history_torch], axis=0)
        # Fractional delays in [0, 3]
        tau_np = rng.uniform(0.0, 3.0, size=(R_local, R_local))
        tau_torch = torch.from_numpy(tau_np.astype(np.float32))

        buf = FractionalDelayBuffer(max_delay=n_history)
        for h in history_torch:
            buf.push(h)
        out_torch = buf.read_delayed(tau_torch)[0]

        # Note: numpy uses circular indexing; here history list grows linearly
        # so we need current_idx = len - 1 and same effective buf_size.
        out_np = fractional_delay_lookup(
            history_np, tau_np, current_idx=n_history - 1, buf_size=n_history
        )
        torch.testing.assert_close(
            out_torch.float(), torch.from_numpy(out_np.astype(np.float32)),
            atol=1e-4, rtol=1e-4,
        )


# ---------------------------------------------------------------------------
# torch.autograd.gradcheck on v_cond
# ---------------------------------------------------------------------------


class TestGradcheck:
    """Numerical gradient check on v_cond — confirms autograd produces
    the analytically correct derivative of the trajectory w.r.t. v_cond."""

    def test_v_cond_gradcheck(self) -> None:
        torch.manual_seed(0)
        R_local = 3
        # Use float64 throughout for gradcheck precision.
        sim = DelayedCMCSimulator(dt=1.0, v_cond_init=10.0)
        sim.double()

        x0 = torch.randn(1, R_local, N_STATE, dtype=torch.float64) * 0.01
        params = constrain_params(torch.zeros(1, R_local, N_PARAMS, dtype=torch.float64))
        g_ff = torch.full((1, R_local, R_local), 0.01, dtype=torch.float64)
        g_fb = torch.full((1, R_local, R_local), 0.01, dtype=torch.float64)
        distances = torch.rand(R_local, R_local, dtype=torch.float64) * 20.0
        distances.fill_diagonal_(0.0)

        # Wrap so gradcheck only sees v_cond as the differentiated input.
        v_cond = sim.v_cond.detach().clone().double().requires_grad_(True)

        def f(v: torch.Tensor) -> torch.Tensor:
            # Temporarily install the v_cond into the simulator.
            sim.v_cond.data = v.detach()
            # Re-run forward with the input tensor so gradient flows through.
            # We re-derive tau analytically and run a short trajectory.
            from cmc_inverse.cmc.delays_torch import compute_tau, FractionalDelayBuffer
            from cmc_inverse.cmc.node_torch import (
                N_POPS, _IDX_EG, _IDX_ES, _IDX_ED, sigmoid_cmc, cmc_derivatives,
            )
            tau = compute_tau(distances, v, dt=sim.dt)
            max_delay = max(1, int(tau.detach().max().item()) + 2)
            buf = FractionalDelayBuffer(max_delay=max_delay)
            state = x0
            steps = [state]
            for _ in range(3):
                r = sigmoid_cmc(state[:, :, :N_POPS])
                buf.push(r)
                r_delayed = buf.read_delayed(tau)
                ext = torch.zeros(1, R_local, N_POPS, dtype=torch.float64)
                ext[:, :, _IDX_EG] += (g_ff * r_delayed[..., _IDX_ES]).sum(dim=2)
                ext[:, :, _IDX_ES] += (g_fb * r_delayed[..., _IDX_ED]).sum(dim=2)
                state = state + sim.dt * cmc_derivatives(state, ext, params)
                steps.append(state)
            return torch.stack(steps, dim=1).sum().unsqueeze(0)

        assert torch.autograd.gradcheck(f, (v_cond,), eps=1e-4, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# Conduction-velocity recovery on tiny synthetic
# ---------------------------------------------------------------------------


class TestDelayRecovery:
    """When delays are present in the data, the inverse model's v_cond
    should move toward the ground-truth conduction velocity."""

    def test_v_cond_moves_toward_truth(self) -> None:
        from cmc_inverse.inverse.model import InverseModel
        from cmc_inverse.training.simulate import SimulationConfig, simulate_batch
        from cmc_inverse.training.losses import InverseLoss, LossWeights

        torch.manual_seed(0)
        rng = np.random.default_rng(0)

        cfg = SimulationConfig(
            n_regions=4, n_channels=8, n_steps=128, dt=1.0,
            noise_std=0.02, v_cond=6.0,  # true v_cond = 6 mm/ms
        )
        samples = simulate_batch(cfg, n_samples=16, rng=rng)

        L = samples[0].lead_field
        model = InverseModel(
            n_eeg_channels=8, n_regions=4, lead_field=L,
            hidden_dim=16, enc_layers=1, enc_kernel=3, graph_layers=1,
            n_iterations=2, n_sim_steps=64, g_rank=2, emb_dim=8,
            use_delays=True, v_cond_init=12.0,  # initial guess far from truth (6)
        )
        model.set_distances(samples[0].distances)

        v_cond_initial = float(model.simulator.v_cond.detach().item())
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        loss_fn = InverseLoss(LossWeights(
            kl=0.0, dynamics=0.0, anatomy=0.0,
            spectral_complex_alpha=1.0,  # phase-sensitive — the load-bearing term
        ), fs=1000.0)

        eeg = torch.stack([s.eeg[:64] for s in samples[:8]], dim=0)  # short
        sc = samples[0].sc
        trajectory = torch.stack([s.trajectory[:64] for s in samples[:8]], dim=0)

        # A few steps — we only check directional movement, not exact recovery.
        for _ in range(30):
            out = model(eeg, sc)
            losses = loss_fn(out, eeg, sc, trajectory_gt=trajectory, dt=1.0)
            opt.zero_grad()
            losses["total"].backward()
            opt.step()

        v_cond_final = float(model.simulator.v_cond.detach().item())

        # Movement direction: from 12 toward truth 6 means v_cond should decrease.
        # We require the gradient to point in the correct direction, not full convergence.
        assert v_cond_final < v_cond_initial, (
            f"v_cond did not move toward truth: started {v_cond_initial:.2f}, "
            f"ended {v_cond_final:.2f}, truth=6.0"
        )
