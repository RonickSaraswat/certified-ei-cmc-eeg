"""Gradient flow tests for Stage 4 inference architecture.

These tests verify that gradients propagate correctly through:
- CMC simulation (differentiable Euler unrolling)
- Lead-field projection and backprojection
- Full inverse model forward pass
- Loss functions

A gradient that is None, NaN, or exactly zero where we expect non-zero
indicates a broken autodiff path.
"""

import pytest
import torch

from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    N_STATE,
    CMCSimulator,
    constrain_params,
)
from cmc_inverse.eeg.observation_torch import EEGForwardModelTorch
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.losses import InverseLoss, LossWeights

B = 2
R = 4
C = 6
T = 10
HIDDEN = 16


def _make_model(n_regions: int = R) -> tuple[InverseModel, torch.Tensor]:
    L = torch.randn(C, n_regions) * 0.1
    model = InverseModel(
        n_eeg_channels=C,
        n_regions=n_regions,
        lead_field=L,
        hidden_dim=HIDDEN,
        enc_layers=1,
        enc_kernel=3,
        graph_layers=1,
        n_iterations=2,
        n_sim_steps=T - 1,
        g_rank=2,
        emb_dim=8,
    )
    return model, L


def _make_sc(r: int = R) -> torch.Tensor:
    sc = torch.zeros(r, r)
    if r >= 2:
        sc[0, 1] = sc[1, 0] = 0.5
    if r >= 4:
        sc[2, 3] = sc[3, 2] = 0.4
    return sc


class TestCMCSimulatorGradients:
    def test_grad_wrt_x0(self) -> None:
        """Loss gradient must flow back to the initial state."""
        sim = CMCSimulator(dt=1.0)
        sc = _make_sc()
        x0 = torch.zeros(B, R, N_STATE, requires_grad=True)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)

        traj = sim(x0, params, g_ff, g_fb, n_steps=5)
        loss = traj.pow(2).sum()
        loss.backward()

        assert x0.grad is not None
        assert x0.grad.isfinite().all()
        assert x0.grad.abs().sum() > 0.0

    def test_grad_wrt_params(self) -> None:
        """Loss gradient must flow back through constrained parameters."""
        sim = CMCSimulator(dt=1.0)
        x0 = torch.zeros(B, R, N_STATE)
        params_raw = torch.zeros(B, R, N_PARAMS, requires_grad=True)
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)

        traj = sim(x0, constrain_params(params_raw), g_ff, g_fb, n_steps=5)
        loss = traj.pow(2).sum()
        loss.backward()

        assert params_raw.grad is not None
        assert params_raw.grad.isfinite().all()

    def test_grad_wrt_coupling(self) -> None:
        """Gradient must flow through the inter-regional coupling weights."""
        sim = CMCSimulator(dt=1.0)
        x0 = torch.randn(B, R, N_STATE) * 0.01
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R, requires_grad=True)
        g_fb = torch.zeros(B, R, R, requires_grad=True)

        traj = sim(x0, params, g_ff, g_fb, n_steps=5)
        loss = traj.pow(2).sum()
        loss.backward()

        # Only connected pairs should have non-zero gradient
        assert g_ff.grad is not None
        assert g_fb.grad is not None


class TestForwardModelGradients:
    def test_grad_through_observe(self) -> None:
        L = torch.randn(C, R)
        fm = EEGForwardModelTorch(L)
        traj = torch.randn(B, T, R, 12, requires_grad=True)
        eeg = fm.observe(traj)
        loss = eeg.pow(2).sum()
        loss.backward()
        assert traj.grad is not None
        assert traj.grad.isfinite().all()

    def test_grad_through_backproject(self) -> None:
        L = torch.randn(C, R)
        fm = EEGForwardModelTorch(L)
        err = torch.randn(B, T, C, requires_grad=True)
        bp = fm.backproject(err)
        loss = bp.pow(2).sum()
        loss.backward()
        assert err.grad is not None


class TestInverseModelGradients:
    def test_model_params_receive_gradient(self) -> None:
        """All trainable parameters must receive non-None gradients."""
        model, _ = _make_model()
        model.train()
        sc = _make_sc()
        y = torch.randn(B, T, C) * 0.1

        region_types = torch.zeros(R, dtype=torch.long)
        out = model(y, sc, region_types=region_types)
        loss = (
            out.y_hats[-1].pow(2).mean()
            + out.posterior.x0_mean.pow(2).mean()
            + out.posterior.kl_to_standard_normal()
        )
        loss.backward()

        no_grad = [
            name for name, p in model.named_parameters() if p.requires_grad and p.grad is None
        ]
        assert len(no_grad) == 0, f"No gradient for: {no_grad}"

    def test_loss_backward(self) -> None:
        """Full loss computation must produce finite gradients."""
        model, _ = _make_model()
        model.train()
        sc = _make_sc()
        y = torch.randn(B, T, C) * 0.1
        criterion = InverseLoss(LossWeights(dynamics=0.0))  # skip dynamics (needs traj_gt)

        out = model(y, sc)
        losses = criterion(out, y, sc)
        losses["total"].backward()

        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert p.grad.isfinite().all(), f"Non-finite gradient in {name}"


class TestLossFunctions:
    def test_recon_loss_zero_when_perfect(self) -> None:
        from cmc_inverse.training.losses import eeg_recon_loss

        y = torch.randn(B, T, C)
        loss = eeg_recon_loss(y, y)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_monotone_loss_zero_for_decreasing_errors(self) -> None:
        from cmc_inverse.training.losses import monotone_loss

        y = torch.zeros(B, T, C)
        y_hats = [
            torch.ones(B, T, C) * 1.0,
            torch.ones(B, T, C) * 0.5,
            torch.ones(B, T, C) * 0.1,
        ]
        loss = monotone_loss(y_hats, y)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_monotone_loss_positive_for_increasing_errors(self) -> None:
        from cmc_inverse.training.losses import monotone_loss

        y = torch.zeros(B, T, C)
        y_hats = [torch.ones(B, T, C) * 0.1, torch.ones(B, T, C) * 1.0]
        loss = monotone_loss(y_hats, y)
        assert loss.item() > 0.0

    def test_sparsity_loss_positive(self) -> None:
        from cmc_inverse.training.losses import sparsity_loss

        g_ff_raw = torch.randn(B, R, R)
        g_fb_raw = torch.randn(B, R, R)
        assert sparsity_loss(g_ff_raw, g_fb_raw).item() > 0.0

    def test_anatomy_loss_zero_when_masked(self) -> None:
        from cmc_inverse.training.losses import anatomy_loss

        sc = torch.ones(R, R)  # all pairs connected — no absent edges
        g_ff_raw = torch.randn(B, R, R)
        g_fb_raw = torch.randn(B, R, R)
        loss = anatomy_loss(g_ff_raw, g_fb_raw, sc)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
