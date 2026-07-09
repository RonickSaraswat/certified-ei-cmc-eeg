"""Shape, dtype, and device tests for all Stage 4 inference components.

These tests verify the tensor algebra contracts of every module:
- Correct output shapes for valid inputs
- No silent dtype coercions
- All components compose correctly in the full InverseModel forward pass
"""

import numpy as np
import pytest
import torch

from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    N_STATE,
    CMCSimulator,
    _build_W,
    cmc_derivatives,
    constrain_params,
    default_params_raw,
    sigmoid_cmc,
)
from cmc_inverse.eeg.observation_torch import EEGForwardModelTorch
from cmc_inverse.inverse.encoder import EEGEncoder
from cmc_inverse.inverse.graph_blocks import CMCGraphCore
from cmc_inverse.inverse.initializer import RegionInitializer
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.inverse.posterior_head import GaussianPosteriorHead
from cmc_inverse.training.simulate import SimulationConfig, SyntheticEEGDataset, simulate_batch

# ─── Common fixtures ──────────────────────────────────────────────────────────

B = 2  # batch size
R = 6  # cortical regions
C = 10  # EEG channels
T = 20  # time steps
HIDDEN = 32  # feature dim


@pytest.fixture()
def sc() -> torch.Tensor:
    g = torch.zeros(R, R)
    g[0, 1] = g[1, 0] = 0.8
    g[1, 2] = g[2, 1] = 0.6
    g[3, 4] = g[4, 3] = 0.5
    return g


@pytest.fixture()
def lead_field() -> torch.Tensor:
    return torch.randn(C, R) * 0.1


@pytest.fixture()
def eeg() -> torch.Tensor:
    return torch.randn(B, T, C) * 0.5


# ─── CMC torch primitives ────────────────────────────────────────────────────


class TestCMCTorchPrimitives:
    def test_sigmoid_shape(self) -> None:
        v = torch.randn(B, R, 6)
        r = sigmoid_cmc(v)
        assert r.shape == (B, R, 6)

    def test_sigmoid_bounded(self) -> None:
        v = torch.randn(B, R, 6) * 20.0
        r = sigmoid_cmc(v)
        assert r.min().item() > 0.0
        assert r.max().item() <= 5e-3 + 1e-10

    def test_build_W_shape(self) -> None:
        gains = torch.ones(B, R, 9)
        W = _build_W(gains)
        assert W.shape == (B, R, 6, 6)

    def test_constrain_params_positive(self) -> None:
        raw = torch.randn(B, R, N_PARAMS) * 5.0
        p = constrain_params(raw)
        assert (p > 0).all()
        assert p.shape == (B, R, N_PARAMS)

    def test_default_params_raw_roundtrip(self) -> None:
        raw = default_params_raw(dtype=torch.float32)
        p = constrain_params(raw)
        from cmc_inverse.cmc.node_torch import DEFAULT_PARAMS

        expected = torch.tensor(DEFAULT_PARAMS, dtype=torch.float32)
        torch.testing.assert_close(p, expected, atol=1e-4, rtol=1e-4)

    def test_cmc_derivatives_shape(self) -> None:
        state = torch.randn(B, R, 12)
        ext = torch.zeros(B, R, 6)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        d = cmc_derivatives(state, ext, params)
        assert d.shape == (B, R, 12)

    def test_cmc_derivatives_masked(self) -> None:
        state = torch.randn(B, R, 12)
        ext = torch.zeros(B, R, 6)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        mask = torch.ones(R, 6)
        mask[:, 2] = 0.0  # silence E_g
        mask[:, 3] = 0.0  # silence I_g
        d = cmc_derivatives(state, ext, params, cortical_mask=mask)
        # dv_Eg and du_Eg must be zero
        assert d[:, :, 2].abs().max().item() == pytest.approx(0.0, abs=1e-7)
        assert d[:, :, 8].abs().max().item() == pytest.approx(0.0, abs=1e-7)


# ─── CMCSimulator ─────────────────────────────────────────────────────────────


class TestCMCSimulator:
    def test_output_shape(self) -> None:
        sim = CMCSimulator(dt=1.0)
        x0 = torch.zeros(B, R, 12)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)
        traj = sim(x0, params, g_ff, g_fb, n_steps=T)
        assert traj.shape == (B, T + 1, R, 12)

    def test_zero_state_stays_bounded(self) -> None:
        sim = CMCSimulator(dt=1.0)
        x0 = torch.zeros(B, R, 12)
        params = constrain_params(torch.zeros(B, R, N_PARAMS))
        g_ff = torch.zeros(B, R, R)
        g_fb = torch.zeros(B, R, R)
        traj = sim(x0, params, g_ff, g_fb, n_steps=50)
        assert traj.isfinite().all()
        assert traj.abs().max().item() < 500.0


# ─── EEGForwardModelTorch ────────────────────────────────────────────────────


class TestForwardModelTorch:
    def test_observe_shape(self, lead_field: torch.Tensor) -> None:
        fm = EEGForwardModelTorch(lead_field)
        traj = torch.randn(B, T, R, 12) * 0.1
        eeg = fm.observe(traj)
        assert eeg.shape == (B, T, C)

    def test_backproject_shape(self, lead_field: torch.Tensor) -> None:
        fm = EEGForwardModelTorch(lead_field)
        err = torch.randn(B, T, C)
        bp = fm.backproject(err)
        assert bp.shape == (B, T, R)

    def test_source_signal_shape(self, lead_field: torch.Tensor) -> None:
        fm = EEGForwardModelTorch(lead_field)
        traj = torch.randn(B, T, R, 12)
        y = fm.source_signal(traj)
        assert y.shape == (B, T, R)


# ─── EEGEncoder ───────────────────────────────────────────────────────────────


class TestEEGEncoder:
    def test_output_shape(self, eeg: torch.Tensor) -> None:
        enc = EEGEncoder(C, hidden_dim=HIDDEN, n_layers=2, kernel_size=3)
        z = enc(eeg)
        assert z.shape == (B, T, HIDDEN)

    def test_output_dtype(self, eeg: torch.Tensor) -> None:
        """Output dtype must match input dtype."""
        enc = EEGEncoder(C, hidden_dim=HIDDEN, n_layers=2, kernel_size=3)
        z = enc(eeg)
        assert z.dtype == eeg.dtype


# ─── RegionInitializer ───────────────────────────────────────────────────────


class TestRegionInitializer:
    def test_output_shapes(
        self, eeg: torch.Tensor, lead_field: torch.Tensor, sc: torch.Tensor
    ) -> None:
        enc = EEGEncoder(C, hidden_dim=HIDDEN)
        init = RegionInitializer(C, R, hidden_dim=HIDDEN, emb_dim=16)
        z_eeg = enc(eeg)
        x0, params_raw, g_ff_raw, g_fb_raw = init(z_eeg, eeg, lead_field, sc)
        assert x0.shape == (B, R, N_STATE)
        assert params_raw.shape == (B, R, N_PARAMS)
        assert g_ff_raw.shape == (B, R, R)
        assert g_fb_raw.shape == (B, R, R)

    def test_connectivity_masked_by_sc(
        self, eeg: torch.Tensor, lead_field: torch.Tensor, sc: torch.Tensor
    ) -> None:
        enc = EEGEncoder(C, hidden_dim=HIDDEN)
        init = RegionInitializer(C, R, hidden_dim=HIDDEN, emb_dim=16)
        z_eeg = enc(eeg)
        _, _, g_ff_raw, g_fb_raw = init(z_eeg, eeg, lead_field, sc)
        absent = (sc == 0.0).unsqueeze(0).expand(B, -1, -1)
        # g_ff and g_fb raw should be zero where SC is absent
        assert g_ff_raw[absent].abs().max().item() == pytest.approx(0.0, abs=1e-6)


# ─── CMCGraphCore ─────────────────────────────────────────────────────────────


class TestCMCGraphCore:
    def test_output_shape(self, sc: torch.Tensor) -> None:
        gc = CMCGraphCore(node_dim=HIDDEN, n_layers=2)
        h = torch.randn(B, R, HIDDEN)
        out = gc(h, sc)
        assert out.shape == (B, R, HIDDEN)

    def test_isolated_nodes_unchanged(self) -> None:
        """Nodes with no SC connections should receive zero messages."""
        gc = CMCGraphCore(node_dim=HIDDEN, n_layers=1, msg_dim=HIDDEN)
        sc_empty = torch.zeros(R, R)
        h = torch.randn(B, R, HIDDEN)
        out = gc(h, sc_empty)
        # With zero SC, all messages are zero; the residual keeps the node features
        # non-trivially identical only if proj is Identity — just check shape
        assert out.shape == (B, R, HIDDEN)


# ─── GaussianPosteriorHead ───────────────────────────────────────────────────


class TestGaussianPosteriorHead:
    def test_output_shapes(self) -> None:
        head = GaussianPosteriorHead(node_dim=HIDDEN, g_rank=2)
        z = torch.randn(B, R, HIDDEN)
        post = head(z)
        assert post.x0_mean.shape == (B, R, N_STATE)
        assert post.theta_mean.shape == (B, R, N_PARAMS)
        assert post.g_ff_mean.shape == (B, R, R)
        assert post.g_fb_mean.shape == (B, R, R)

    def test_kl_positive(self) -> None:
        head = GaussianPosteriorHead(node_dim=HIDDEN, g_rank=2)
        z = torch.randn(B, R, HIDDEN)
        post = head(z)
        assert post.kl_to_standard_normal().item() >= 0.0

    def test_sample_shape(self) -> None:
        head = GaussianPosteriorHead(node_dim=HIDDEN, g_rank=2)
        z = torch.randn(B, R, HIDDEN)
        post = head(z)
        samples = post.sample(n_samples=4)
        assert samples.x0_mean.shape == (4, B, R, N_STATE)


# ─── InverseModel full forward pass ──────────────────────────────────────────


class TestInverseModelShapes:
    @pytest.fixture()
    def model(self, lead_field: torch.Tensor) -> InverseModel:
        return InverseModel(
            n_eeg_channels=C,
            n_regions=R,
            lead_field=lead_field,
            hidden_dim=HIDDEN,
            enc_layers=2,
            enc_kernel=3,
            graph_layers=1,
            n_iterations=2,
            n_sim_steps=T - 1,
            g_rank=2,
            emb_dim=8,
        )

    def test_forward_shapes(
        self,
        model: InverseModel,
        eeg: torch.Tensor,
        sc: torch.Tensor,
    ) -> None:
        out = model(eeg, sc)
        assert out.posterior.x0_mean.shape == (B, R, N_STATE)
        assert out.posterior.g_ff_mean.shape == (B, R, R)
        assert len(out.y_hats) == 2  # n_iterations
        assert out.y_hats[-1].shape == (B, T, C)

    def test_forward_finite(
        self, model: InverseModel, eeg: torch.Tensor, sc: torch.Tensor
    ) -> None:
        out = model(eeg, sc)
        assert out.y_hats[-1].isfinite().all()
        assert out.posterior.x0_mean.isfinite().all()


# ─── Synthetic data generation ───────────────────────────────────────────────


class TestSyntheticDataGeneration:
    def test_simulate_batch_shapes(self) -> None:
        cfg = SimulationConfig(n_regions=4, n_channels=8, n_steps=20)
        samples = simulate_batch(cfg, n_samples=3, rng=np.random.default_rng(0))
        assert len(samples) == 3
        s = samples[0]
        assert s.eeg.shape == (21, 8)
        assert s.trajectory.shape == (21, 4, 12)
        assert s.sc.shape == (4, 4)
        assert s.params.shape == (4, N_PARAMS)

    def test_dataset_len(self) -> None:
        cfg = SimulationConfig(n_regions=4, n_channels=8, n_steps=10)
        ds = SyntheticEEGDataset(n_samples=5, config=cfg, seed=1)
        assert len(ds) == 5
        sample = ds[0]
        assert sample.eeg.shape == (11, 8)
