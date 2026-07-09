"""Tests for cmc_inverse/eeg/observation.py — EEGForwardModel and random_lead_field."""

import numpy as np
import pytest

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.eeg.observation import EEGForwardModel, random_lead_field
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork

N_REGIONS = 4
N_CHANNELS = 8
N_STEPS = 100
DT = 1.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_trajectory(n_regions: int = N_REGIONS, n_steps: int = N_STEPS) -> np.ndarray:
    """Run a short uncoupled simulation and return the trajectory."""
    nodes = [CMCNode() for _ in range(n_regions)]
    sc = np.zeros((n_regions, n_regions), dtype=np.float64)
    delays = np.zeros((n_regions, n_regions), dtype=np.int64)
    net = WholeBrainNetwork(nodes=nodes, sc=sc, delay_steps=delays)
    return net.simulate(n_steps, DT)


def _identity_lead_field(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float64)


# ---------------------------------------------------------------------------
# random_lead_field
# ---------------------------------------------------------------------------


class TestRandomLeadField:
    def test_shape(self) -> None:
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        assert L.shape == (N_CHANNELS, N_REGIONS)
        assert L.dtype == np.float64

    def test_reproducible_with_seed(self) -> None:
        L1 = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(42))
        L2 = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(L1, L2)

    def test_different_seeds_differ(self) -> None:
        L1 = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(1))
        L2 = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(2))
        assert not np.allclose(L1, L2)

    def test_columns_unit_norm_when_normalised(self) -> None:
        L = random_lead_field(
            N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0), normalise_cols=True
        )
        norms = np.linalg.norm(L, axis=0)
        np.testing.assert_allclose(norms, np.ones(N_REGIONS), atol=1e-12)

    def test_invalid_n_channels(self) -> None:
        with pytest.raises(ValueError):
            random_lead_field(0, N_REGIONS)

    def test_invalid_n_regions(self) -> None:
        with pytest.raises(ValueError):
            random_lead_field(N_CHANNELS, 0)


# ---------------------------------------------------------------------------
# EEGForwardModel construction
# ---------------------------------------------------------------------------


class TestForwardModelInit:
    def test_stores_lead_field(self) -> None:
        L = np.eye(3, 4, dtype=np.float64)
        fm = EEGForwardModel(L)
        assert fm.n_channels == 3
        assert fm.n_regions == 4

    def test_negative_noise_std_raises(self) -> None:
        with pytest.raises(ValueError):
            EEGForwardModel(np.eye(2), noise_std=-1.0)

    def test_non_2d_lead_field_raises(self) -> None:
        with pytest.raises(ValueError):
            EEGForwardModel(np.ones((2, 3, 4)))

    def test_nan_lead_field_raises(self) -> None:
        L = np.eye(2, dtype=np.float64)
        L[0, 0] = float("nan")
        with pytest.raises(ValueError):
            EEGForwardModel(L)


# ---------------------------------------------------------------------------
# source_signal
# ---------------------------------------------------------------------------


class TestSourceSignal:
    def test_shape(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L)
        y = fm.source_signal(traj)
        assert y.shape == (N_STEPS + 1, N_REGIONS)
        assert y.dtype == np.float64

    def test_equals_v_es_by_default(self) -> None:
        """Default alpha_superficial=1, alpha_deep=0 → y == v_Es (state index 0)."""
        traj = _make_trajectory()
        L = np.eye(N_REGIONS, dtype=np.float64)
        fm = EEGForwardModel(L)
        y = fm.source_signal(traj)
        np.testing.assert_array_equal(y, traj[:, :, 0])

    def test_deep_only_equals_v_ed(self) -> None:
        traj = _make_trajectory()
        L = np.eye(N_REGIONS, dtype=np.float64)
        fm = EEGForwardModel(L, alpha_superficial=0.0, alpha_deep=1.0)
        y = fm.source_signal(traj)
        np.testing.assert_array_equal(y, traj[:, :, 4])

    def test_mixed_weights(self) -> None:
        traj = _make_trajectory()
        L = np.eye(N_REGIONS, dtype=np.float64)
        a_s, a_d = 0.7, 0.3
        fm = EEGForwardModel(L, alpha_superficial=a_s, alpha_deep=a_d)
        y = fm.source_signal(traj)
        expected = a_s * traj[:, :, 0] + a_d * traj[:, :, 4]
        np.testing.assert_allclose(y, expected, rtol=1e-12)

    def test_wrong_n_regions_raises(self) -> None:
        traj = _make_trajectory(n_regions=4)
        L = np.eye(3, 3, dtype=np.float64)  # expects 3 regions, traj has 4
        fm = EEGForwardModel(L)
        with pytest.raises(ValueError):
            fm.source_signal(traj)


# ---------------------------------------------------------------------------
# observe (noiseless)
# ---------------------------------------------------------------------------


class TestObserveNoiseless:
    def test_output_shape(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.0)
        eeg = fm.observe(traj)
        assert eeg.shape == (N_STEPS + 1, N_CHANNELS)
        assert eeg.dtype == np.float64

    def test_identity_lead_field_passthrough(self) -> None:
        """With identity L and square system, EEG[:,r] == source_signal[:,r]."""
        traj = _make_trajectory()
        L = _identity_lead_field(N_REGIONS)
        fm = EEGForwardModel(L, noise_std=0.0)
        eeg = fm.observe(traj)
        y = fm.source_signal(traj)
        np.testing.assert_allclose(eeg, y, rtol=1e-12)

    def test_linearity(self) -> None:
        """L·(y1+y2) == L·y1 + L·y2 up to floating-point precision."""
        # Use single-region lead field for simplicity
        L1 = random_lead_field(N_CHANNELS, 1, rng=np.random.default_rng(99))
        fm1 = EEGForwardModel(L1, noise_std=0.0)
        traj_a = np.zeros((N_STEPS + 1, 1, 12), dtype=np.float64)
        traj_b = np.zeros((N_STEPS + 1, 1, 12), dtype=np.float64)
        traj_a[:, :, 0] = 1.0
        traj_b[:, :, 0] = 2.0
        traj_sum = traj_a.copy()
        traj_sum[:, :, 0] = 3.0
        eeg_a = fm1.observe(traj_a)
        eeg_b = fm1.observe(traj_b)
        eeg_sum = fm1.observe(traj_sum)
        np.testing.assert_allclose(eeg_a + eeg_b, eeg_sum, rtol=1e-12)

    def test_zero_source_gives_zero_eeg(self) -> None:
        """If v_Es = 0 everywhere, EEG must be zero."""
        traj = np.zeros((N_STEPS + 1, N_REGIONS, 12), dtype=np.float64)
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.0)
        eeg = fm.observe(traj)
        np.testing.assert_array_equal(eeg, np.zeros((N_STEPS + 1, N_CHANNELS)))

    def test_finite_output(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.0)
        eeg = fm.observe(traj)
        assert np.all(np.isfinite(eeg))


# ---------------------------------------------------------------------------
# observe (with noise)
# ---------------------------------------------------------------------------


class TestObserveNoisy:
    def test_noise_reproducible_with_seed(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.01)
        eeg1 = fm.observe(traj, rng=np.random.default_rng(123))
        eeg2 = fm.observe(traj, rng=np.random.default_rng(123))
        np.testing.assert_array_equal(eeg1, eeg2)

    def test_noise_nonzero(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.01)
        eeg_clean = fm.observe(traj, rng=None)
        # Two calls with different seeds must differ
        eeg_noisy = fm.observe(traj, rng=np.random.default_rng(1))
        assert not np.allclose(eeg_clean, eeg_noisy)

    def test_noise_std_scales_noise(self) -> None:
        """Larger noise_std → larger residuals."""
        traj = np.zeros((200, N_REGIONS, 12), dtype=np.float64)
        L = _identity_lead_field(N_REGIONS)
        fm_lo = EEGForwardModel(L, noise_std=0.001)
        fm_hi = EEGForwardModel(L, noise_std=1.0)
        std_lo = float(np.std(fm_lo.observe(traj, rng=np.random.default_rng(0))))
        std_hi = float(np.std(fm_hi.observe(traj, rng=np.random.default_rng(0))))
        assert std_hi > std_lo


# ---------------------------------------------------------------------------
# snr_db
# ---------------------------------------------------------------------------


class TestSNRdB:
    def test_zero_noise_returns_inf(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm = EEGForwardModel(L, noise_std=0.0)
        assert fm.snr_db(traj) == float("inf")

    def test_higher_noise_lower_snr(self) -> None:
        traj = _make_trajectory()
        L = random_lead_field(N_CHANNELS, N_REGIONS, rng=np.random.default_rng(0))
        fm_lo = EEGForwardModel(L, noise_std=0.001)
        fm_hi = EEGForwardModel(L, noise_std=1.0)
        assert fm_lo.snr_db(traj) > fm_hi.snr_db(traj)
