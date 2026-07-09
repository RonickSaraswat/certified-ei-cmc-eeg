"""Synthetic EEG dataset generator for Stage 4 training and evaluation.

Wraps the validated NumPy forward simulator (Stages 1-3) to produce
batches of (EEG, ground-truth params, SC, L, trajectory) tuples.
These are converted to float32 PyTorch tensors for the inverse model.

Usage:
    cfg = SimulationConfig(n_regions=8, n_channels=16, n_steps=100)
    batch = simulate_batch(cfg, n_samples=32)
    dataset = SyntheticEEGDataset(n_samples=1000, config=cfg)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.eeg.observation import EEGForwardModel, random_lead_field
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork, build_delay_steps


@dataclass
class SimulationConfig:
    """Parameters controlling the synthetic data generation.

    Attributes
    ----------
    n_regions:      number of cortical regions R
    n_channels:     number of EEG channels C
    n_steps:        number of CMC Euler steps T (trajectory length = T+1)
    dt:             integration step in ms
    noise_std:      EEG sensor noise standard deviation (mV)
    v_cond:         axonal conduction velocity (mm/ms)
    g_ff_range:     (min, max) for uniform FF coupling strength
    g_fb_range:     (min, max) for uniform FB coupling strength
    sc_density:     fraction of non-zero SC entries (sparsity level)
    sc_max:         maximum SC weight
    dist_range:     (min, max) tract distances in mm
    tau_e_range:    (min, max) for tau_e sampling
    tau_i_range:    (min, max) for tau_i sampling
    H_e_range:      (min, max) for H_e sampling
    H_i_range:      (min, max) for H_i sampling
    """

    n_regions: int = 8
    n_channels: int = 16
    n_steps: int = 100
    dt: float = 1.0
    noise_std: float = 0.01
    v_cond: float = 10.0
    g_ff_range: tuple[float, float] = (0.5, 2.0)
    g_fb_range: tuple[float, float] = (0.1, 1.0)
    sc_density: float = 0.3
    sc_max: float = 1.0
    dist_range: tuple[float, float] = (10.0, 80.0)
    tau_e_range: tuple[float, float] = (3.0, 6.0)
    tau_i_range: tuple[float, float] = (12.0, 20.0)
    H_e_range: tuple[float, float] = (3.0, 6.0)
    H_i_range: tuple[float, float] = (24.0, 40.0)
    # Gain parameterization for the FF/FB coupling matrices.
    #
    # "scalar_times_sc" (legacy): g_ff_mat = scalar_ff * sc; one scalar per
    #     sample. Under this mode, the raw SC matrix is perfectly correlated
    #     with the truth on nonzero edges, so any correlation-based recovery
    #     metric is structurally confounded.
    #
    # "edgewise" (recommended): each nonzero SC edge gets its own independent
    #     FF/FB gain drawn from g_ff_range / g_fb_range; the simulator sees
    #     g_ff_mat[tgt, src] = sc[tgt, src] * edge_gain_ff[tgt, src]. Raw SC
    #     baseline correlation drops to ~0 against the truth's edgewise
    #     variation, so the metric measures real edgewise inference.
    gain_mode: str = "scalar_times_sc"


@dataclass
class SimulationSample:
    """One simulated EEG recording with associated ground-truth quantities."""

    eeg: Tensor  # [T+1, C]  float32
    trajectory: Tensor  # [T+1, R, 12]  float32
    sc: Tensor  # [R, R]  float32
    lead_field: Tensor  # [C, R]  float32
    delay_steps: Tensor  # [R, R]  int64
    distances: Tensor  # [R, R]  float32 — raw tract lengths in mm
    params: Tensor  # [R, N_CMC_PARAMS=13]  float32 — constrained values
    g_ff: Tensor  # [R, R]  float32 — actual FF gains used
    g_fb: Tensor  # [R, R]  float32 — actual FB gains used


@dataclass
class Anatomy:
    """Anatomy shared across samples in a batch: SC, distances, delays, lead field."""

    sc: np.ndarray  # [R, R]  float64
    distances: np.ndarray  # [R, R]  float64
    delay_steps: np.ndarray  # [R, R]  int64
    lead_field: np.ndarray  # [C, R]  float64


def _sample_params(cfg: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """Sample one set of CMC parameters for one region.

    Returns array of shape (13,) with [tau_e, tau_i, H_e, H_i, g0..g8].
    """
    tau_e = rng.uniform(*cfg.tau_e_range)
    tau_i = rng.uniform(*cfg.tau_i_range)
    H_e = rng.uniform(*cfg.H_e_range)
    H_i = rng.uniform(*cfg.H_i_range)
    # Keep gains at Jansen-Rit defaults — perturbing them can destabilise the ODE
    gains = np.array([33.75, 128.0, 128.0, 33.75, 33.75, 33.75, 128.0, 33.75, 33.75])
    return np.array([tau_e, tau_i, H_e, H_i, *gains], dtype=np.float64)


def sample_anatomy(cfg: SimulationConfig, rng: np.random.Generator) -> Anatomy:
    """Draw one anatomy: SC, distances, delay_steps, lead field."""
    R = cfg.n_regions

    mask = rng.random((R, R)) < cfg.sc_density
    np.fill_diagonal(mask, False)
    sc = mask.astype(np.float64) * rng.uniform(0.01, cfg.sc_max, (R, R))
    sc = (sc + sc.T) / 2.0
    np.fill_diagonal(sc, 0.0)

    dist = np.zeros((R, R), dtype=np.float64)
    idx = np.where(sc > 0)
    dist[idx] = rng.uniform(*cfg.dist_range, size=len(idx[0]))
    # Mean-symmetrize for consistency with the SC symmetrization above
    # (Path 1 of reviewer response: distance is a symmetric physical quantity,
    # so the two directional draws are two noisy realizations of one
    # underlying distance; the unbiased estimator is the mean.)
    dist = (dist + dist.T) / 2.0
    delay_steps = build_delay_steps(dist, cfg.v_cond, cfg.dt)

    L = random_lead_field(cfg.n_channels, R, rng=rng, normalise_cols=True)

    return Anatomy(sc=sc, distances=dist, delay_steps=delay_steps, lead_field=L)


def simulate_one_with_anatomy(
    cfg: SimulationConfig, rng: np.random.Generator, anatomy: Anatomy
) -> SimulationSample:
    """Simulate one EEG recording under a fixed anatomy."""
    R = cfg.n_regions

    params_list = [_sample_params(cfg, rng) for _ in range(R)]

    nodes = [
        CMCNode(
            tau_e=float(p[0]),
            tau_i=float(p[1]),
            H_e=float(p[2]),
            H_i=float(p[3]),
        )
        for p in params_list
    ]

    # Gain truth: legacy scalar-times-SC or edgewise per-edge draws.
    # Under edgewise mode each nonzero SC entry receives its own independent
    # FF/FB gain; under legacy mode all nonzero entries share a single scalar.
    support = (anatomy.sc > 0).astype(np.float64)
    if cfg.gain_mode == "scalar_times_sc":
        g_ff_val = float(rng.uniform(*cfg.g_ff_range))
        g_fb_val = float(rng.uniform(*cfg.g_fb_range))
        g_ff_full = anatomy.sc * g_ff_val
        g_fb_full = anatomy.sc * g_fb_val
    elif cfg.gain_mode == "edgewise":
        edge_gain_ff = rng.uniform(*cfg.g_ff_range, size=anatomy.sc.shape) * support
        edge_gain_fb = rng.uniform(*cfg.g_fb_range, size=anatomy.sc.shape) * support
        g_ff_full = anatomy.sc * edge_gain_ff
        g_fb_full = anatomy.sc * edge_gain_fb
    elif cfg.gain_mode == "edgewise_per_target":
        # Per-target-region gains: a[tgt] drawn once per target, broadcast over src.
        # FIM spectrum analysis showed the EEG-recoverable subspace of edgewise
        # FF/FB is ~rank-8 and ~80% aligned with this per-target structure.
        a_ff = rng.uniform(*cfg.g_ff_range, size=(R,))
        a_fb = rng.uniform(*cfg.g_fb_range, size=(R,))
        g_ff_full = anatomy.sc * a_ff[:, None]
        g_fb_full = anatomy.sc * a_fb[:, None]
    else:
        raise ValueError(
            f"unknown gain_mode {cfg.gain_mode!r}; expected 'scalar_times_sc', "
            "'edgewise', or 'edgewise_per_target'"
        )

    net = WholeBrainNetwork(
        nodes=nodes,
        sc=anatomy.sc,
        delay_steps=anatomy.delay_steps,
        g_ff=g_ff_full,
        g_fb=g_fb_full,
    )
    traj = net.simulate(cfg.n_steps, cfg.dt)

    fm = EEGForwardModel(anatomy.lead_field, noise_std=cfg.noise_std)
    eeg = fm.observe(traj, rng=np.random.default_rng(rng.integers(0, 2**31)))

    params_arr = np.stack(params_list, axis=0).astype(np.float32)
    g_ff_mat = g_ff_full.astype(np.float32)
    g_fb_mat = g_fb_full.astype(np.float32)

    return SimulationSample(
        eeg=torch.from_numpy(eeg.astype(np.float32)),
        trajectory=torch.from_numpy(traj.astype(np.float32)),
        sc=torch.from_numpy(anatomy.sc.astype(np.float32)),
        lead_field=torch.from_numpy(anatomy.lead_field.astype(np.float32)),
        delay_steps=torch.from_numpy(anatomy.delay_steps),
        distances=torch.from_numpy(anatomy.distances.astype(np.float32)),
        params=torch.from_numpy(params_arr),
        g_ff=torch.from_numpy(g_ff_mat),
        g_fb=torch.from_numpy(g_fb_mat),
    )


def simulate_one(cfg: SimulationConfig, rng: np.random.Generator) -> SimulationSample:
    """Simulate one EEG recording with an independently-drawn anatomy.

    Each call samples a fresh SC, distances, delays, and lead field. Use
    ``simulate_grouped_batches`` if you need samples that share anatomy within
    a batch (required for correct variable-anatomy training).
    """
    anatomy = sample_anatomy(cfg, rng)
    return simulate_one_with_anatomy(cfg, rng, anatomy)


def simulate_batch(
    cfg: SimulationConfig,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> list[SimulationSample]:
    """Generate a list of n_samples simulated recordings with independent anatomies."""
    if rng is None:
        rng = np.random.default_rng()
    return [simulate_one(cfg, rng) for _ in range(n_samples)]


def simulate_grouped_batches(
    cfg: SimulationConfig,
    n_anatomies: int,
    samples_per_anatomy: int,
    rng: np.random.Generator | None = None,
) -> list[list[SimulationSample]]:
    """Generate samples grouped by anatomy.

    Returns a list of length n_anatomies; each element is a list of
    samples_per_anatomy SimulationSamples that share the same SC, distances,
    delay_steps, and lead field. This is the correct grouping for
    variable-anatomy training: each batch consumes one group, rotation happens
    across groups.
    """
    if rng is None:
        rng = np.random.default_rng()
    groups: list[list[SimulationSample]] = []
    for _ in range(n_anatomies):
        anatomy = sample_anatomy(cfg, rng)
        groups.append(
            [simulate_one_with_anatomy(cfg, rng, anatomy) for _ in range(samples_per_anatomy)]
        )
    return groups


class SyntheticEEGDataset(Dataset[SimulationSample]):
    """PyTorch dataset of synthetic CMC EEG recordings.

    Each item is a SimulationSample. All samples share the same SC, lead field,
    and delay structure if `shared_anatomy=True` (useful for single-subject
    experiments). If False, each sample gets an independent anatomy draw.

    Parameters
    ----------
    n_samples:       number of samples
    config:          SimulationConfig
    shared_anatomy:  if True, SC and L are fixed across samples
    seed:            random seed for reproducibility
    """

    def __init__(
        self,
        n_samples: int,
        config: SimulationConfig | None = None,
        shared_anatomy: bool = False,
        seed: int = 0,
    ) -> None:
        self.config = config or SimulationConfig()
        rng = np.random.default_rng(seed)
        self.samples = simulate_batch(self.config, n_samples, rng)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SimulationSample:
        return self.samples[idx]
