"""EEG forward model: linear lead-field projection of CMC source activity.

Implements:
    EEG(t) = L · y(t) + ε(t)
    y_r(t) = α_s · v_Es(r, t) + α_d · v_Ed(r, t)    source signal per region
    ε(t)   ~ N(0, σ_obs²·I)                           IID additive sensor noise

Where:
    L      : lead-field matrix, shape (N_channels, N_regions)
    y(t)   : source signal, shape (N_regions,)
    v_Es   : superficial excitatory membrane potential (state index 0)
    v_Ed   : deep excitatory membrane potential       (state index 4)
    α_s    : superficial mixing weight (default 1.0)
    α_d    : deep mixing weight        (default 0.0 — pure L2/3 source)

See docs/model_spec.md Section 1 for conventions and rationale.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.utils.checks import assert_finite

# State vector indices for the two source populations (must match cmc.py)
_IDX_V_ES: int = 0  # v_Es — superficial excitatory membrane potential
_IDX_V_ED: int = 4  # v_Ed — deep excitatory membrane potential


def random_lead_field(
    n_channels: int,
    n_regions: int,
    rng: np.random.Generator | None = None,
    normalise_cols: bool = True,
) -> NDArray[np.float64]:
    """Generate a random lead-field matrix for simulation and testing.

    Entries are drawn i.i.d. from N(0, 1) then optionally column-normalised so
    each region contributes equally before SC weighting.

    Args:
        n_channels: Number of EEG channels (rows of L).
        n_regions: Number of cortical regions (columns of L).
        rng: NumPy random generator for reproducibility. Defaults to a fresh default_rng().
        normalise_cols: If True, divide each column by its L2 norm.

    Returns:
        L: Shape (n_channels, n_regions) float64.
    """
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels!r}")
    if n_regions < 1:
        raise ValueError(f"n_regions must be >= 1, got {n_regions!r}")

    if rng is None:
        rng = np.random.default_rng()

    L = rng.standard_normal((n_channels, n_regions))
    if normalise_cols:
        norms = np.linalg.norm(L, axis=0, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        L = L / norms
    return L.astype(np.float64)


class EEGForwardModel:
    """Linear EEG forward model: EEG = L · y + noise.

    Parameters
    ----------
    lead_field:
        Shape (N_channels, N_regions) float64. L[c, r] is the contribution of
        region r's source signal to channel c.
    noise_std:
        Standard deviation of IID Gaussian sensor noise added to EEG output.
        Must be >= 0. A value of 0 gives a deterministic forward model.
    alpha_superficial:
        Mixing weight for the superficial excitatory (L2/3) membrane potential v_Es.
        Default 1.0.
    alpha_deep:
        Mixing weight for the deep excitatory (L5/6) membrane potential v_Ed.
        Default 0.0 (pure L2/3 source).
    """

    def __init__(
        self,
        lead_field: NDArray[np.float64],
        noise_std: float = 0.0,
        alpha_superficial: float = 1.0,
        alpha_deep: float = 0.0,
    ) -> None:
        if lead_field.ndim != 2:
            raise ValueError(
                f"lead_field must be 2-D (N_channels, N_regions), got shape {lead_field.shape}"
            )
        assert_finite(lead_field, "lead_field")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std!r}")

        self.L: NDArray[np.float64] = lead_field.astype(np.float64)
        self.n_channels: int = lead_field.shape[0]
        self.n_regions: int = lead_field.shape[1]
        self.noise_std = noise_std
        self.alpha_superficial = alpha_superficial
        self.alpha_deep = alpha_deep

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def source_signal(self, trajectory: NDArray[np.float64]) -> NDArray[np.float64]:
        """Extract the source signal y from a state trajectory.

        y_r(t) = α_s · v_Es(r, t) + α_d · v_Ed(r, t)

        Args:
            trajectory: Shape (T+1, N_regions, 12) float64 from WholeBrainNetwork.simulate().

        Returns:
            y: Shape (T+1, N_regions) float64.
        """
        _check_trajectory(trajectory, self.n_regions)
        v_es = trajectory[:, :, _IDX_V_ES]  # (T+1, N_regions)
        v_ed = trajectory[:, :, _IDX_V_ED]  # (T+1, N_regions)
        return self.alpha_superficial * v_es + self.alpha_deep * v_ed

    def observe(
        self,
        trajectory: NDArray[np.float64],
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """Apply the forward model to produce an EEG time series.

        EEG(t) = L · y(t) + ε(t),   ε ~ N(0, σ_obs²·I) if noise_std > 0.

        Args:
            trajectory: Shape (T+1, N_regions, 12) float64.
            rng: Random generator for noise. If None and noise_std > 0, uses
                np.random.default_rng(). Pass a seeded generator for reproducibility.

        Returns:
            eeg: Shape (T+1, N_channels) float64.
        """
        y = self.source_signal(trajectory)  # (T+1, N_regions)
        eeg = y @ self.L.T  # (T+1, N_channels)

        if self.noise_std > 0.0:
            if rng is None:
                rng = np.random.default_rng()
            eeg = eeg + rng.normal(0.0, self.noise_std, eeg.shape)

        return eeg.astype(np.float64)

    def snr_db(
        self,
        trajectory: NDArray[np.float64],
        rng: np.random.Generator | None = None,
    ) -> float:
        """Estimate signal-to-noise ratio in dB for this forward model and trajectory.

        SNR = 10 · log10( var(L·y) / var(noise) )

        Returns float('inf') when noise_std == 0.
        """
        if self.noise_std == 0.0:
            return float("inf")
        y = self.source_signal(trajectory)
        signal = y @ self.L.T
        signal_var = float(np.var(signal))
        noise_var = self.noise_std**2
        if signal_var == 0.0:
            return float("-inf")
        return float(10.0 * np.log10(signal_var / noise_var))


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _check_trajectory(trajectory: NDArray[np.float64], n_regions: int) -> None:
    if trajectory.ndim != 3:
        raise ValueError(f"trajectory must be 3-D (T+1, N, 12), got shape {trajectory.shape}")
    if trajectory.shape[1] != n_regions:
        raise ValueError(
            f"trajectory has {trajectory.shape[1]} regions but lead_field expects {n_regions}"
        )
    if trajectory.shape[2] != 12:
        raise ValueError(
            f"trajectory must have 12 state variables per region, got {trajectory.shape[2]}"
        )
    assert_finite(trajectory, "trajectory")
