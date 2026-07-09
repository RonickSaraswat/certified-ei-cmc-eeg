"""Whole-brain network of CMC nodes coupled via a structural connectome.

Each region is a CMCNode. Long-range connections are laminar-specific and excitatory:

  Feedforward (lower → higher):  r_Es(source, t−τ) → ext_Eg(target)
  Feedback   (higher → lower):   r_Ed(source, t−τ) → ext_Es(target)

SC[target, source] is the connection weight from source to target.
Conduction delays τ_ij = D[target, source] / v_cond are implemented as integer steps via
a circular firing-rate history buffer of shape (max_delay+1, N, 6).

State convention:
  whole_state: (N, 12) float64   — row r is the state of region r (v[6] + u[6])

Trajectory convention:
  trajectory: (T+1, N, 12) float64   — row t is whole_state at step t

See docs/model_spec.md Section 4 for the full coupling equations.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.cmc.populations import sigmoid
from cmc_inverse.utils.checks import assert_finite, assert_positive, assert_shape

# Population indices used in inter-regional coupling (must match cmc.py ordering)
_IDX_ES: int = 0  # superficial excitatory — feedforward source, feedback target
_IDX_EG: int = 2  # granular excitatory   — feedforward target
_IDX_ED: int = 4  # deep excitatory       — feedback source

_N_POP: int = 6


def build_delay_steps(
    distances: NDArray[np.float64],
    v_cond: float,
    dt: float,
) -> NDArray[np.int64]:
    """Convert a tract-length matrix to integer delay steps.

    Args:
        distances: Shape (N, N) float64, tract lengths in mm. Diagonal is ignored.
            Off-diagonal entries must be >= 0.
        v_cond: Conduction velocity in mm/ms. Must be > 0.
        dt: Integration time step in ms. Must be > 0.

    Returns:
        delay_steps: Shape (N, N) int64, rounded delay in integration steps.
            Self-connections (diagonal) are set to 0.
    """
    assert_positive(v_cond, "v_cond")
    assert_positive(dt, "dt")
    n = distances.shape[0]
    assert_shape(distances, [n, n], "distances")
    if np.any(distances < 0):
        raise ValueError("All distances must be >= 0")

    raw = distances / (v_cond * dt)
    steps = np.round(raw).astype(np.int64)
    np.fill_diagonal(steps, 0)
    return steps


class WholeBrainNetwork:
    """N CMC nodes coupled through a structural connectome with conduction delays.

    Parameters
    ----------
    nodes:
        Sequence of N CMCNode instances (one per region). All nodes share the same
        r_max, rho, and v0 by convention; mixed configurations are allowed but not
        validated — the caller is responsible for consistency.
    sc:
        Structural connectivity matrix, shape (N, N) float64. sc[j, i] is the
        weight of the projection from region i to region j. Must be >= 0.
        Diagonal entries should be 0 (no self-coupling through SC).
    delay_steps:
        Integer delay in integration steps for each directed pair, shape (N, N) int64.
        delay_steps[j, i] is how many steps ago region i's firing rate is used when
        computing input to region j. Produced by build_delay_steps().
    g_ff:
        Feedforward coupling gain (dimensionless, scales SC). Must be > 0.
    g_fb:
        Feedback coupling gain. Must be > 0.
    """

    def __init__(
        self,
        nodes: Sequence[CMCNode],
        sc: NDArray[np.float64],
        delay_steps: NDArray[np.int64],
        g_ff: float | NDArray[np.float64] = 1.0,
        g_fb: float | NDArray[np.float64] = 0.5,
    ) -> None:
        n = len(nodes)
        if n < 1:
            raise ValueError("Network must contain at least one region")
        assert_shape(sc, [n, n], "sc")
        assert_shape(delay_steps, [n, n], "delay_steps")
        if np.any(sc < 0):
            raise ValueError("sc must be >= 0 everywhere")
        if np.any(delay_steps < 0):
            raise ValueError("delay_steps must be >= 0 everywhere")

        # Accept either a scalar gain (legacy: g_ff_mat = scalar * sc) or a full
        # [R, R] edgewise coupling matrix. The simulator uses the precomputed
        # g_ff_mat / g_fb_mat directly in compute_external; the scalar path stays
        # backwards-compatible for existing tests and the legacy scalar-times-SC
        # synthetic. Per-edge gains are how the edgewise-truth benchmark exposes
        # FF/FB variation beyond raw structural geometry.
        def _resolve_gain(
            g: float | NDArray[np.float64], name: str
        ) -> tuple[float, NDArray[np.float64]]:
            if isinstance(g, np.ndarray):
                assert_shape(g, [n, n], name)
                if np.any(g < 0):
                    raise ValueError(f"{name} must be >= 0 everywhere")
                # scalar slot kept as nan for the matrix path; not used downstream.
                return float("nan"), g.astype(np.float64)
            assert_positive(float(g), name)
            return float(g), (float(g) * sc).astype(np.float64)

        g_ff_scalar, g_ff_mat = _resolve_gain(g_ff, "g_ff")
        g_fb_scalar, g_fb_mat = _resolve_gain(g_fb, "g_fb")

        self.nodes = list(nodes)
        self.n_regions: int = n
        self.sc = sc
        self.delay_steps = delay_steps
        self.g_ff = g_ff_scalar  # legacy attribute; NaN under matrix path
        self.g_fb = g_fb_scalar
        self.g_ff_mat: NDArray[np.float64] = g_ff_mat
        self.g_fb_mat: NDArray[np.float64] = g_fb_mat

        # Pre-compute maximum delay so the history buffer is sized once
        self.max_delay: int = int(delay_steps.max())

        # Cache which (target, source) pairs are actually connected — avoids iterating
        # over zeros in the main loop
        tgt_idx, src_idx = np.nonzero(sc)
        self._connected_targets: NDArray[np.int64] = tgt_idx.astype(np.int64)
        self._connected_sources: NDArray[np.int64] = src_idx.astype(np.int64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def zero_state(self) -> NDArray[np.float64]:
        """Return a zero initial whole-brain state of shape (N, 12) float64."""
        return np.zeros((self.n_regions, 12), dtype=np.float64)

    def simulate(
        self,
        n_steps: int,
        dt: float,
        initial_state: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Simulate the whole-brain network for n_steps using forward Euler with delayed input.

        Delays are evaluated at the start of each step (zero-order hold). This is
        equivalent to a first-order delay approximation and is the standard approach
        for delay-differential equations discretised with fixed dt.

        Args:
            n_steps: Number of integration steps.
            dt: Time step in ms. Must be > 0.
            initial_state: Shape (N, 12) float64. Defaults to zero_state().

        Returns:
            trajectory: Shape (n_steps+1, N, 12) float64.
        """
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")
        assert_positive(dt, "dt")

        n = self.n_regions
        state = self.zero_state() if initial_state is None else initial_state.copy()
        assert_shape(state, [n, 12], "initial_state")
        assert_finite(state, "initial_state")

        # History buffer: (max_delay+1, N, 6) — stores firing rates per region per step
        buf_size = self.max_delay + 1
        r_hist = np.zeros((buf_size, n, _N_POP), dtype=np.float64)

        # Pre-fill history with resting firing rates so delayed inputs are non-trivial
        # for regions with non-zero initial state; for zero state this is just r(0)
        r0 = self._all_firing_rates(state)
        r_hist[:] = r0[np.newaxis, :, :]  # broadcast to all history slots

        trajectory = np.empty((n_steps + 1, n, 12), dtype=np.float64)
        trajectory[0] = state

        for step in range(n_steps):
            buf_idx = step % buf_size

            # Write current firing rates into history
            r_now = self._all_firing_rates(state)
            r_hist[buf_idx] = r_now

            # Compute delayed inter-regional external inputs
            ext = self._inter_regional_input(r_hist, buf_idx, buf_size)

            # Advance each region by one Euler step
            new_state = np.empty_like(state)
            for r_idx, node in enumerate(self.nodes):
                ds = node.derivatives(state[r_idx], ext[r_idx])
                new_state[r_idx] = state[r_idx] + dt * ds

            state = new_state
            trajectory[step + 1] = state

        return trajectory

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _all_firing_rates(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return firing rates for all regions, shape (N, 6)."""
        # Reuse the first node's sigmoid parameters; if nodes differ the caller
        # must provide their own implementation
        node0 = self.nodes[0]
        v = state[:, :_N_POP]  # (N, 6)
        return sigmoid(v, rho=node0.rho, v0=node0.v0, r_max=node0.r_max)

    def _inter_regional_input(
        self,
        r_hist: NDArray[np.float64],
        current_buf_idx: int,
        buf_size: int,
    ) -> NDArray[np.float64]:
        """Compute the inter-regional external drive for each region at the current step.

        Returns:
            ext: Shape (N, 6) float64. ext[j, k] is the external drive to population k
                of region j from all connected source regions (with delays).
        """
        n = self.n_regions
        ext = np.zeros((n, _N_POP), dtype=np.float64)

        for tgt, src in zip(self._connected_targets, self._connected_sources):
            d_steps = int(self.delay_steps[tgt, src])
            # Index into circular buffer: step (current - d_steps) mod buf_size
            hist_idx = (current_buf_idx - d_steps) % buf_size
            r_src = r_hist[hist_idx, src]  # (6,) delayed firing rates of source region

            # Per-edge coupling reads from precomputed g_ff_mat / g_fb_mat. Under
            # the scalar-times-SC legacy path this equals scalar * sc[tgt, src];
            # under the edgewise-truth path each entry has been drawn independently.
            ext[tgt, _IDX_EG] += self.g_ff_mat[tgt, src] * r_src[_IDX_ES]  # FF: E_s → E_g
            ext[tgt, _IDX_ES] += self.g_fb_mat[tgt, src] * r_src[_IDX_ED]  # FB: E_d → E_s

        return ext

    def firing_rates_trajectory(self, trajectory: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert a state trajectory to firing rates.

        Args:
            trajectory: Shape (T+1, N, 12) float64.

        Returns:
            r_traj: Shape (T+1, N, 6) float64.
        """
        node0 = self.nodes[0]
        v = trajectory[:, :, :_N_POP]  # (T+1, N, 6)
        return sigmoid(v, rho=node0.rho, v0=node0.v0, r_max=node0.r_max)
