"""Canonical Microcircuit (CMC) node for a single cortical region.

Six populations (indexed 0–5):
  0  E_s  superficial excitatory  (L2/3)
  1  I_s  superficial inhibitory  (L2/3)
  2  E_g  granular excitatory     (L4)   — zeroed in agranular cortex
  3  I_g  granular inhibitory     (L4)   — zeroed in agranular cortex
  4  E_d  deep excitatory         (L5/6)
  5  I_d  deep inhibitory         (L5/6)

State vector (12,) float64:
  state[:6]  = v  (membrane potentials)
  state[6:]  = u  (velocity, dv/dt)

Within-region weight matrix W (6, 6), row = target, col = source.
Positive entries are excitatory projections; negative entries are inhibitory.

ODE (per population k, from model_spec.md Section 3):
  dv_k/dt = u_k
  du_k/dt = κ_k · H_k · (Σ_j W[k,j]·r_j + input_k) − 2·κ_k·u_k − κ_k²·v_k
  r_k     = S(v_k)
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.cmc.populations import sigmoid
from cmc_inverse.utils.checks import assert_finite, assert_positive, assert_shape

_N_POP = 6  # number of populations per CMC node


class CorticalType(Enum):
    GRANULAR = auto()  # full L4 (sensory cortex)
    DYSGRANULAR = auto()  # reduced L4 (transitional cortex)
    AGRANULAR = auto()  # no L4 (prefrontal / motor cortex)


_E_E_GAIN: float = 128.0  # excitatory → excitatory connection
_E_I_GAIN: float = 33.75  # excitatory → inhibitory (and inhibitory → excitatory)


def _default_gains() -> NDArray[np.float64]:
    """Return the 9 canonical gain scalars γ_1..γ_9 per the Jansen-Rit parameterization.

    Gain indexing:
      0: I_s → E_s  (I→E)   33.75
      1: E_g → E_s  (E→E)  128
      2: E_d → E_s  (E→E)  128
      3: E_s → I_s  (E→I)   33.75
      4: I_g → E_g  (I→E)   33.75
      5: E_g → I_g  (E→I)   33.75
      6: E_s → E_d  (E→E)  128
      7: I_d → E_d  (I→E)   33.75
      8: E_d → I_d  (E→I)   33.75
    """
    return np.array(
        [
            _E_I_GAIN,  # 0: I_s → E_s
            _E_E_GAIN,  # 1: E_g → E_s
            _E_E_GAIN,  # 2: E_d → E_s
            _E_I_GAIN,  # 3: E_s → I_s
            _E_I_GAIN,  # 4: I_g → E_g
            _E_I_GAIN,  # 5: E_g → I_g
            _E_E_GAIN,  # 6: E_s → E_d
            _E_I_GAIN,  # 7: I_d → E_d
            _E_I_GAIN,  # 8: E_d → I_d
        ],
        dtype=np.float64,
    )


def _build_weight_matrix(
    gains: NDArray[np.float64],
    cortical_type: CorticalType,
) -> NDArray[np.float64]:
    """Construct the within-region weight matrix W from gain scalars.

    W[target, source] — positive = excitatory projection, negative = inhibitory.

    Gain indexing (0-based):
      0: I_s → E_s  (inhibitory, enters W as negative)
      1: E_g → E_s
      2: E_d → E_s
      3: E_s → I_s
      4: I_g → E_g  (inhibitory)
      5: E_g → I_g
      6: E_s → E_d
      7: I_d → E_d  (inhibitory)
      8: E_d → I_d
    """
    assert_shape(gains, [9], "gains")
    W = np.zeros((_N_POP, _N_POP), dtype=np.float64)

    W[0, 1] = -gains[0]  # I_s(1)  → E_s(0)  inhibitory
    W[0, 2] = gains[1]  # E_g(2)  → E_s(0)  feedforward
    W[0, 4] = gains[2]  # E_d(4)  → E_s(0)  feedback
    W[1, 0] = gains[3]  # E_s(0)  → I_s(1)
    W[2, 3] = -gains[4]  # I_g(3)  → E_g(2)  inhibitory
    W[3, 2] = gains[5]  # E_g(2)  → I_g(3)
    W[4, 0] = gains[6]  # E_s(0)  → E_d(4)
    W[4, 5] = -gains[7]  # I_d(5)  → E_d(4)  inhibitory
    W[5, 4] = gains[8]  # E_d(4)  → I_d(5)

    if cortical_type == CorticalType.AGRANULAR:
        W[2, :] = 0.0
        W[3, :] = 0.0
        W[:, 2] = 0.0
        W[:, 3] = 0.0
    elif cortical_type == CorticalType.DYSGRANULAR:
        # Reduce L4 influence by half
        W[2, :] *= 0.5
        W[3, :] *= 0.5
        W[:, 2] *= 0.5
        W[:, 3] *= 0.5

    return W


class CMCNode:
    """Single-region Canonical Microcircuit node.

    Parameters
    ----------
    tau_e:
        Excitatory synaptic time constant, ms. Must be > 0.
    tau_i:
        Inhibitory synaptic time constant, ms. Must be > 0.
    H_e:
        Max excitatory post-synaptic amplitude, mV. Must be > 0.
    H_i:
        Max inhibitory post-synaptic amplitude, mV. Must be > 0.
    gains:
        Array (9,) of non-negative connection gain scalars γ_1..γ_9.
        Defaults to Jansen-Rit canonical values (128 for E→E, 33.75 for E→I and I→E).
    cortical_type:
        GRANULAR (full L4), DYSGRANULAR (half L4), or AGRANULAR (no L4).
    rho:
        Sigmoid slope, mV⁻¹. Must be > 0.
    v0:
        Sigmoid threshold, mV.
    r_max:
        Max firing rate. Must be > 0.
    """

    N_POP: int = _N_POP

    def __init__(
        self,
        tau_e: float = 4.0,
        tau_i: float = 16.0,
        H_e: float = 4.0,
        H_i: float = 32.0,
        gains: NDArray[np.float64] | None = None,
        cortical_type: CorticalType = CorticalType.GRANULAR,
        rho: float = 0.56,
        v0: float = 6.0,
        r_max: float = 5e-3,
    ) -> None:
        assert_positive(tau_e, "tau_e")
        assert_positive(tau_i, "tau_i")
        assert_positive(H_e, "H_e")
        assert_positive(H_i, "H_i")
        assert_positive(rho, "rho")
        assert_positive(r_max, "r_max")

        self.tau_e = tau_e
        self.tau_i = tau_i
        self.H_e = H_e
        self.H_i = H_i
        self.rho = rho
        self.v0 = v0
        self.r_max = r_max
        self.cortical_type = cortical_type

        _gains = _default_gains() if gains is None else np.asarray(gains, dtype=np.float64)
        if np.any(_gains < 0):
            raise ValueError("All gains must be >= 0")
        self.W: NDArray[np.float64] = _build_weight_matrix(_gains, cortical_type)

        # κ per population: excitatory for {0,2,4}, inhibitory for {1,3,5}
        kappa_e = 1.0 / tau_e
        kappa_i = 1.0 / tau_i
        self._kappa = np.array(
            [kappa_e, kappa_i, kappa_e, kappa_i, kappa_e, kappa_i], dtype=np.float64
        )
        self._H = np.array([H_e, H_i, H_e, H_i, H_e, H_i], dtype=np.float64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def derivatives(
        self,
        state: NDArray[np.float64],
        external_input: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute dstate/dt for the CMC node.

        Args:
            state: Shape (12,) float64. First 6 entries = v, last 6 = u.
            external_input: Shape (6,) float64, per-population external drive.
                Defaults to zeros.

        Returns:
            dstate/dt: Shape (12,) float64.
        """
        assert_shape(state, [12], "state")
        assert_finite(state, "state")

        if external_input is None:
            ext = np.zeros(_N_POP, dtype=np.float64)
        else:
            assert_shape(external_input, [_N_POP], "external_input")
            ext = external_input

        v = state[:_N_POP]
        u = state[_N_POP:]

        r = sigmoid(v, rho=self.rho, v0=self.v0, r_max=self.r_max)

        # Input current per population: I_k = Σ_j W[k,j]·r_j + ext_k
        input_current = self.W @ r + ext  # shape (6,)

        dv = u
        # Alpha-function ODE: κ·H·input − 2κu − κ²v  (no second sigmoid on input_current)
        du = self._kappa * self._H * input_current - (2.0 * self._kappa * u) - (self._kappa**2 * v)

        return np.concatenate([dv, du])

    def firing_rates(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return firing rates r = S(v) from a state vector.

        Args:
            state: Shape (12,) float64.

        Returns:
            r: Shape (6,) float64, values in (0, r_max).
        """
        assert_shape(state, [12], "state")
        v = state[:_N_POP]
        return sigmoid(v, rho=self.rho, v0=self.v0, r_max=self.r_max)

    def zero_state(self) -> NDArray[np.float64]:
        """Return a zero initial state vector (12,) float64."""
        return np.zeros(2 * _N_POP, dtype=np.float64)
