"""Firing rate function and per-population ODE derivatives for the CMC neural mass model.

Population state convention (second-order system):
  state = [v, u]  where u = dv/dt
  shape: (2,) per population

Equation (from model_spec.md Section 3):
  dv/dt = u
  du/dt = κ·H·input_current  −  2·κ·u  −  κ²·v
  r_k = S(v_k)   (firing rate computed separately, fed into input_current)
  S(v) = r_max / (1 + exp(−ρ·(v − v_0)))

Units:
  τ in ms  →  κ = 1/τ in ms⁻¹
  r_max in ms⁻¹  (5 Hz = 0.005 ms⁻¹)
  input_current in ms⁻¹  (weighted sum of firing rates)
  H in mV
  v, u in mV and mV/ms respectively
  du/dt in mV/ms²  (= ms⁻¹ · mV · ms⁻¹)
"""

import numpy as np
from numpy.typing import NDArray

# 5 Hz expressed in ms⁻¹; must match the time unit of τ (milliseconds)
DEFAULT_R_MAX: float = 5e-3


def sigmoid(
    v: NDArray[np.float64],
    rho: float = 0.56,
    v0: float = 6.0,
    r_max: float = DEFAULT_R_MAX,
) -> NDArray[np.float64]:
    """Sigmoid firing rate function S(v).

    Args:
        v: Membrane potential(s), any shape, mV analog units.
        rho: Slope parameter, mV⁻¹. Must be > 0.
        v0: Half-maximum threshold, mV.
        r_max: Maximum firing rate in ms⁻¹ (e.g. 5 Hz = 5e-3 ms⁻¹). Must be > 0.

    Returns:
        Firing rate(s), same shape as v, in [0, r_max].
    """
    return r_max / (1.0 + np.exp(-rho * (v - v0)))


def firing_rate(
    v: NDArray[np.float64],
    rho: float = 0.56,
    v0: float = 6.0,
    r_max: float = DEFAULT_R_MAX,
) -> NDArray[np.float64]:
    """Alias for sigmoid; returns firing rates from membrane potentials."""
    return sigmoid(v, rho=rho, v0=v0, r_max=r_max)


def population_derivatives(
    v: float,
    u: float,
    input_current: float,
    kappa: float,
    H: float,
) -> tuple[float, float]:
    """Compute (dv/dt, du/dt) for a single neural mass population.

    The input_current is the pre-computed weighted sum of source firing rates
    (in ms⁻¹). The sigmoid is NOT applied here — it is applied upstream when
    computing firing rates r = S(v) from potentials.

    Args:
        v: Membrane potential (mV).
        u: Velocity state dv/dt (mV/ms).
        input_current: Σ_j W[k,j]·r_j + ext_k in ms⁻¹.
        kappa: Inverse synaptic time constant 1/τ in ms⁻¹. Must be > 0.
        H: Max post-synaptic amplitude (mV). Must be > 0.

    Returns:
        (dv_dt, du_dt): derivatives in (mV/ms, mV/ms²).
    """
    dv_dt = u
    du_dt = kappa * H * input_current - 2.0 * kappa * u - kappa**2 * v
    return dv_dt, du_dt
