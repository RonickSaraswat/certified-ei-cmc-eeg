"""Numerical integrators for CMC ODE systems.

All integrators accept a callable f(t, y) -> dy/dt and return the full trajectory.
No external dependencies beyond numpy — swap for torchdiffeq in Stage 2 if needed.
"""

from typing import Callable

import numpy as np
from numpy.typing import NDArray


def rk4(
    f: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    y0: NDArray[np.float64],
    dt: float,
    n_steps: int,
) -> NDArray[np.float64]:
    """Fourth-order Runge-Kutta integrator.

    Args:
        f: Derivative function f(t, y) -> dy/dt. y shape: (state_dim,).
        y0: Initial state, shape (state_dim,) float64.
        dt: Time step in ms. Must be > 0.
        n_steps: Number of steps to integrate.

    Returns:
        trajectory: Shape (n_steps + 1, state_dim) float64. Row 0 is y0.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")

    state_dim = y0.shape[0]
    traj = np.empty((n_steps + 1, state_dim), dtype=np.float64)
    traj[0] = y0

    y = y0.copy()
    t = 0.0
    for i in range(n_steps):
        k1 = f(t, y)
        k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = f(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
        traj[i + 1] = y

    return traj


def euler(
    f: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    y0: NDArray[np.float64],
    dt: float,
    n_steps: int,
) -> NDArray[np.float64]:
    """Forward Euler integrator (first-order). Use for sanity-checking RK4.

    Args:
        f: Derivative function f(t, y) -> dy/dt.
        y0: Initial state, shape (state_dim,) float64.
        dt: Time step in ms. Must be > 0.
        n_steps: Number of steps to integrate.

    Returns:
        trajectory: Shape (n_steps + 1, state_dim) float64. Row 0 is y0.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")

    state_dim = y0.shape[0]
    traj = np.empty((n_steps + 1, state_dim), dtype=np.float64)
    traj[0] = y0

    y = y0.copy()
    t = 0.0
    for i in range(n_steps):
        y = y + dt * f(t, y)
        t += dt
        traj[i + 1] = y

    return traj
