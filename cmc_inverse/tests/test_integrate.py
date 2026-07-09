"""Tests for cmc_inverse/cmc/integrate.py.

Scientific reference: a simple harmonic oscillator (SHO) with known exact solution is used
to verify that the RK4 integrator conserves energy to within the expected O(dt^4) error.

SHO: dy/dt = [y[1], -y[0]]  (angular frequency ω = 1)
Exact energy: E = 0.5*(y[0]^2 + y[1]^2)
"""

import numpy as np
import pytest

from cmc_inverse.cmc.integrate import euler, rk4


def _sho(t: float, y: np.ndarray) -> np.ndarray:
    """Simple harmonic oscillator dy/dt for y = [position, velocity]."""
    return np.array([y[1], -y[0]], dtype=np.float64)


class TestRK4:
    def test_output_shape(self) -> None:
        y0 = np.array([1.0, 0.0])
        traj = rk4(_sho, y0, dt=0.1, n_steps=10)
        assert traj.shape == (11, 2)

    def test_initial_condition_preserved(self) -> None:
        y0 = np.array([1.0, 0.0])
        traj = rk4(_sho, y0, dt=0.1, n_steps=10)
        np.testing.assert_array_equal(traj[0], y0)

    def test_energy_conservation_sho(self) -> None:
        # Energy E = 0.5*(x^2 + v^2) should remain close to 0.5 over 100 steps
        y0 = np.array([1.0, 0.0])
        traj = rk4(_sho, y0, dt=0.01, n_steps=1000)
        E = 0.5 * (traj[:, 0] ** 2 + traj[:, 1] ** 2)
        assert np.all(np.abs(E - 0.5) < 1e-6), f"Energy drift: max={np.abs(E - 0.5).max():.2e}"

    def test_invalid_dt(self) -> None:
        y0 = np.array([1.0, 0.0])
        with pytest.raises(ValueError):
            rk4(_sho, y0, dt=-0.1, n_steps=10)
        with pytest.raises(ValueError):
            rk4(_sho, y0, dt=0.0, n_steps=10)

    def test_invalid_n_steps(self) -> None:
        y0 = np.array([1.0, 0.0])
        with pytest.raises(ValueError):
            rk4(_sho, y0, dt=0.1, n_steps=0)

    def test_dtype_float64(self) -> None:
        y0 = np.array([1.0, 0.0])
        traj = rk4(_sho, y0, dt=0.1, n_steps=5)
        assert traj.dtype == np.float64

    def test_rk4_more_accurate_than_euler(self) -> None:
        # Compare final state error against exact solution: y(2π) = [1, 0]
        y0 = np.array([1.0, 0.0])
        exact = np.array([1.0, 0.0])  # one full period
        traj_rk4 = rk4(_sho, y0, dt=0.1, n_steps=63)  # ~2π steps
        traj_euler = euler(_sho, y0, dt=0.1, n_steps=63)
        err_rk4 = np.linalg.norm(traj_rk4[-1] - exact)
        err_euler = np.linalg.norm(traj_euler[-1] - exact)
        assert err_rk4 < err_euler, "RK4 should be more accurate than Euler for SHO"


class TestEuler:
    def test_output_shape(self) -> None:
        y0 = np.array([1.0, 0.0])
        traj = euler(_sho, y0, dt=0.1, n_steps=10)
        assert traj.shape == (11, 2)

    def test_initial_condition_preserved(self) -> None:
        y0 = np.array([1.0, 0.0])
        traj = euler(_sho, y0, dt=0.1, n_steps=10)
        np.testing.assert_array_equal(traj[0], y0)

    def test_invalid_dt(self) -> None:
        y0 = np.array([1.0, 0.0])
        with pytest.raises(ValueError):
            euler(_sho, y0, dt=0.0, n_steps=10)
