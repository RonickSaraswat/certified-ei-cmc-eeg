"""Tests for cmc_inverse/cmc/populations.py."""

import numpy as np

from cmc_inverse.cmc.populations import DEFAULT_R_MAX, firing_rate, population_derivatives, sigmoid


class TestSigmoid:
    def test_output_positive(self) -> None:
        v = np.linspace(-100, 100, 1000)
        assert np.all(sigmoid(v) > 0)

    def test_output_bounded_above(self) -> None:
        v = np.linspace(-100, 100, 1000)
        # sigmoid saturates to exactly r_max in float64 at extreme v; use <=
        assert np.all(sigmoid(v) <= DEFAULT_R_MAX)

    def test_half_max_at_v0(self) -> None:
        r = sigmoid(np.array([6.0]), rho=0.56, v0=6.0, r_max=5e-3)
        assert abs(r[0] - 2.5e-3) < 1e-12

    def test_scalar_array(self) -> None:
        r = sigmoid(np.array(0.0))
        assert r.shape == ()

    def test_r_max_respected(self) -> None:
        r = sigmoid(np.array([1000.0]), r_max=3e-3)
        assert r[0] <= 3e-3

    def test_slope_increases_steepness(self) -> None:
        v = np.array([7.0])
        r_shallow = sigmoid(v, rho=0.1, v0=6.0, r_max=DEFAULT_R_MAX)
        r_steep = sigmoid(v, rho=2.0, v0=6.0, r_max=DEFAULT_R_MAX)
        assert r_steep > r_shallow


class TestFiringRate:
    def test_alias_matches_sigmoid(self) -> None:
        v = np.linspace(-10, 10, 100)
        np.testing.assert_array_equal(firing_rate(v), sigmoid(v))


class TestPopulationDerivatives:
    def test_output_types(self) -> None:
        dv, du = population_derivatives(v=0.0, u=0.0, input_current=0.0, kappa=0.25, H=4.0)
        assert isinstance(dv, float)
        assert isinstance(du, float)

    def test_zero_state_zero_input_zero_derivatives(self) -> None:
        dv, du = population_derivatives(v=0.0, u=0.0, input_current=0.0, kappa=0.25, H=4.0)
        assert dv == 0.0
        assert du == 0.0

    def test_nonzero_input_drives_du(self) -> None:
        _, du = population_derivatives(v=0.0, u=0.0, input_current=1e-3, kappa=0.25, H=4.0)
        assert du > 0

    def test_restoring_force(self) -> None:
        _, du = population_derivatives(v=50.0, u=0.0, input_current=0.0, kappa=0.25, H=4.0)
        assert du < 0

    def test_damping(self) -> None:
        _, du = population_derivatives(v=0.0, u=10.0, input_current=0.0, kappa=0.25, H=4.0)
        assert du < 0
