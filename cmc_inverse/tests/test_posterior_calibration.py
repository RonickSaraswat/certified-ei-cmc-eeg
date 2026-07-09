"""Tests for cmc_inverse/evaluation/calibration.py and posterior heads.

Validates:
  - SBC, coverage, ECE, and PPC on synthetic ground-truth distributions where
    the answer is known.
  - LowRankGaussianHead and EnsemblePosteriorHead emit shapes and finite
    gradients.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cmc_inverse.evaluation.calibration import (
    calibration_curve,
    credible_interval_coverage,
    posterior_predictive_check,
    sbc_rank,
    sbc_uniformity_pvalue,
)
from cmc_inverse.inverse.posterior_head import (
    EnsembleCMCPosterior,
    EnsemblePosteriorHead,
    LowRankCMCPosterior,
    LowRankGaussianHead,
    make_posterior_head,
)


class TestSBC:
    def test_well_calibrated_uniform(self) -> None:
        """If posterior == prior, SBC ranks should be uniform."""
        rng = np.random.default_rng(0)
        # 200 examples, 500 posterior samples per example, 1-D parameter
        n_examples, n_samples = 200, 500
        target = rng.standard_normal(n_examples)
        # "Posterior" samples drawn from the prior — i.e. independently of target
        post = rng.standard_normal((n_samples, n_examples))
        ranks = sbc_rank(post, target)
        p = sbc_uniformity_pvalue(ranks, n_bins=10)
        # Uniformity test should not reject at 1% significance level
        assert p > 0.01, f"expected uniform SBC, got p-value {p}"

    def test_overconfident_skews_ranks(self) -> None:
        """Overconfident posteriors push ranks toward the extremes."""
        rng = np.random.default_rng(1)
        n_examples, n_samples = 100, 200
        target = rng.standard_normal(n_examples)
        # Posterior collapsed to the prior mean — ranks will be peaked at 0.5*n
        post = np.zeros((n_samples, n_examples))
        ranks = sbc_rank(post, target)
        p = sbc_uniformity_pvalue(ranks, n_bins=10)
        # Should reject uniformity strongly
        assert p < 0.05, f"expected non-uniform SBC, got p-value {p}"


class TestCoverage:
    def test_well_calibrated_target_match(self) -> None:
        rng = np.random.default_rng(0)
        n_examples, n_samples = 1000, 1000
        target = rng.standard_normal(n_examples)
        post = rng.standard_normal((n_samples, n_examples))
        cov = credible_interval_coverage(post, target, level=0.9)
        # Should be close to nominal 0.9
        assert abs(cov - 0.9) < 0.05

    def test_invalid_level(self) -> None:
        with pytest.raises(ValueError):
            credible_interval_coverage(np.zeros((10, 5)), np.zeros(5), level=1.5)

    def test_shape_mismatch(self) -> None:
        with pytest.raises(ValueError):
            sbc_rank(np.zeros((10, 5)), np.zeros(7))


class TestCalibrationCurve:
    def test_low_ece_for_well_calibrated(self) -> None:
        rng = np.random.default_rng(0)
        target = rng.standard_normal(800)
        post = rng.standard_normal((1000, 800))
        curve = calibration_curve(post, target)
        assert curve.ece < 0.05
        assert curve.empirical.shape == curve.levels.shape


class TestPPC:
    def test_in_predicted_high_when_distributions_match(self) -> None:
        rng = np.random.default_rng(0)
        pred = rng.standard_normal((500,))
        obs = rng.standard_normal((100,))
        result = posterior_predictive_check(pred, obs)
        assert result["ppc_in_predicted_90"] > 0.7
        assert result["ppc_quantile_distance"] < 0.5

    def test_in_predicted_low_when_distributions_differ(self) -> None:
        rng = np.random.default_rng(0)
        pred = rng.standard_normal((500,))
        obs = rng.standard_normal((100,)) + 5.0  # shifted
        result = posterior_predictive_check(pred, obs)
        assert result["ppc_in_predicted_90"] < 0.2


# ---------------------------------------------------------------------------
# Posterior head shapes & gradients
# ---------------------------------------------------------------------------

B, R, NODE_DIM = 2, 4, 16


class TestLowRankHead:
    def test_returns_low_rank_posterior(self) -> None:
        head = LowRankGaussianHead(node_dim=NODE_DIM, low_rank_r=2)
        z = torch.randn(B, R, NODE_DIM)
        post = head(z)
        assert isinstance(post, LowRankCMCPosterior)
        assert post.x0_factor.shape[-1] == 2

    def test_marginal_std_matches_chol_decomposition(self) -> None:
        head = LowRankGaussianHead(node_dim=NODE_DIM, low_rank_r=3)
        z = torch.randn(B, R, NODE_DIM)
        post = head(z)
        std_x0 = post.marginal_std("x0")
        var = post.x0_diag.pow(2) + post.x0_factor.pow(2).sum(dim=-1)
        assert torch.allclose(std_x0, var.sqrt())

    def test_sample_shapes(self) -> None:
        head = LowRankGaussianHead(node_dim=NODE_DIM, low_rank_r=2)
        z = torch.randn(B, R, NODE_DIM)
        post = head(z)
        sampled = post.sample(n_samples=5)
        # x0_mean now has a leading sample dim
        assert sampled.x0_mean.shape[0] == 5
        # Diag/factor should remain the original shape (parameters of the dist)
        assert sampled.x0_diag.shape == post.x0_diag.shape

    def test_gradient_flow(self) -> None:
        head = LowRankGaussianHead(node_dim=NODE_DIM, low_rank_r=2)
        z = torch.randn(B, R, NODE_DIM, requires_grad=True)
        post = head(z)
        loss = post.x0_mean.sum() + post.theta_mean.sum()
        loss.backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()


class TestEnsembleHead:
    def test_returns_ensemble_posterior(self) -> None:
        head = EnsemblePosteriorHead(node_dim=NODE_DIM, ensemble_size=3)
        z = torch.randn(B, R, NODE_DIM)
        post = head(z)
        assert isinstance(post, EnsembleCMCPosterior)
        assert post.num_members == 3

    def test_empirical_mean_shape(self) -> None:
        head = EnsemblePosteriorHead(node_dim=NODE_DIM, ensemble_size=3)
        z = torch.randn(B, R, NODE_DIM)
        post = head(z)
        em = post.empirical_mean("theta")
        # Should match a single member's theta_mean shape
        assert em.shape == post.members[0].theta_mean.shape

    def test_minimum_size(self) -> None:
        with pytest.raises(ValueError):
            EnsemblePosteriorHead(node_dim=NODE_DIM, ensemble_size=1)


class TestMakePosteriorHead:
    def test_diagonal(self) -> None:
        from cmc_inverse.inverse.posterior_head import GaussianPosteriorHead

        head = make_posterior_head("diagonal", node_dim=NODE_DIM)
        assert isinstance(head, GaussianPosteriorHead)

    def test_low_rank(self) -> None:
        head = make_posterior_head("low_rank", node_dim=NODE_DIM, low_rank_r=2)
        assert isinstance(head, LowRankGaussianHead)

    def test_ensemble(self) -> None:
        head = make_posterior_head("ensemble", node_dim=NODE_DIM, ensemble_size=2)
        assert isinstance(head, EnsemblePosteriorHead)

    def test_unknown(self) -> None:
        with pytest.raises(ValueError):
            make_posterior_head("flow", node_dim=NODE_DIM)
