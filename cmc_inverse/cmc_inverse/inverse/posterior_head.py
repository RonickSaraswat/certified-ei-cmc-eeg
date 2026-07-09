"""Gaussian posterior heads for the Stage 4 inverse architecture.

Each head takes a per-region latent vector and outputs a diagonal Gaussian
distribution over one inference target via a mean and log_std prediction.
Reparameterisation sampling (mu + eps * std) flows gradients through samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from cmc_inverse.cmc.node_torch import N_PARAMS, N_STATE


def extract_theta_moments(posterior: object) -> tuple[Tensor, Tensor]:
    """Return (theta_mean, theta_std) in raw (unconstrained) space.

    Works uniformly across the three concrete posterior types:

    - ``CMCPosterior``         (diagonal)  → theta_mean, exp(theta_log_std)
    - ``LowRankCMCPosterior``  (low-rank)  → theta_mean, sqrt(diag^2 + Σ_r factor_r^2)
    - ``EnsembleCMCPosterior`` (ensemble)  → mixture marginals:
          mean = E_k[mean_k]
          var  = E_k[var_k] + Var_k[mean_k]   (mixture variance identity)

    Used by diagnostics that need to score posterior means and per-sample
    standard deviations without caring which head produced them. Returns
    tensors of shape ``[..., N_PARAMS]`` matching the posterior batch shape.
    """
    # Ensemble: mixture of diagonal members → mixture marginals.
    if hasattr(posterior, "members") and not hasattr(posterior, "theta_mean"):
        member_means = torch.stack(
            [m.theta_mean for m in posterior.members], dim=0
        )  # [K, B, R, N_PARAMS]
        member_log_stds = torch.stack(
            [m.theta_log_std for m in posterior.members], dim=0
        )
        mu = member_means.mean(dim=0)
        var_within = (2.0 * member_log_stds).exp().mean(dim=0)
        var_between = member_means.var(dim=0, unbiased=False)
        return mu, (var_within + var_between).clamp(min=1e-30).sqrt()

    # Low-rank: variance = diagonal^2 + sum over rank dim of factor^2
    if hasattr(posterior, "theta_diag") and hasattr(posterior, "theta_factor"):
        diag = posterior.theta_diag
        factor = posterior.theta_factor
        var = diag.pow(2) + factor.pow(2).sum(dim=-1)
        return posterior.theta_mean, var.clamp(min=1e-30).sqrt()

    # Diagonal: straight from the named fields.
    if hasattr(posterior, "theta_mean") and hasattr(posterior, "theta_log_std"):
        return posterior.theta_mean, posterior.theta_log_std.exp()

    raise TypeError(
        f"extract_theta_moments: unsupported posterior type {type(posterior).__name__}"
    )


@dataclass
class CMCPosterior:
    """Named posterior distributions returned by GaussianPosteriorHead.

    Shapes (B = batch, R = regions, T = time steps, S = samples):
        x0_mean,   x0_log_std:    [B, R, N_STATE]
        theta_mean, theta_log_std:[B, R, N_PARAMS]  — in unconstrained space
        g_ff_mean,  g_ff_log_std: [B, R, R]         — in unconstrained space
        g_fb_mean,  g_fb_log_std: [B, R, R]
    """

    x0_mean: Tensor
    x0_log_std: Tensor
    theta_mean: Tensor
    theta_log_std: Tensor
    g_ff_mean: Tensor
    g_ff_log_std: Tensor
    g_fb_mean: Tensor
    g_fb_log_std: Tensor

    def sample(self, n_samples: int = 1) -> "CMCPosterior":
        """Draw samples via the reparameterisation trick.

        Returns a CMCPosterior whose *_mean fields hold n_samples stacked
        along a new leading dimension [S, B, ...].
        """

        def rsample(mu: Tensor, log_std: Tensor) -> Tensor:
            eps = torch.randn(n_samples, *mu.shape, device=mu.device, dtype=mu.dtype)
            return mu.unsqueeze(0) + eps * log_std.exp().unsqueeze(0)

        return CMCPosterior(
            x0_mean=rsample(self.x0_mean, self.x0_log_std),
            x0_log_std=self.x0_log_std,
            theta_mean=rsample(self.theta_mean, self.theta_log_std),
            theta_log_std=self.theta_log_std,
            g_ff_mean=rsample(self.g_ff_mean, self.g_ff_log_std),
            g_ff_log_std=self.g_ff_log_std,
            g_fb_mean=rsample(self.g_fb_mean, self.g_fb_log_std),
            g_fb_log_std=self.g_fb_log_std,
        )

    def kl_to_prior(self) -> Tensor:
        """Sum KL(q || prior) across all inferred variables.

        theta uses a per-parameter Gaussian prior whose moments match the
        empirical raw-space distribution implied by the simulator's
        uniform-in-physical-space sampling (see node_torch.THETA_PRIOR_MEAN
        and THETA_PRIOR_LOG_STD). This removes the bias toward the midpoint
        of PARAM_BOUNDS that an N(0, I) prior would otherwise induce.

        x0, g_ff, g_fb retain the N(0, 1) prior. There is no clear
        data-generating distribution on the raw space for those variables.
        """
        # Local import to avoid a hard import cycle at module load.
        from cmc_inverse.cmc.node_torch import THETA_PRIOR_LOG_STD, THETA_PRIOR_MEAN

        device = self.x0_mean.device
        dtype = self.x0_mean.dtype
        kl = torch.zeros(1, device=device, dtype=dtype)

        # theta: KL(N(mu_q, sig_q^2) || N(mu_p, sig_p^2)).
        prior_mu = THETA_PRIOR_MEAN.to(device=device, dtype=dtype)
        prior_log_std = THETA_PRIOR_LOG_STD.to(device=device, dtype=dtype)
        var_q = (2.0 * self.theta_log_std).exp()
        var_p = (2.0 * prior_log_std).exp()
        kl_theta = (
            prior_log_std
            - self.theta_log_std
            + (var_q + (self.theta_mean - prior_mu) ** 2) / (2.0 * var_p)
            - 0.5
        )
        kl = kl + kl_theta.sum()

        # x0, g_ff, g_fb: standard normal prior.
        for mu, log_std in [
            (self.x0_mean, self.x0_log_std),
            (self.g_ff_mean, self.g_ff_log_std),
            (self.g_fb_mean, self.g_fb_log_std),
        ]:
            var = (2.0 * log_std).exp()
            kl = kl + (0.5 * (var + mu**2 - 1.0 - 2.0 * log_std)).sum()
        return kl

    # Backward-compat alias. Old call sites still reference this name.
    def kl_to_standard_normal(self) -> Tensor:
        return self.kl_to_prior()


class _RegionHead(nn.Module):
    """Linear head producing mean and log_std from per-region features."""

    def __init__(self, in_dim: int, out_dim: int, log_std_init: float = -2.0) -> None:
        super().__init__()
        self.mean_head = nn.Linear(in_dim, out_dim)
        self.log_std_head = nn.Linear(in_dim, out_dim)
        # Initialise log_std to a small value so initial uncertainty is moderate
        with torch.no_grad():
            self.log_std_head.bias.fill_(log_std_init)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        return self.mean_head(z), self.log_std_head(z)


class _ConnectivityHead(nn.Module):
    """Rank-1 factored head for [B, R, R] connectivity distributions.

    delta[b, tgt, src] = u_tgt[b, tgt] · u_src[b, src]
    This keeps the head compact (O(R) rather than O(R^2) parameters) while
    still producing asymmetric connectivity matrices.
    """

    def __init__(self, in_dim: int, rank: int = 4, log_std_init: float = -3.0) -> None:
        super().__init__()
        self.rank = rank
        self.mean_tgt = nn.Linear(in_dim, rank)
        self.mean_src = nn.Linear(in_dim, rank)
        self.log_std_tgt = nn.Linear(in_dim, rank)
        self.log_std_src = nn.Linear(in_dim, rank)
        with torch.no_grad():
            self.log_std_tgt.bias.fill_(log_std_init)
            self.log_std_src.bias.fill_(log_std_init)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        # z: [B, R, in_dim]
        u_m = self.mean_tgt(z)  # [B, R, rank]
        v_m = self.mean_src(z)
        u_s = self.log_std_tgt(z)
        v_s = self.log_std_src(z)

        mean = torch.bmm(u_m, v_m.transpose(1, 2)) / self.rank  # [B, R, R]
        # Log_std: outer sum in log-space (conservative — combines uncertainties)
        log_std = (torch.bmm(u_s, v_s.transpose(1, 2)) / self.rank).clamp(min=-6.0, max=2.0)
        return mean, log_std


class GaussianPosteriorHead(nn.Module):
    """Diagonal Gaussian posterior over CMC latent variables.

    Takes per-region latent vectors from the error-correction loop and produces
    a CMCPosterior with mean and log_std for every inference target.

    Parameters
    ----------
    node_dim:    dimensionality of per-region input features
    g_rank:      rank for the connectivity outer-product heads
    """

    def __init__(self, node_dim: int, g_rank: int = 4) -> None:
        super().__init__()
        self.x0_head = _RegionHead(node_dim, N_STATE)
        self.theta_head = _RegionHead(node_dim, N_PARAMS)
        self.g_ff_head = _ConnectivityHead(node_dim, rank=g_rank)
        self.g_fb_head = _ConnectivityHead(node_dim, rank=g_rank)

    def forward(self, z: Tensor) -> CMCPosterior:
        """Compute posterior distributions from per-region features.

        Args:
            z: [B, R, node_dim]

        Returns:
            posterior: CMCPosterior with mean/log_std fields
        """
        x0_mu, x0_ls = self.x0_head(z)
        th_mu, th_ls = self.theta_head(z)
        gff_mu, gff_ls = self.g_ff_head(z)
        gfb_mu, gfb_ls = self.g_fb_head(z)

        return CMCPosterior(
            x0_mean=x0_mu,
            x0_log_std=x0_ls,
            theta_mean=th_mu,
            theta_log_std=th_ls,
            g_ff_mean=gff_mu,
            g_ff_log_std=gff_ls,
            g_fb_mean=gfb_mu,
            g_fb_log_std=gfb_ls,
        )


# ---------------------------------------------------------------------------
# Low-rank Gaussian head (Stage 8)
# ---------------------------------------------------------------------------


class _LowRankRegionHead(nn.Module):
    """Per-region low-rank Gaussian: Σ = diag(d^2) + U U^T over `out_dim` dims.

    Outputs:
      mean    [B, R, out_dim]
      diag    [B, R, out_dim]   (positive — sqrt of diagonal var)
      factor  [B, R, out_dim, rank]   (low-rank factor U)
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int = 4,
        diag_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.rank = rank
        self.mean_head = nn.Linear(in_dim, out_dim)
        # Diagonal sqrt-std via softplus(raw) — bias initialised so std ≈ exp(diag_init)
        self.diag_head = nn.Linear(in_dim, out_dim)
        self.factor_head = nn.Linear(in_dim, out_dim * rank)
        with torch.no_grad():
            self.diag_head.bias.fill_(diag_init)
            # Initialise factor to small values so initial covariance is near-diagonal
            nn.init.normal_(self.factor_head.weight, std=0.01)
            nn.init.zeros_(self.factor_head.bias)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, R, _ = z.shape
        mean = self.mean_head(z)
        diag = nn.functional.softplus(self.diag_head(z)) + 1e-4
        factor = self.factor_head(z).view(B, R, self.out_dim, self.rank)
        return mean, diag, factor


@dataclass
class LowRankCMCPosterior:
    """Posterior with diagonal + low-rank Gaussian over each per-region variable.

    Per region the covariance is Σ = diag(d^2) + U U^T.

    Shapes (B = batch, R = regions, S = samples):
        x0_mean:     [B, R, N_STATE]
        x0_diag:     [B, R, N_STATE]      (sqrt of diagonal var)
        x0_factor:   [B, R, N_STATE, r]
        theta_*:     analogous over N_PARAMS
        g_ff_mean / g_fb_mean: [B, R, R]
        g_ff_log_std / g_fb_log_std: [B, R, R]   (kept diagonal — see below)

    The connectivity matrices remain diagonal-Gaussian: representing a low-rank
    covariance over an [R, R] matrix would require a 4-tensor factor, which is
    not justified at v0.2 scale. Calibration evaluates the per-region heads.
    """

    x0_mean: Tensor
    x0_diag: Tensor
    x0_factor: Tensor
    theta_mean: Tensor
    theta_diag: Tensor
    theta_factor: Tensor
    g_ff_mean: Tensor
    g_ff_log_std: Tensor
    g_fb_mean: Tensor
    g_fb_log_std: Tensor

    def kl_to_standard_normal(self) -> Tensor:
        """Sum KL(q || N(0, I)) across all per-region variables.

        For x0 / theta the per-region covariance is Σ = diag(d^2) + U U^T;
        the matrix determinant lemma gives
            log det Σ = sum(log d^2) + log det(I_r + U^T diag(1/d^2) U)
        and tr(Σ) = sum(d^2) + sum(U^2).

        For g_ff / g_fb the head is diagonal, so the standard
        KL(N(mu, sigma^2) || N(0, 1)) = 0.5*(sigma^2 + mu^2 - 1 - log sigma^2)
        applies elementwise.
        """
        kl = torch.zeros(1, device=self.x0_mean.device)
        for mu, diag, factor in [
            (self.x0_mean, self.x0_diag, self.x0_factor),
            (self.theta_mean, self.theta_diag, self.theta_factor),
        ]:
            d2 = diag.pow(2).clamp(min=1e-8)  # [B, R, n]
            tr_sigma = d2.sum(dim=-1) + factor.pow(2).sum(dim=(-1, -2))  # [B, R]
            mu_sq = mu.pow(2).sum(dim=-1)  # [B, R]
            n = mu.shape[-1]

            # log det term via matrix determinant lemma
            d2_inv = 1.0 / d2  # [B, R, n]
            # M = I_r + U^T diag(d2_inv) U  →  shape [B, R, r, r]
            U = factor  # [B, R, n, r]
            U_scaled = U * d2_inv.unsqueeze(-1)  # [B, R, n, r]
            M = torch.einsum("brni,brnj->brij", U, U_scaled)
            r = M.shape[-1]
            eye_r = torch.eye(r, device=M.device, dtype=M.dtype).expand_as(M)
            M = M + eye_r
            sign, logabsdet_M = torch.linalg.slogdet(M)
            log_det_sigma = d2.log().sum(dim=-1) + logabsdet_M  # [B, R]

            kl_term = 0.5 * (tr_sigma + mu_sq - n - log_det_sigma)
            kl = kl + kl_term.sum()

        for mu, log_std in [
            (self.g_ff_mean, self.g_ff_log_std),
            (self.g_fb_mean, self.g_fb_log_std),
        ]:
            var = (2.0 * log_std).exp()
            kl = kl + (0.5 * (var + mu**2 - 1.0 - 2.0 * log_std)).sum()
        return kl

    def kl_to_prior(self) -> Tensor:
        """KL to the data-matched prior for theta and N(0, I) for the rest.

        Low-rank Sigma_q = D^2 + U U^T against diagonal Sigma_p = diag(sigma_p^2):

            KL = 0.5 * [
                sum_i (d_i^2 + ||U_i||^2) / sigma_p,i^2
                + sum_i (mu_q,i - mu_p,i)^2 / sigma_p,i^2
                - n
                + 2 sum_i log(sigma_p,i)
                - sum_i log(d_i^2)
                - log det(I_r + U^T D^-2 U)
            ]

        For theta the prior is (THETA_PRIOR_MEAN, THETA_PRIOR_LOG_STD). For
        x0 the prior is N(0, I) (zero mean, log_std = 0).
        """
        # Local import to avoid an import cycle at module load time.
        from cmc_inverse.cmc.node_torch import THETA_PRIOR_LOG_STD, THETA_PRIOR_MEAN

        device = self.x0_mean.device
        dtype = self.x0_mean.dtype
        kl = torch.zeros(1, device=device, dtype=dtype)

        # (mean, diag, factor, prior_mu, prior_log_std) for x0 and theta.
        zero_mu_x0 = torch.zeros_like(self.x0_mean)
        zero_ls_x0 = torch.zeros_like(self.x0_mean)
        theta_prior_mu = (
            THETA_PRIOR_MEAN.to(device=device, dtype=dtype).expand_as(self.theta_mean)
        )
        theta_prior_ls = (
            THETA_PRIOR_LOG_STD.to(device=device, dtype=dtype).expand_as(self.theta_mean)
        )

        for mu_q, diag, factor, mu_p, log_sig_p in [
            (self.x0_mean, self.x0_diag, self.x0_factor, zero_mu_x0, zero_ls_x0),
            (self.theta_mean, self.theta_diag, self.theta_factor, theta_prior_mu, theta_prior_ls),
        ]:
            d2 = diag.pow(2).clamp(min=1e-8)                  # [B, R, n]
            sig_p2 = (2.0 * log_sig_p).exp()                  # [B, R, n]
            u_sq = factor.pow(2).sum(dim=-1)                  # [B, R, n]

            tr_term = ((d2 + u_sq) / sig_p2).sum(dim=-1)      # [B, R]
            mahal = (((mu_q - mu_p) ** 2) / sig_p2).sum(dim=-1)
            log_det_p = (2.0 * log_sig_p).sum(dim=-1)

            d2_inv = 1.0 / d2
            U = factor
            U_scaled = U * d2_inv.unsqueeze(-1)
            M = torch.einsum("brni,brnj->brij", U, U_scaled)
            r = M.shape[-1]
            eye_r = torch.eye(r, device=M.device, dtype=M.dtype).expand_as(M)
            M = M + eye_r
            _, logabsdet_M = torch.linalg.slogdet(M)
            log_det_q = d2.log().sum(dim=-1) + logabsdet_M    # [B, R]

            n = mu_q.shape[-1]
            kl_term = 0.5 * (tr_term + mahal - n + log_det_p - log_det_q)
            kl = kl + kl_term.sum()

        # Diagonal connectivity heads keep the N(0, I) prior.
        for mu, log_std in [
            (self.g_ff_mean, self.g_ff_log_std),
            (self.g_fb_mean, self.g_fb_log_std),
        ]:
            var = (2.0 * log_std).exp()
            kl = kl + (0.5 * (var + mu**2 - 1.0 - 2.0 * log_std)).sum()
        return kl

    def marginal_std(self, name: str) -> Tensor:
        """Marginal standard deviation for one variable.

        For the low-rank-covariance variables (x0, theta), returns
            sqrt(diag^2 + sum_r factor[..., r]^2)
        For g_ff / g_fb returns log_std.exp().
        """
        if name == "x0":
            d, f = self.x0_diag, self.x0_factor
        elif name == "theta":
            d, f = self.theta_diag, self.theta_factor
        elif name == "g_ff":
            return self.g_ff_log_std.exp()
        elif name == "g_fb":
            return self.g_fb_log_std.exp()
        else:
            raise ValueError(f"unknown variable {name!r}")
        var = d.pow(2) + f.pow(2).sum(dim=-1)
        return var.sqrt()

    def sample(self, n_samples: int = 1) -> "LowRankCMCPosterior":
        """Draw samples by composing diagonal + low-rank parts.

        For x0 / theta:
            x = mu + diag * eps_d + (U @ eps_r)
        with eps_d ~ N(0, I_n), eps_r ~ N(0, I_r).
        """

        def rsample_lowrank(mean: Tensor, diag: Tensor, factor: Tensor) -> Tensor:
            *prefix, n = mean.shape
            r = factor.shape[-1]
            eps_d = torch.randn(n_samples, *prefix, n, device=mean.device, dtype=mean.dtype)
            eps_r = torch.randn(n_samples, *prefix, r, device=mean.device, dtype=mean.dtype)
            mu = mean.unsqueeze(0)
            diag_term = diag.unsqueeze(0) * eps_d
            # factor: [..., n, r]; eps_r: [S, ..., r]; want [S, ..., n]
            # reshape factor to add S dim and broadcast
            factor_b = factor.unsqueeze(0)  # [1, ..., n, r]
            lowrank_term = (factor_b * eps_r.unsqueeze(-2)).sum(dim=-1)
            return mu + diag_term + lowrank_term

        def rsample_diag(mean: Tensor, log_std: Tensor) -> Tensor:
            eps = torch.randn(n_samples, *mean.shape, device=mean.device, dtype=mean.dtype)
            return mean.unsqueeze(0) + eps * log_std.exp().unsqueeze(0)

        return LowRankCMCPosterior(
            x0_mean=rsample_lowrank(self.x0_mean, self.x0_diag, self.x0_factor),
            x0_diag=self.x0_diag,
            x0_factor=self.x0_factor,
            theta_mean=rsample_lowrank(self.theta_mean, self.theta_diag, self.theta_factor),
            theta_diag=self.theta_diag,
            theta_factor=self.theta_factor,
            g_ff_mean=rsample_diag(self.g_ff_mean, self.g_ff_log_std),
            g_ff_log_std=self.g_ff_log_std,
            g_fb_mean=rsample_diag(self.g_fb_mean, self.g_fb_log_std),
            g_fb_log_std=self.g_fb_log_std,
        )


class LowRankGaussianHead(nn.Module):
    """Low-rank Gaussian posterior head: Σ = D + U U^T over x0 and theta.

    Connectivity (g_ff, g_fb) remains diagonal as documented in
    LowRankCMCPosterior.
    """

    def __init__(self, node_dim: int, g_rank: int = 4, low_rank_r: int = 4) -> None:
        super().__init__()
        self.x0_head = _LowRankRegionHead(node_dim, N_STATE, rank=low_rank_r)
        self.theta_head = _LowRankRegionHead(node_dim, N_PARAMS, rank=low_rank_r)
        self.g_ff_head = _ConnectivityHead(node_dim, rank=g_rank)
        self.g_fb_head = _ConnectivityHead(node_dim, rank=g_rank)

    def forward(self, z: Tensor) -> LowRankCMCPosterior:
        x0_mu, x0_d, x0_f = self.x0_head(z)
        th_mu, th_d, th_f = self.theta_head(z)
        gff_mu, gff_ls = self.g_ff_head(z)
        gfb_mu, gfb_ls = self.g_fb_head(z)
        return LowRankCMCPosterior(
            x0_mean=x0_mu,
            x0_diag=x0_d,
            x0_factor=x0_f,
            theta_mean=th_mu,
            theta_diag=th_d,
            theta_factor=th_f,
            g_ff_mean=gff_mu,
            g_ff_log_std=gff_ls,
            g_fb_mean=gfb_mu,
            g_fb_log_std=gfb_ls,
        )


# ---------------------------------------------------------------------------
# Ensemble posterior (Stage 8)
# ---------------------------------------------------------------------------


@dataclass
class EnsembleCMCPosterior:
    """Empirical mixture of K independently-initialised diagonal Gaussian posteriors.

    Stored as the per-member CMCPosterior list. The empirical mean and quantiles
    are computed across both the within-member Gaussians and the across-member
    samples — that captures both aleatoric (within-member) and epistemic
    (between-member) uncertainty.

    Methods on this dataclass operate on **constrained** target spaces if a
    `transform` callable is provided; otherwise they treat all means as already
    being on the desired scale.
    """

    members: list[CMCPosterior]

    @property
    def num_members(self) -> int:
        return len(self.members)

    def kl_to_prior(self) -> Tensor:
        """Mean KL across ensemble members.

        Treating the ensemble as a uniform mixture, an upper bound on the
        mixture KL is the average of member KLs (Jensen's inequality on log).
        That bound is what we use as the regulariser; it has the right
        gradient-flow shape and avoids the cost of estimating the mixture log
        density at sampled points.

        Each member is a diagonal CMCPosterior, so the per-member KL uses the
        data-matched theta prior automatically (see CMCPosterior.kl_to_prior).
        """
        if not self.members:
            raise RuntimeError("EnsembleCMCPosterior is empty")
        kls = [m.kl_to_prior() for m in self.members]
        return torch.stack(kls).mean()

    def kl_to_standard_normal(self) -> Tensor:
        return self.kl_to_prior()

    def stacked_means(self, name: str) -> Tensor:
        """Stack one variable's mean across members → [K, B, R, ...]."""
        return torch.stack([_get_field(m, name + "_mean") for m in self.members], dim=0)

    def stacked_log_stds(self, name: str) -> Tensor:
        return torch.stack([_get_field(m, name + "_log_std") for m in self.members], dim=0)

    def empirical_mean(self, name: str) -> Tensor:
        """Across-member empirical mean of the variable's posterior mean."""
        return self.stacked_means(name).mean(dim=0)

    def sample(self, n_samples: int = 1) -> Tensor:
        """Concatenate samples drawn from each member into a single tensor.

        Returns a flat sample tensor for the `theta` variable specifically — the
        most common identifiability target. For other variables, sample the
        member directly.
        """
        per = max(1, n_samples // self.num_members)
        all_samples: list[Tensor] = []
        for m in self.members:
            sampled = m.sample(per).theta_mean  # [per, B, R, N_PARAMS]
            all_samples.append(sampled)
        return torch.cat(all_samples, dim=0)


def _get_field(p: CMCPosterior, name: str) -> Tensor:
    if not hasattr(p, name):
        raise AttributeError(f"posterior has no field {name!r}")
    val = getattr(p, name)
    if not isinstance(val, Tensor):
        raise TypeError(f"field {name!r} is not a Tensor")
    return val


class EnsemblePosteriorHead(nn.Module):
    """K-member ensemble of diagonal Gaussian heads with independent initialisation.

    Each member is a fresh GaussianPosteriorHead with a different random seed at
    construction. At inference time we run all K heads on the same node features
    and combine the per-member CMCPosteriors into an EnsembleCMCPosterior.

    Training note: the heads share gradients only through whatever parameters
    sit upstream (encoder, graph, error loop). Ensembles work best when the
    rest of the network is trained from different seeds, but a single shared
    backbone is a common and cheap approximation.
    """

    def __init__(self, node_dim: int, g_rank: int = 4, ensemble_size: int = 4) -> None:
        super().__init__()
        if ensemble_size < 2:
            raise ValueError(f"ensemble_size must be >= 2, got {ensemble_size!r}")
        members: list[GaussianPosteriorHead] = []
        for k in range(ensemble_size):
            torch.manual_seed(1234 + k)  # decorrelated init across members
            members.append(GaussianPosteriorHead(node_dim, g_rank=g_rank))
        self.members = nn.ModuleList(members)

    def forward(self, z: Tensor) -> EnsembleCMCPosterior:
        outs: list[CMCPosterior] = [m(z) for m in self.members]
        return EnsembleCMCPosterior(members=outs)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_posterior_head(
    head_type: str,
    node_dim: int,
    g_rank: int = 4,
    low_rank_r: int = 4,
    ensemble_size: int = 4,
) -> nn.Module:
    """Construct a posterior head from a config string.

    Args:
        head_type: "diagonal" | "low_rank" | "ensemble"
        node_dim, g_rank, low_rank_r, ensemble_size: pass-through.
    """
    if head_type == "diagonal":
        return GaussianPosteriorHead(node_dim, g_rank=g_rank)
    if head_type == "low_rank":
        return LowRankGaussianHead(node_dim, g_rank=g_rank, low_rank_r=low_rank_r)
    if head_type == "ensemble":
        return EnsemblePosteriorHead(node_dim, g_rank=g_rank, ensemble_size=ensemble_size)
    raise ValueError(f"unknown posterior head type: {head_type!r}")
