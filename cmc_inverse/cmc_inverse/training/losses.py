"""Loss functions for training the Stage 4 inverse architecture.

The total loss is a weighted sum of:
    L_recon    — EEG reconstruction MSE (final iteration)
    L_error    — Predictive-coding energy: sum of MSE across all iterations
    L_monotone — Penalise iterations where error increases (robustness)
    L_dyn      — CMC dynamics consistency: inferred trajectory should satisfy ODE
    L_sparse   — L1 sparsity on effective connectivity G_ff, G_fb
    L_anatomy  — Penalise effective connections outside the structural mask
    L_kl       — KL divergence of posterior to standard normal (VAE term)

All weights default to values that make the loss components roughly equal in
magnitude for typical EEG amplitudes (~1 mV) with ~80 regions and ~64 channels.
Adjust via LossWeights.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from cmc_inverse.cmc.node_torch import cmc_derivatives, constrain_params
from cmc_inverse.inverse.model import InferenceOutput
from cmc_inverse.training.frequency_loss import (
    coherence_loss,
    cross_spectral_density_loss,
    spectral_amplitude_loss,
    spectral_band_loss,
    spectral_complex_loss,
)


@dataclass
class LossWeights:
    """Per-term loss coefficients."""

    recon: float = 1.0
    error_energy: float = 0.5  # sum of MSE over all K iterations
    monotone: float = 0.1  # penalise increasing error across iterations
    dynamics: float = 0.01  # CMC ODE consistency
    sparse: float = 1e-3  # L1 on effective connectivity
    anatomy: float = 1.0  # penalise connections outside SC support
    kl: float = 1e-4  # KL divergence (anneal during training)
    spectral: float = 0.0  # broadband FFT magnitude MSE (phase-blind; 0 = disabled)
    spectral_alpha: float = 0.0  # alpha-band magnitude MSE (phase-blind)
    spectral_beta: float = 0.0  # beta-band magnitude MSE (phase-blind)
    # Phase-sensitive terms (required to test the spectral-phase claim).
    spectral_complex: float = 0.0  # real + imag FFT MSE, broadband
    spectral_complex_alpha: float = 0.0  # real + imag FFT MSE, 8-12 Hz
    csd: float = 0.0  # cross-spectral density MSE, broadband
    csd_alpha: float = 0.0  # cross-spectral density MSE, 8-12 Hz
    coherence: float = 0.0  # magnitude-squared coherence MSE, broadband
    coherence_alpha: float = 0.0  # coherence MSE, 8-12 Hz


def _mse(pred: Tensor, target: Tensor) -> Tensor:
    return F.mse_loss(pred, target.to(pred.dtype))


def eeg_recon_loss(y_hat: Tensor, y: Tensor) -> Tensor:
    """MSE between predicted and observed EEG."""
    return _mse(y_hat, y)


def error_energy_loss(y_hats: list[Tensor], y: Tensor) -> Tensor:
    """Sum of EEG MSE across all K error-correction iterations."""
    total = torch.zeros(1, device=y.device)
    for y_hat in y_hats:
        total = total + _mse(y_hat, y)
    return total / max(len(y_hats), 1)


def monotone_loss(y_hats: list[Tensor], y: Tensor) -> Tensor:
    """Penalise iterations where prediction error increases.

    Encourages the loop to monotonically reduce EEG error — analogous to
    requiring free energy to decrease with each predictive-coding step.
    """
    if len(y_hats) < 2:
        return torch.zeros(1, device=y.device)

    errors = [_mse(yh, y) for yh in y_hats]
    penalty = torch.zeros(1, device=y.device)
    for k in range(1, len(errors)):
        penalty = penalty + F.relu(errors[k] - errors[k - 1])
    return penalty / (len(errors) - 1)


def dynamics_consistency_loss(
    trajectory: Tensor,
    params_raw: Tensor,
    g_ff_raw: Tensor,
    g_fb_raw: Tensor,
    sc: Tensor,
    dt: float = 1.0,
) -> Tensor:
    """Penalise trajectory steps that deviate from CMC ODE predictions.

    For each consecutive pair (t, t+1) in the trajectory:
        residual_t = (x[t+1] - x[t]) / dt - f_CMC(x[t], ext[t], params)

    Args:
        trajectory: [B, T, R, 12]
        params_raw: [B, R, N_PARAMS]  unconstrained
        g_ff_raw:   [B, R, R]
        g_fb_raw:   [B, R, R]
        sc:         [R, R]
        dt:         integration step (ms)

    Returns:
        loss: scalar
    """
    from cmc_inverse.cmc.node_torch import _IDX_ED, _IDX_EG, _IDX_ES, N_POPS, sigmoid_cmc

    B, T, R, _ = trajectory.shape
    params = constrain_params(params_raw)
    sc_f = sc.to(params.dtype)
    g_ff = F.softplus(g_ff_raw) * sc_f.unsqueeze(0)
    g_fb = F.softplus(g_fb_raw) * sc_f.unsqueeze(0)

    total = torch.zeros(1, device=trajectory.device)
    n_steps = min(T - 1, 10)  # cap at 10 steps to keep the loss tractable

    for t in range(n_steps):
        state = trajectory[:, t].float()  # [B, R, 12]
        r = sigmoid_cmc(state[:, :, :N_POPS])
        r_es = r[:, :, _IDX_ES]
        r_ed = r[:, :, _IDX_ED]

        ext = torch.zeros(B, R, N_POPS, dtype=state.dtype, device=state.device)
        ff_in = torch.bmm(g_ff.float(), r_es.unsqueeze(2)).squeeze(2)
        fb_in = torch.bmm(g_fb.float(), r_ed.unsqueeze(2)).squeeze(2)
        ext[:, :, _IDX_EG] = ext[:, :, _IDX_EG] + ff_in
        ext[:, :, _IDX_ES] = ext[:, :, _IDX_ES] + fb_in

        dstate_pred = cmc_derivatives(state, ext, params.float())
        dstate_true = (trajectory[:, t + 1].float() - state) / dt
        total = total + F.mse_loss(dstate_pred, dstate_true)

    return total / n_steps


def sparsity_loss(g_ff_raw: Tensor, g_fb_raw: Tensor) -> Tensor:
    """L1 sparsity penalty on effective connectivity (in constrained space)."""
    g_ff = F.softplus(g_ff_raw)
    g_fb = F.softplus(g_fb_raw)
    return g_ff.mean() + g_fb.mean()


def anatomy_loss(g_ff_raw: Tensor, g_fb_raw: Tensor, sc: Tensor) -> Tensor:
    """Penalise effective connections outside the structural connectivity support."""
    absent = (sc == 0.0).float().unsqueeze(0)
    g_ff = F.softplus(g_ff_raw)
    g_fb = F.softplus(g_fb_raw)
    return (absent * g_ff).pow(2).mean() + (absent * g_fb).pow(2).mean()


class InverseLoss(nn.Module):
    """Weighted sum of all inverse-model loss terms.

    Automatically handles missing ground-truth (e.g. params_true=None when
    training on real EEG without known ground truth).

    Parameters
    ----------
    weights:
        LossWeights dataclass controlling each term's coefficient.
    fs:
        Sampling frequency in Hz, used only when spectral loss terms are
        active (LossWeights.spectral_alpha > 0 or spectral_beta > 0).
        Equals 1000 / dt_ms for typical CMC simulations with dt=1 ms.
    """

    def __init__(self, weights: LossWeights | None = None, fs: float = 1000.0) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.fs = fs

    def forward(
        self,
        output: InferenceOutput,
        y: Tensor,
        sc: Tensor,
        trajectory_gt: Tensor | None = None,
        dt: float = 1.0,
    ) -> dict[str, Tensor]:
        """Compute all loss terms and return a dict.

        Args:
            output:         InferenceOutput from InverseModel.forward()
            y:              [B, T, C] observed EEG
            sc:             [R, R] structural connectivity
            trajectory_gt:  [B, T, R, 12] ground-truth trajectory (or None)
            dt:             integration step size (ms)

        Returns:
            losses: dict with keys 'total' and one key per named term
        """
        beliefs = output.final_beliefs
        posterior = output.posterior
        w = self.w

        losses: dict[str, Tensor] = {}

        # EEG reconstruction (final iteration)
        losses["recon"] = eeg_recon_loss(output.y_hats[-1], y)

        # Predictive-coding energy (all iterations)
        losses["error_energy"] = error_energy_loss(output.y_hats, y)

        # Monotone decrease requirement
        losses["monotone"] = monotone_loss(output.y_hats, y)

        # CMC dynamics consistency (uses the trajectory from the final iteration).
        #
        # If the user has asked for a non-zero dynamics weight but provided no
        # ground-truth trajectory, the mechanistic regularizer cannot be
        # computed — silently zeroing it would mean the model is doing
        # pattern-matching while the loss term *appears* to be active. Raise
        # so the misconfiguration is loud.
        if trajectory_gt is not None:
            losses["dynamics"] = dynamics_consistency_loss(
                trajectory_gt,
                beliefs.params_raw,
                beliefs.g_ff_raw,
                beliefs.g_fb_raw,
                sc,
                dt,
            )
        elif w.dynamics > 0.0:
            raise ValueError(
                "trajectory_gt is None but LossWeights.dynamics > 0 "
                f"(={w.dynamics}). Either pass trajectory_gt=<tensor> to "
                "InverseLoss.forward, or set LossWeights(dynamics=0.0) to "
                "disable the mechanistic regularizer explicitly."
            )
        else:
            losses["dynamics"] = torch.zeros(1, device=y.device)

        # Sparsity and anatomy
        losses["sparse"] = sparsity_loss(beliefs.g_ff_raw, beliefs.g_fb_raw)
        losses["anatomy"] = anatomy_loss(beliefs.g_ff_raw, beliefs.g_fb_raw, sc)

        # Spectral losses — active only when weights are non-zero, so existing
        # configs that don't set these weights incur zero compute cost.
        y_hat_final = output.y_hats[-1]
        zero = torch.zeros(1, device=y.device)

        # Phase-blind magnitude losses
        losses["spectral"] = (
            spectral_amplitude_loss(y_hat_final, y) if w.spectral > 0.0 else zero
        )
        losses["spectral_alpha"] = (
            spectral_band_loss(y_hat_final, y, fs=self.fs, band=(8.0, 12.0))
            if w.spectral_alpha > 0.0 else zero
        )
        losses["spectral_beta"] = (
            spectral_band_loss(y_hat_final, y, fs=self.fs, band=(15.0, 30.0))
            if w.spectral_beta > 0.0 else zero
        )

        # Phase-sensitive losses
        losses["spectral_complex"] = (
            spectral_complex_loss(y_hat_final, y) if w.spectral_complex > 0.0 else zero
        )
        losses["spectral_complex_alpha"] = (
            spectral_complex_loss(y_hat_final, y, band=(8.0, 12.0), fs=self.fs)
            if w.spectral_complex_alpha > 0.0 else zero
        )
        losses["csd"] = (
            cross_spectral_density_loss(y_hat_final, y) if w.csd > 0.0 else zero
        )
        losses["csd_alpha"] = (
            cross_spectral_density_loss(y_hat_final, y, band=(8.0, 12.0), fs=self.fs)
            if w.csd_alpha > 0.0 else zero
        )
        losses["coherence"] = (
            coherence_loss(y_hat_final, y) if w.coherence > 0.0 else zero
        )
        losses["coherence_alpha"] = (
            coherence_loss(y_hat_final, y, band=(8.0, 12.0), fs=self.fs)
            if w.coherence_alpha > 0.0 else zero
        )

        # KL divergence to the data-matched prior, averaged per sample so the
        # contribution does not depend on batch size. The posterior method
        # returns the full sum across batch, regions, and latent dims; dividing
        # by B gives a per-sample mean that matches the per-sample
        # interpretation of recon / error_energy / dynamics. After this
        # normalisation, `kl_weight` plays the role of beta in beta-VAE and is
        # independent of batch size and dataset size.
        #
        # See CMCPosterior.kl_to_prior for the prior definition (theta uses
        # per-parameter Gaussian moments matched to the simulator's uniform
        # sampling; x0, g_ff, g_fb retain N(0, I)).
        batch_size = y.shape[0]
        losses["kl"] = posterior.kl_to_prior() / max(batch_size, 1)

        # Weighted total
        losses["total"] = (
            w.recon * losses["recon"]
            + w.error_energy * losses["error_energy"]
            + w.monotone * losses["monotone"]
            + w.dynamics * losses["dynamics"]
            + w.sparse * losses["sparse"]
            + w.anatomy * losses["anatomy"]
            + w.kl * losses["kl"]
            + w.spectral * losses["spectral"]
            + w.spectral_alpha * losses["spectral_alpha"]
            + w.spectral_beta * losses["spectral_beta"]
            + w.spectral_complex * losses["spectral_complex"]
            + w.spectral_complex_alpha * losses["spectral_complex_alpha"]
            + w.csd * losses["csd"]
            + w.csd_alpha * losses["csd_alpha"]
            + w.coherence * losses["coherence"]
            + w.coherence_alpha * losses["coherence_alpha"]
        )

        return losses
