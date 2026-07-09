"""Spectral loss terms for frequency-resolved CMC inverse modelling.

Provides four loss families, ordered by what they actually constrain:

    spectral_amplitude_loss      magnitude only — phase-blind
    spectral_band_loss           band-restricted magnitude only — phase-blind
    spectral_complex_loss        real + imag of FFT — phase-sensitive
    cross_spectral_density_loss  CSD across channel pairs — captures
                                  cross-regional phase relationships

The phase-blind variants are kept for backward compatibility and ablation
controls. The plan's central scientific claim — that conduction delays
contribute spectral phase information that improves FF/FB identifiability —
requires the phase-sensitive variants. A model trained only on magnitude
losses can match the EEG power spectrum while getting the inter-regional
phase relationships completely wrong, which means it would learn arbitrary
connectivity values that happen to reproduce amplitude.

All loss functions operate on [B, T, C] EEG tensors and are differentiable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "spectral_amplitude_loss",
    "spectral_band_loss",
    "spectral_complex_loss",
    "cross_spectral_density_loss",
    "coherence_loss",
]


# ---------------------------------------------------------------------------
# Magnitude-only (phase-blind)
# ---------------------------------------------------------------------------


def spectral_amplitude_loss(y_pred: Tensor, y_true: Tensor) -> Tensor:
    """Broadband FFT magnitude MSE between predicted and observed EEG.

    Args:
        y_pred: [B, T, C] predicted EEG
        y_true: [B, T, C] observed EEG

    Returns:
        scalar mean over batch, frequency, channel of (|FFT_p| - |FFT_t|)^2.
    """
    mag_pred = torch.fft.rfft(y_pred, dim=1).abs()
    mag_true = torch.fft.rfft(y_true, dim=1).abs().to(mag_pred.dtype)
    return F.mse_loss(mag_pred, mag_true)


def spectral_band_loss(
    y_pred: Tensor,
    y_true: Tensor,
    fs: float,
    band: tuple[float, float],
) -> Tensor:
    """Band-restricted FFT magnitude MSE."""
    T = y_pred.shape[1]
    freqs = torch.fft.rfftfreq(T, d=1.0 / fs)
    mask = (freqs >= band[0]) & (freqs <= band[1])

    if not mask.any():
        return torch.zeros(1, device=y_pred.device, dtype=y_pred.dtype)

    mag_pred = torch.fft.rfft(y_pred, dim=1)[:, mask, :].abs()
    mag_true = torch.fft.rfft(y_true, dim=1)[:, mask, :].abs().to(mag_pred.dtype)
    return F.mse_loss(mag_pred, mag_true)


# ---------------------------------------------------------------------------
# Phase-sensitive: complex FFT
# ---------------------------------------------------------------------------


def spectral_complex_loss(
    y_pred: Tensor,
    y_true: Tensor,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
) -> Tensor:
    """Real + imag MSE on the FFT — captures both magnitude and phase.

    Equivalent to MSE on the time-domain signal via Parseval, but here we can
    restrict to a band of interest to emphasise oscillatory regimes where
    delays produce the largest phase mismatches.

    Args:
        y_pred: [B, T, C] predicted EEG
        y_true: [B, T, C] observed EEG
        band:   optional (low_hz, high_hz). If provided, fs must also be given.
        fs:     sampling frequency in Hz; required when band is given.

    Returns:
        scalar MSE over real and imaginary parts within the (optional) band.
    """
    Y_pred = torch.fft.rfft(y_pred, dim=1)
    Y_true = torch.fft.rfft(y_true, dim=1).to(Y_pred.dtype)

    if band is not None:
        if fs is None:
            raise ValueError("fs must be provided when band is given")
        T = y_pred.shape[1]
        freqs = torch.fft.rfftfreq(T, d=1.0 / fs)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not mask.any():
            return torch.zeros(1, device=y_pred.device, dtype=y_pred.real.dtype)
        Y_pred = Y_pred[:, mask, :]
        Y_true = Y_true[:, mask, :]

    real_mse = F.mse_loss(Y_pred.real, Y_true.real)
    imag_mse = F.mse_loss(Y_pred.imag, Y_true.imag)
    return real_mse + imag_mse


# ---------------------------------------------------------------------------
# Phase-sensitive: cross-spectral density (channel-pair phase relationships)
# ---------------------------------------------------------------------------


def _csd(y: Tensor) -> Tensor:
    """Cross-spectral density [B, F, C, C] from time-domain [B, T, C].

    CSD[b, f, c1, c2] = Y[b, f, c1] * conj(Y[b, f, c2]).
    The magnitude encodes amplitude coupling; the phase encodes phase lag.
    """
    Y = torch.fft.rfft(y, dim=1)  # [B, F, C] complex
    return Y.unsqueeze(3) * Y.unsqueeze(2).conj()  # [B, F, C, C]


def cross_spectral_density_loss(
    y_pred: Tensor,
    y_true: Tensor,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
) -> Tensor:
    """MSE on real + imag parts of the cross-spectral density.

    The CSD is Hermitian, so we compute the loss over the upper triangle only
    (diagonal = auto-spectra, off-diagonal = cross-spectra carrying phase
    relationships).

    Args:
        y_pred, y_true: [B, T, C]
        band: optional (low_hz, high_hz)
        fs:   sampling frequency in Hz, required if band is given

    Returns:
        scalar MSE.
    """
    Cp = _csd(y_pred)
    Ct = _csd(y_true).to(Cp.dtype)

    if band is not None:
        if fs is None:
            raise ValueError("fs must be provided when band is given")
        T = y_pred.shape[1]
        freqs = torch.fft.rfftfreq(T, d=1.0 / fs)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not mask.any():
            return torch.zeros(1, device=y_pred.device, dtype=y_pred.real.dtype)
        Cp = Cp[:, mask, :, :]
        Ct = Ct[:, mask, :, :]

    C = Cp.shape[-1]
    iu = torch.triu_indices(C, C, offset=0, device=Cp.device)
    Cp_flat = Cp[..., iu[0], iu[1]]  # [B, F_band, n_pairs] complex
    Ct_flat = Ct[..., iu[0], iu[1]]
    return F.mse_loss(Cp_flat.real, Ct_flat.real) + F.mse_loss(Cp_flat.imag, Ct_flat.imag)


def coherence_loss(
    y_pred: Tensor,
    y_true: Tensor,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """MSE on the complex magnitude-squared coherence (cross-channel).

    Coherence between channels c1, c2 at frequency f is
        coh[f, c1, c2] = |CSD[f, c1, c2]|^2 / (PSD[f, c1] * PSD[f, c2])
    A normalised, [0, 1]-bounded measure of phase consistency across the batch
    dimension. We compute per-sample and average — useful when phase coupling
    matters but absolute amplitudes do not.

    Args:
        y_pred, y_true: [B, T, C]
        band: optional (low_hz, high_hz)
        fs:   sampling frequency in Hz, required if band is given
        eps:  numerical floor on PSDs

    Returns:
        scalar MSE on the coherence tensor.
    """
    Cp = _csd(y_pred)        # [B, F, C, C]
    Ct = _csd(y_true).to(Cp.dtype)

    if band is not None:
        if fs is None:
            raise ValueError("fs must be provided when band is given")
        T = y_pred.shape[1]
        freqs = torch.fft.rfftfreq(T, d=1.0 / fs)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not mask.any():
            return torch.zeros(1, device=y_pred.device, dtype=y_pred.real.dtype)
        Cp = Cp[:, mask, :, :]
        Ct = Ct[:, mask, :, :]

    # PSDs along the diagonal
    psd_p = Cp.diagonal(dim1=-2, dim2=-1).real.clamp(min=eps)  # [B, F, C]
    psd_t = Ct.diagonal(dim1=-2, dim2=-1).real.clamp(min=eps)
    denom_p = (psd_p.unsqueeze(3) * psd_p.unsqueeze(2)).clamp(min=eps)  # [B, F, C, C]
    denom_t = (psd_t.unsqueeze(3) * psd_t.unsqueeze(2)).clamp(min=eps)
    coh_p = Cp.abs().pow(2) / denom_p
    coh_t = Ct.abs().pow(2) / denom_t

    return F.mse_loss(coh_p, coh_t)
