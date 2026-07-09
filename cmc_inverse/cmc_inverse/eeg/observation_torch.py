"""Differentiable PyTorch EEG forward model for Stage 4.

Mirrors cmc_inverse/eeg/observation.py but operates on batched tensors with autograd
support. The lead-field matrix L is stored as a non-trainable buffer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

_IDX_V_ES: int = 0  # superficial excitatory membrane potential
_IDX_V_ED: int = 4  # deep excitatory membrane potential


class EEGForwardModelTorch(nn.Module):
    """Linear EEG forward model: EEG = L · y + noise.

    Parameters
    ----------
    lead_field:
        (N_channels, N_regions) tensor or array. Stored as a float32 buffer.
    alpha_superficial:
        Mixing weight for v_Es (state index 0). Default 1.0.
    alpha_deep:
        Mixing weight for v_Ed (state index 4). Default 0.0.
    noise_std:
        IID Gaussian sensor noise std. 0 = deterministic.
    """

    def __init__(
        self,
        lead_field: Tensor,
        alpha_superficial: float = 1.0,
        alpha_deep: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__()
        L = torch.as_tensor(lead_field)
        if L.ndim != 2:
            raise ValueError(f"lead_field must be 2-D, got shape {L.shape}")
        # Clone so the buffer owns its storage; otherwise set_lead_field's
        # in-place copy_ would mutate the caller's tensor (e.g. samples[0].lead_field
        # under grouped-batch training, which then breaks the anatomy-consistency
        # assertion in _stack_batch when the loop revisits the same group).
        self.register_buffer("L", L.float().clone())
        self.alpha_superficial = alpha_superficial
        self.alpha_deep = alpha_deep
        self.noise_std = noise_std

    @property
    def n_channels(self) -> int:
        return int(self.L.shape[0])

    @property
    def n_regions(self) -> int:
        return int(self.L.shape[1])

    def source_signal(self, trajectory: Tensor) -> Tensor:
        """Extract source signal y from state trajectory.

        y_r(t) = alpha_s * v_Es(r,t) + alpha_d * v_Ed(r,t)

        Args:
            trajectory: [..., T, R, 12]

        Returns:
            y: [..., T, R]
        """
        v_es = trajectory[..., _IDX_V_ES]  # [..., T, R]
        v_ed = trajectory[..., _IDX_V_ED]  # [..., T, R]
        return self.alpha_superficial * v_es + self.alpha_deep * v_ed

    def observe(self, trajectory: Tensor, add_noise: bool = False) -> Tensor:
        """Apply lead-field projection to produce EEG time series.

        EEG(t) = L · y(t) + ε,  ε ~ N(0, noise_std²·I) if add_noise=True.

        Args:
            trajectory: [B, T, R, 12]
            add_noise:  if True and noise_std > 0, adds IID Gaussian noise

        Returns:
            eeg: [B, T, C]
        """
        y = self.source_signal(trajectory)  # [B, T, R]
        L = self.L.to(y.dtype)
        eeg: Tensor = y @ L.T  # [B, T, C]

        if add_noise and self.noise_std > 0.0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_std

        return eeg

    def backproject(self, eeg: Tensor) -> Tensor:
        """Project sensor-space signal back to region space via L (L^T · eeg).

        Used in the predictive error-correction loop to map EEG prediction
        error into cortical source space.

        Args:
            eeg: [..., T, C]

        Returns:
            source: [..., T, R]  — L^T @ eeg.T for each time step
        """
        L = self.L.to(eeg.dtype)
        out: Tensor = eeg @ L  # [..., T, C] @ [C, R] = [..., T, R]
        return out
