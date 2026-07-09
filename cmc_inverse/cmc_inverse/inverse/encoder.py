"""Causal 1D-conv EEG encoder: [B, T, C] -> [B, T, hidden_dim].

Uses left-padded convolutions so each output token depends only on past and
present inputs — a requirement for causal inference over EEG time series.
GroupNorm (with num_groups=1, equivalent to LayerNorm over channels) follows
each convolution to stabilise training across different EEG amplitudes.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor


class _CausalConvBlock(nn.Module):
    """Causal Conv1d + GroupNorm + GELU residual block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.pad = nn.ConstantPad1d((kernel_size - 1, 0), 0.0)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, bias=True)
        self.norm = nn.GroupNorm(1, out_channels)
        self.act = nn.GELU()
        # Pointwise projection for residual when channel dim changes
        self.proj: nn.Module = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, T]
        residual = self.proj(x)
        out = self.act(self.norm(self.conv(self.pad(x))))
        result: Tensor = out + residual
        return result


class EEGEncoder(nn.Module):
    """Causal temporal encoder mapping EEG to per-timestep feature vectors.

    Architecture: n_layers stacked causal conv blocks, all with the same
    hidden_dim after the first layer. No temporal downsampling so the output
    length matches the input (T_out == T_in).

    Parameters
    ----------
    n_eeg_channels:
        Number of EEG sensor channels (C).
    hidden_dim:
        Feature dimensionality of the output tokens.
    n_layers:
        Number of causal conv blocks.
    kernel_size:
        Receptive field per block. Effective receptive field = n_layers*(kernel_size-1)+1.
    """

    def __init__(
        self,
        n_eeg_channels: int,
        hidden_dim: int = 64,
        n_layers: int = 3,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_ch = n_eeg_channels
        for _ in range(n_layers):
            blocks.append(_CausalConvBlock(in_ch, hidden_dim, kernel_size))
            in_ch = hidden_dim
        self.blocks = nn.ModuleList(blocks)
        self.hidden_dim = hidden_dim

    def forward(self, y: Tensor) -> Tensor:
        """Encode EEG.

        Args:
            y: [B, T, C_eeg]

        Returns:
            z: [B, T, hidden_dim]
        """
        x = y.transpose(1, 2)  # [B, C, T]
        for block in self.blocks:
            x = block(x)  # [B, hidden_dim, T]
        return x.transpose(1, 2)  # [B, T, hidden_dim]
