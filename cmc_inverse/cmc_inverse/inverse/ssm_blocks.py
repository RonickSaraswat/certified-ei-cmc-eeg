"""Lightweight diagonal selective state-space block (Stage 6).

A self-contained SSM that operates on the [B, T, R, d] token stream emitted by
the graph block. Each (batch, region, channel) trajectory is filtered with a
diagonal recurrence whose B and C projections are token-dependent — the
"selective" part of selective state-space modelling.

This is intentionally not a Mamba binding: that requires `mamba_ssm` /
`triton` / `causal_conv1d`, which are GPU-only and out of scope for v0.2.
The diagonal SSM here captures the temporal-mixing benefits the spec wants
without the deployment risk; swap in Mamba in v0.3 once gradient stability
is validated.

Recurrence (state_dim == d_model; one state per output channel):
    A      = -softplus(A_logit) ∈ R^d           (negative → stable contraction)
    delta  = softplus(linear(x))                [B, T, R, d]
    A_bar  = exp(delta * A)                     [B, T, R, d]
    B_t    = linear_b(x)                        [B, T, R, d]
    C_t    = linear_c(x)                        [B, T, R, d]
    s_t    = A_bar * s_{t-1} + delta * B_t * x_t
    y_t    = C_t * s_t + D * x_t                [B, T, R, d]   D ∈ R^d skip-gain

Per-region temporal mixing only — cross-region mixing remains the graph
block's job (cmc_inverse_coder_prompt.md:401-405).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DiagonalSSMBlock(nn.Module):
    """Diagonal selective state-space layer with token-dependent B, C, and delta.

    Parameters
    ----------
    d_model:    input/output channel dim per region. State dim = d_model.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

        # A in (-inf, 0) via -softplus; A_logit > 0 ⇒ A ≈ -log(2) initially.
        self.A_logit: nn.Parameter = nn.Parameter(torch.full((d_model,), 0.5))
        # Token-dependent timestep, B and C projections
        self.delta_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        # Skip-gain D (per channel)
        self.D: nn.Parameter = nn.Parameter(torch.zeros(d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply selective SSM over time, per-region.

        Args:
            x: [B, T, R, d_model]

        Returns:
            y: [B, T, R, d_model]
        """
        if x.dim() != 4:
            raise ValueError(f"expected x: [B, T, R, d], got shape {tuple(x.shape)}")
        B, T, R, D = x.shape
        if D != self.d_model:
            raise ValueError(f"x last dim {D} != d_model {self.d_model}")

        delta = F.softplus(self.delta_proj(x))  # [B, T, R, d]
        Bt = self.b_proj(x)
        Ct = self.c_proj(x)
        A = -F.softplus(self.A_logit)  # [d], <= 0
        A_bar = torch.exp(delta * A)  # [B, T, R, d]

        s = torch.zeros(B, R, self.d_model, dtype=x.dtype, device=x.device)
        ys: list[Tensor] = []
        for t in range(T):
            s = A_bar[:, t] * s + delta[:, t] * Bt[:, t] * x[:, t]
            ys.append(Ct[:, t] * s)
        y_state = torch.stack(ys, dim=1)  # [B, T, R, d]

        out: Tensor = self.norm(y_state + self.D * x)
        return out
