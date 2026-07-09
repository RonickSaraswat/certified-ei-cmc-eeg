"""Differentiable conduction-delay support for the PyTorch CMC simulator.

Implements fractional-delay linear interpolation over a Python-list history
buffer. Because PyTorch tracks computation graphs through list indexing, all
gradients flow back through the interpolation weights — including the gradient
with respect to conduction velocity (v_cond), which determines the fractional
delay magnitudes.

Design contract
---------------
* `FractionalDelayBuffer` is NOT an nn.Module — it is a per-forward-pass
  stateful accumulator. Create a new instance at the start of each simulation.
* The history is a Python list of [B, R, P] tensors (one per Euler step).
  Memory cost: n_steps × B × R × P × 4 bytes. At n_steps=500, B=32, R=8,
  P=6 this is ~3 MB — negligible.
* `compute_tau` maps physical distances and a learnable conduction velocity
  to fractional delay steps. Gradient flows through v_cond via the frac term.
* `DelayedCMCSimulator` is a drop-in replacement for `CMCSimulator` that
  accepts an optional `distances` tensor and `v_cond` parameter.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from cmc_inverse.cmc.node_torch import (
    N_POPS,
    N_STATE,
    N_PARAMS,
    _IDX_ES,
    _IDX_ED,
    _IDX_EG,
    cmc_derivatives,
    sigmoid_cmc,
)

__all__ = [
    "FractionalDelayBuffer",
    "compute_tau",
    "DelayedCMCSimulator",
]

# ---------------------------------------------------------------------------
# Fractional delay buffer
# ---------------------------------------------------------------------------


class FractionalDelayBuffer:
    """Linear-interpolation delay buffer over a list-of-tensors history.

    Args:
        max_delay: maximum integer delay in steps. Must be >= 1.
    """

    def __init__(self, max_delay: int) -> None:
        if max_delay < 1:
            raise ValueError(f"max_delay must be >= 1, got {max_delay}")
        self.max_delay = max_delay
        self.history: list[Tensor] = []  # each entry: [B, R, P]

    def push(self, r: Tensor) -> None:
        """Append current firing rates. Call once per Euler step."""
        self.history.append(r)

    def read_delayed(self, tau: Tensor) -> Tensor:
        """Return linearly-interpolated delayed firing rates.

        Vectorised: stacks only the last ``max_delay + 2`` history entries and
        uses advanced indexing to gather per-(target, source) interpolation
        values in one shot. Replaces the previous Python double loop that
        cost ~13 s/batch in the headline training config (R=8, n_steps=500,
        B=32). Gradient flows through ``frac`` to ``tau`` to ``v_cond``;
        indices are detached as expected.

        Args:
            tau: [R, R] fractional delay in steps (float, requires_grad OK).
                 tau[target, source] is the delay from source to target.

        Returns:
            r_delayed: [B, R, R, P]
                r_delayed[:, target, source, :] = r(t - tau[target, source])
                evaluated via linear interpolation over the history list.
        """
        t = len(self.history) - 1  # current time index (0-based)
        if t < 0:
            raise RuntimeError("FractionalDelayBuffer.push() must be called before read_delayed()")

        R = tau.shape[0]
        device = self.history[0].device

        # Clamp delays so we never look past the history we have.
        tau_clamped = tau.clamp(min=0.0, max=float(min(t, self.max_delay)))
        floor_tau = tau_clamped.long()          # [R, R]
        frac = tau_clamped - floor_tau.float()  # [R, R] in [0, 1), grad-able

        # We only ever read entries at depth 0..max_delay+1 from the current step.
        # Stacking only the recent slice keeps each read at O(max_delay * B * R * P)
        # instead of O(t * B * R * P).
        n_keep = min(self.max_delay + 2, t + 1)
        recent = self.history[t + 1 - n_keep:]              # length n_keep
        H = torch.stack(recent, dim=0)                       # [n_keep, B, R, P]

        # Map absolute depth d to local index n_keep - 1 - d (most recent = n_keep-1).
        lo_local = (n_keep - 1 - floor_tau).clamp(min=0, max=n_keep - 1)  # [R, R]
        hi_local = (n_keep - 2 - floor_tau).clamp(min=0, max=n_keep - 1)  # [R, R]

        # src_idx[tgt, src] = src — picks the source region from H's region dim.
        src_idx = torch.arange(R, device=device).view(1, R).expand(R, R)  # [R, R]

        # Advanced indexing on non-adjacent dims (0 and 2) → broadcast dims go first.
        # H[lo_local, :, src_idx, :] yields [R, R, B, P].
        r_lo = H[lo_local, :, src_idx, :]   # [R, R, B, P]
        r_hi = H[hi_local, :, src_idx, :]   # [R, R, B, P]

        # Move batch dim to front, then linear-interpolate.
        r_lo = r_lo.permute(2, 0, 1, 3)     # [B, R, R, P]
        r_hi = r_hi.permute(2, 0, 1, 3)

        one_minus_f = (1.0 - frac).view(1, R, R, 1)
        f_b = frac.view(1, R, R, 1)
        return one_minus_f * r_lo + f_b * r_hi  # [B, R, R, P]


# ---------------------------------------------------------------------------
# Tau computation
# ---------------------------------------------------------------------------


def compute_tau(distances: Tensor, v_cond: Tensor, dt: float) -> Tensor:
    """Compute fractional delay steps from physical distances and conduction velocity.

    Args:
        distances: [R, R] non-negative tract lengths in mm. Diagonal should be 0.
        v_cond:    scalar (or [1]) learnable conduction velocity in mm/ms.
        dt:        integration step size in ms.

    Returns:
        tau: [R, R] float, fractional delay in integration steps.
             Gradient flows through v_cond.
    """
    return distances / (v_cond.abs().clamp(min=1e-3) * dt)


# ---------------------------------------------------------------------------
# Delayed CMC simulator
# ---------------------------------------------------------------------------


class DelayedCMCSimulator(nn.Module):
    """Euler CMC integrator with optional differentiable conduction delays.

    When `distances` is provided in the forward call, firing-rate inputs are
    linearly interpolated from a history buffer at the appropriate delay for
    each (target, source) pair. The conduction velocity `v_cond` is a learnable
    scalar parameter — its gradient is computed through the fractional part of
    the delay.

    When `distances` is None, the simulator behaves identically to the original
    `CMCSimulator` (zero-order-hold, no delays).

    Args:
        dt:            Euler integration step in ms.
        v_cond_init:   Initial conduction velocity in mm/ms (default 10.0).
    """

    def __init__(self, dt: float = 1.0, v_cond_init: float = 10.0) -> None:
        super().__init__()
        self.dt = dt
        self.v_cond = nn.Parameter(torch.tensor(v_cond_init, dtype=torch.float32))

    def forward(
        self,
        x0: Tensor,
        params: Tensor,
        g_ff: Tensor,
        g_fb: Tensor,
        n_steps: int,
        distances: Tensor | None = None,
        cortical_masks: Tensor | None = None,
    ) -> Tensor:
        """Euler-integrate with optional fractional conduction delays.

        Args:
            x0:            [B, R, 12]         initial state
            params:        [B, R, N_PARAMS]   constrained CMC parameters
            g_ff:          [B, R, R]          feedforward effective coupling
            g_fb:          [B, R, R]          feedback effective coupling
            n_steps:       number of Euler steps
            distances:     [R, R] tract lengths in mm, or None for no delays
            cortical_masks:[R, 6] or [B, R, 6], or None

        Returns:
            trajectory: [B, n_steps+1, R, 12]
        """
        B, R, _ = x0.shape
        dtype, device = x0.dtype, x0.device

        if cortical_masks is not None and cortical_masks.dim() == 2:
            masks: Tensor | None = cortical_masks.unsqueeze(0).expand(B, -1, -1)
        else:
            masks = cortical_masks

        # Pre-compute fractional delays if distances are provided.
        tau: Tensor | None = None
        buf: FractionalDelayBuffer | None = None
        max_delay_steps = 1
        if distances is not None:
            tau = compute_tau(
                distances.to(device=device, dtype=torch.float32),
                self.v_cond,
                self.dt,
            )
            max_delay_steps = max(1, int(tau.detach().max().item()) + 2)
            buf = FractionalDelayBuffer(max_delay=max_delay_steps)

        steps = [x0]
        state = x0

        for _ in range(n_steps):
            r = sigmoid_cmc(state[:, :, :N_POPS])  # [B, R, 6]

            if buf is not None and tau is not None:
                # Push BEFORE reading so step 0 uses history[0] (instantaneous).
                buf.push(r)
                r_delayed = buf.read_delayed(tau)  # [B, R, R, 6]
                r_es_delayed = r_delayed[..., _IDX_ES]  # [B, R, R]
                r_ed_delayed = r_delayed[..., _IDX_ED]  # [B, R, R]

                ext = torch.zeros(B, R, N_POPS, dtype=dtype, device=device)
                # FF: sum over source dimension (dim=2)
                ext[:, :, _IDX_EG] += (g_ff * r_es_delayed).sum(dim=2)
                ext[:, :, _IDX_ES] += (g_fb * r_ed_delayed).sum(dim=2)
            else:
                r_es = r[:, :, _IDX_ES]  # [B, R]
                r_ed = r[:, :, _IDX_ED]

                ext = torch.zeros(B, R, N_POPS, dtype=dtype, device=device)
                ext[:, :, _IDX_EG] += torch.bmm(g_ff, r_es.unsqueeze(2)).squeeze(2)
                ext[:, :, _IDX_ES] += torch.bmm(g_fb, r_ed.unsqueeze(2)).squeeze(2)

            state = state + self.dt * cmc_derivatives(state, ext, params, cortical_mask=masks)
            state = state.clamp(-500.0, 500.0)
            steps.append(state)

        return torch.stack(steps, dim=1)  # [B, n_steps+1, R, 12]
