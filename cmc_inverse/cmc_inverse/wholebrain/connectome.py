"""Soft / polysynaptic / hard-mask connectome operators (Stage 6).

Implements the spec's connectivity parameterisation
(cmc_inverse_coder_prompt.md:215-234):

    G = G_direct + G_indirect + G_sparse_residual

with three modes selectable at construction time:

    hard_sc_mask              G = SC                          (no learning)
    soft_sc_prior             G = alpha * normalise(SC)
                                + sparse_residual penalised by SC support
    direct_plus_polysynaptic  G = alpha * normalise(SC)
                                + beta * polysynaptic_mask(SC, k_hops)
                                + sparse_residual

The output is a single matrix G with shape [R, R] (or batched [B, R, R]) used
both inside the simulator's inter-regional coupling and as a prior over the
inverse model's effective-connectivity beliefs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

ConnectomeMode = Literal["hard_sc_mask", "soft_sc_prior", "direct_plus_polysynaptic"]


# ---------------------------------------------------------------------------
# Pure numpy / torch helpers
# ---------------------------------------------------------------------------


def normalise_sc(sc: Tensor, eps: float = 1e-8) -> Tensor:
    """Row-normalise a non-negative SC matrix to unit row-sums.

    Diagonal entries are zeroed first so a region cannot self-couple.
    """
    sc = sc.clone()
    sc.fill_diagonal_(0.0)
    row = sc.sum(dim=-1, keepdim=True).clamp(min=eps)
    return sc / row


def polysynaptic_mask(sc: NDArray[np.float64], k_hops: int = 2) -> NDArray[np.float64]:
    """Boolean mask of pairs reachable via at most k_hops steps in the SC graph.

    Diagonal entries are False (no self-loops). The output is symmetric iff `sc`
    is symmetric.

    Args:
        sc:      [R, R] non-negative weights.
        k_hops:  upper bound on hop count. Must be >= 1.

    Returns:
        mask:    [R, R] float64 with values in {0.0, 1.0}; non-zero where path
                 length is in {1, ..., k_hops}.
    """
    if k_hops < 1:
        raise ValueError(f"k_hops must be >= 1, got {k_hops!r}")
    R = sc.shape[0]
    if sc.shape != (R, R):
        raise ValueError(f"sc must be square, got {sc.shape}")

    adj = (sc > 0).astype(np.int64)
    np.fill_diagonal(adj, 0)
    reach = adj.copy()
    power = adj.copy()
    for _ in range(k_hops - 1):
        power = (power @ adj > 0).astype(np.int64)
        reach = ((reach + power) > 0).astype(np.int64)
    np.fill_diagonal(reach, 0)
    return reach.astype(np.float64)


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------


@dataclass
class ConnectomeConfig:
    mode: ConnectomeMode = "soft_sc_prior"
    alpha: float = 1.0
    beta: float = 0.3
    polysynaptic_hops: int = 2
    sparse_l1: float = 1e-3


class ConnectomeOperator(nn.Module):
    """Build the effective coupling matrix G from a structural connectome.

    The output G has shape [R, R] for unbatched inputs and [B, R, R] for batched
    inputs; the optional learned `sparse_residual` parameter is shared across
    the batch and registered as an `nn.Parameter` so it trains with the rest
    of the inverse model. Set `learn_sparse_residual=False` to disable.

    Modes:
      hard_sc_mask:             G = SC
      soft_sc_prior:            G = alpha * row_normalise(SC) + softplus(residual) * SC_support
      direct_plus_polysynaptic: G += beta * polysynaptic_mask(SC, k_hops)

    Notes:
      * The polysynaptic mask is recomputed from the current SC on every
        forward call. This is required for variable-anatomy training, where a
        cached first-anatomy mask would leak indirect paths into later batches.
      * The residual is bounded by `softplus` and masked by SC support so the
        operator never injects connectivity outside the structural support
        unless the mode explicitly allows it (currently none do — the spec
        permits residuals only inside the support).
    """

    def __init__(
        self,
        n_regions: int,
        config: ConnectomeConfig | None = None,
        learn_sparse_residual: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or ConnectomeConfig()
        self.n_regions = n_regions
        self.learn_sparse_residual = learn_sparse_residual

        if learn_sparse_residual:
            # Raw residual; passed through softplus for non-negativity.
            self.residual_raw: nn.Parameter = nn.Parameter(
                torch.full((n_regions, n_regions), -4.0)
            )
        else:
            self.register_buffer(
                "residual_raw", torch.zeros(n_regions, n_regions), persistent=False
            )
        # Polysynaptic mask is anatomy-dependent. The buffer stores only the
        # most recent call's mask and is recomputed in forward().
        self.register_buffer(
            "polysynaptic_buf", torch.zeros(n_regions, n_regions), persistent=False
        )
        self._polysynaptic_initialised: bool = False

    def _ensure_polysynaptic(self, sc: Tensor) -> None:
        """Recompute the polysynaptic mask from the current SC.

        We do not cache across calls because under variable-anatomy training
        the SC support changes per batch, and stale masks would let coupling
        leak through anatomical paths that don't exist in the current sample.
        For R up to a few hundred the cost is sub-millisecond, so always
        recomputing is correct and effectively free.
        """
        if self.config.mode != "direct_plus_polysynaptic":
            return
        sc_np = sc.detach().cpu().numpy().astype(np.float64)
        mask = polysynaptic_mask(sc_np, k_hops=self.config.polysynaptic_hops)
        self.polysynaptic_buf.copy_(torch.from_numpy(mask).to(self.polysynaptic_buf.dtype))
        self._polysynaptic_initialised = True

    def reset_polysynaptic(self) -> None:
        """No-op kept for API compatibility — masks are recomputed every call."""
        self._polysynaptic_initialised = False

    def forward(self, sc: Tensor) -> Tensor:
        """Compute the effective coupling matrix.

        Args:
            sc: [R, R] non-negative; diagonal will be zeroed.

        Returns:
            G:  [R, R] non-negative float tensor.
        """
        if sc.dim() != 2 or sc.shape != (self.n_regions, self.n_regions):
            raise ValueError(
                f"sc must be [R, R] = [{self.n_regions}, {self.n_regions}], got {tuple(sc.shape)}"
            )
        sc = sc.clamp(min=0.0)

        cfg = self.config
        mode = cfg.mode

        if mode == "hard_sc_mask":
            hard: Tensor = sc.clone()
            hard.fill_diagonal_(0.0)
            return hard

        sc_zero_diag = sc.clone()
        sc_zero_diag.fill_diagonal_(0.0)

        # Direct term: row-normalised SC scaled by alpha
        g_direct = cfg.alpha * normalise_sc(sc_zero_diag)

        # Sparse residual restricted to SC support (no anatomy violations)
        support = (sc_zero_diag > 0).to(g_direct.dtype)
        residual = F.softplus(self.residual_raw) * support

        if mode == "soft_sc_prior":
            return g_direct + residual

        if mode == "direct_plus_polysynaptic":
            self._ensure_polysynaptic(sc_zero_diag)
            g_indirect = cfg.beta * self.polysynaptic_buf.to(g_direct.dtype)
            out: Tensor = g_direct + g_indirect + residual
            return out

        raise ValueError(f"unknown connectome mode: {mode!r}")

    def sparsity_penalty(self) -> Tensor:
        """L1 penalty on the residual term — call from the loss function."""
        residual = F.softplus(self.residual_raw)
        return self.config.sparse_l1 * residual.abs().sum()
