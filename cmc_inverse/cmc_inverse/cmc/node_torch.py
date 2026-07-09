"""Differentiable PyTorch CMC dynamics for the Stage 4 inverse architecture.

Re-implements cmc_inverse/cmc/node.py as batched autograd-compatible tensors so that
gradients flow through the simulation — required for the predictive
error-correction loop and end-to-end training.

Design contract:
- CMC parameters are passed as tensors (not nn.Parameters) so the inference
  network treats them as latent variables and differentiates through them.
- `cmc_derivatives` is a pure function; the simulation loop lives in
  `CMCSimulator.forward`.
- Parameters are packed into a flat vector of length N_PARAMS = 13:
      [tau_e, tau_i, H_e, H_i, g0..g8]
  matching the gain indexing in cmc.py _default_gains().
- `constrain_params` maps unconstrained network outputs to positive values
  via softplus + floor, keeping the physics stable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Population indices — must match cmc_inverse/cmc/node.py
_IDX_ES: int = 0
_IDX_IS: int = 1
_IDX_EG: int = 2
_IDX_IG: int = 3
_IDX_ED: int = 4
_IDX_ID: int = 5

N_POPS: int = 6
N_STATE: int = 12  # v (6) + u (6)
N_PARAMS: int = 13  # tau_e, tau_i, H_e, H_i, g0..g8

# Parameter indices inside the N_PARAMS vector
_P_TAU_E: int = 0
_P_TAU_I: int = 1
_P_H_E: int = 2
_P_H_I: int = 3
_P_GAINS: slice = slice(4, 13)  # 9 gains

# Sigmoid constants — match populations.py
_R_MAX: float = 5e-3
_RHO: float = 0.56
_V0: float = 6.0

# Default values in constrained (positive) space, matching cmc.py defaults
DEFAULT_PARAMS: list[float] = [
    4.0,  # tau_e  (ms)
    16.0,  # tau_i  (ms)
    4.0,  # H_e    (mV)
    32.0,  # H_i    (mV)
    33.75,  # g0: I_s → E_s (inhibitory sign applied inside _build_W)
    128.0,  # g1: E_g → E_s
    128.0,  # g2: E_d → E_s
    33.75,  # g3: E_s → I_s
    33.75,  # g4: I_g → E_g
    33.75,  # g5: E_g → I_g
    128.0,  # g6: E_s → E_d
    33.75,  # g7: I_d → E_d
    33.75,  # g8: E_d → I_d
]


# Physical bounds (low, high) per CMC parameter. Each row is one parameter in
# the canonical order: tau_e, tau_i, H_e, H_i, then 9 gains g0..g8.
#
# Bounds are chosen wider than the simulator's sampling distribution so that
# the inverse model can represent values slightly outside the training range
# without saturating. Under a unit-Gaussian prior on the unconstrained vector,
# raw ~ 0 decodes to the midpoint of each parameter's range — so the encoder
# does not need to produce large unconstrained values (and incur a quadratic
# KL penalty) to reach physical values like H_i = 32.
PARAM_BOUNDS: list[tuple[float, float]] = [
    (2.0, 8.0),    # tau_e   — simulator samples [3, 6]
    (8.0, 30.0),    # tau_i   — simulator samples [12, 20]
    (2.0, 8.0),    # H_e     — simulator samples [3, 6]
    (15.0, 60.0),   # H_i     — simulator samples [24, 40]
    (5.0, 100.0),   # g0  I_s -> E_s   (default 33.75)
    (50.0, 250.0),  # g1  E_g -> E_s   (default 128)
    (50.0, 250.0),  # g2  E_d -> E_s   (default 128)
    (5.0, 100.0),   # g3  E_s -> I_s
    (5.0, 100.0),   # g4  I_g -> E_g
    (5.0, 100.0),   # g5  E_g -> I_g
    (50.0, 250.0),  # g6  E_s -> E_d   (default 128)
    (5.0, 100.0),   # g7  I_d -> E_d
    (5.0, 100.0),   # g8  E_d -> I_d
]

_PARAM_LOW = torch.tensor([lo for lo, _ in PARAM_BOUNDS], dtype=torch.float32)
_PARAM_HIGH = torch.tensor([hi for _, hi in PARAM_BOUNDS], dtype=torch.float32)
_PARAM_RANGE = _PARAM_HIGH - _PARAM_LOW


# Simulator sampling ranges in physical space, in the same canonical order as
# PARAM_BOUNDS. tau_e, tau_i, H_e, H_i are drawn uniformly inside these
# intervals by training.simulate. Gains g0..g8 are currently held at their
# canonical default values (no variation across samples), so a near-delta
# prior is appropriate for them.
PARAM_SAMPLING: list[tuple[float, float]] = [
    (3.0, 6.0),    # tau_e
    (12.0, 20.0),  # tau_i
    (3.0, 6.0),    # H_e
    (24.0, 40.0),  # H_i
    (33.75, 33.75),  # g0
    (128.0, 128.0),  # g1
    (128.0, 128.0),  # g2
    (33.75, 33.75),  # g3
    (33.75, 33.75),  # g4
    (33.75, 33.75),  # g5
    (128.0, 128.0),  # g6
    (33.75, 33.75),  # g7
    (33.75, 33.75),  # g8
]


def _raw_prior_moments(
    n_grid: int = 4096, std_floor: float = 0.05
) -> tuple[Tensor, Tensor]:
    """Per-parameter mean and std of the raw (pre-sigmoid-affine) distribution
    implied by uniform sampling in physical space.

    For each parameter we evaluate the inverse transform on a dense grid of
    physical values inside the sampling interval and take empirical moments.
    Returns tensors of shape [N_PARAMS]. Std is floored so degenerate fixed
    parameters (lo == hi) give a tight but non-zero Gaussian prior.
    """
    lo = torch.tensor([s[0] for s in PARAM_SAMPLING], dtype=torch.float32)
    hi = torch.tensor([s[1] for s in PARAM_SAMPLING], dtype=torch.float32)
    grid = torch.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    samples = lo[:, None] + (hi - lo)[:, None] * grid[None, :]
    u = ((samples - _PARAM_LOW[:, None]) / _PARAM_RANGE[:, None]).clamp(1e-4, 1 - 1e-4)
    raw = torch.log(u / (1 - u))
    mean = raw.mean(dim=1)
    std = raw.std(dim=1, unbiased=False).clamp_min(std_floor)
    return mean, std


# Moments of the data-matched prior on the unconstrained CMC parameter vector.
# These are precomputed at import time so the KL term can use closed-form
# Gaussian-to-Gaussian divergence without re-running the integration.
THETA_PRIOR_MEAN, THETA_PRIOR_STD = _raw_prior_moments()
THETA_PRIOR_LOG_STD = THETA_PRIOR_STD.log()


def constrain_params(params_raw: Tensor) -> Tensor:
    """Map unconstrained network output to physical CMC parameters.

    Per-parameter sigmoid-affine:  constrained = low + (high - low) * sigmoid(raw).

    Each of the 13 parameters has its own (low, high) bound from PARAM_BOUNDS,
    matched to the simulator's physical units. With raw ~ 0, the output is the
    midpoint of the parameter's range — which means a unit-Gaussian prior on
    the unconstrained vector places its mass over the entire physical range.
    """
    low = _PARAM_LOW.to(dtype=params_raw.dtype, device=params_raw.device)
    rng = _PARAM_RANGE.to(dtype=params_raw.dtype, device=params_raw.device)
    return low + rng * torch.sigmoid(params_raw)


def default_params_raw(dtype: torch.dtype = torch.float32) -> Tensor:
    """Return the unconstrained vector that decodes to DEFAULT_PARAMS.

    Inverse of  constrained = low + range * sigmoid(raw)  is the logit:
        raw = log(u / (1 - u)),  u = (constrained - low) / range
    """
    p = torch.tensor(DEFAULT_PARAMS, dtype=dtype)
    low = _PARAM_LOW.to(dtype=dtype)
    rng = _PARAM_RANGE.to(dtype=dtype)
    u = ((p - low) / rng).clamp(1e-4, 1 - 1e-4)
    return torch.log(u / (1 - u))


def sigmoid_cmc(v: Tensor) -> Tensor:
    """CMC firing-rate sigmoid S(v) = r_max / (1 + exp(-rho*(v - v0)))."""
    out: Tensor = _R_MAX / (1.0 + torch.exp(-_RHO * (v - _V0)))
    return out


def _build_W(gains: Tensor) -> Tensor:
    """Construct per-region weight matrix W from gains.

    Args:
        gains: [..., 9] non-negative gain scalars

    Returns:
        W: [..., 6, 6]  row=target, col=source; inhibitory edges are negated here
    """
    batch = gains.shape[:-1]
    W = torch.zeros(*batch, 6, 6, dtype=gains.dtype, device=gains.device)
    W[..., 0, 1] = -gains[..., 0]  # I_s → E_s  (inhibitory)
    W[..., 0, 2] = gains[..., 1]  # E_g → E_s
    W[..., 0, 4] = gains[..., 2]  # E_d → E_s
    W[..., 1, 0] = gains[..., 3]  # E_s → I_s
    W[..., 2, 3] = -gains[..., 4]  # I_g → E_g  (inhibitory)
    W[..., 3, 2] = gains[..., 5]  # E_g → I_g
    W[..., 4, 0] = gains[..., 6]  # E_s → E_d
    W[..., 4, 5] = -gains[..., 7]  # I_d → E_d  (inhibitory)
    W[..., 5, 4] = gains[..., 8]  # E_d → I_d
    return W


def cmc_derivatives(
    state: Tensor,
    ext_input: Tensor,
    params: Tensor,
    cortical_mask: Tensor | None = None,
) -> Tensor:
    """CMC ODE right-hand side for a batch of regions.

    Implements (model_spec.md Section 3):
        r_k = S(v_k)
        dv_k/dt = u_k
        du_k/dt = kappa_k * H_k * (sum_j W[k,j]*r_j + ext_k) - 2*kappa_k*u_k - kappa_k^2*v_k

    Args:
        state:        [..., 12] — [v_0..v_5, u_0..u_5]
        ext_input:    [..., 6]  — per-population external drive in ms⁻¹
        params:       [..., N_PARAMS] — constrained (positive) CMC parameters
        cortical_mask:[..., 6] — binary mask silencing inactive populations

    Returns:
        dstate: [..., 12]
    """
    v = state[..., :N_POPS]  # [..., 6]
    u = state[..., N_POPS:]  # [..., 6]

    # Expand scalar time constants to per-population vectors
    tau_e = params[..., _P_TAU_E : _P_TAU_E + 1]
    tau_i = params[..., _P_TAU_I : _P_TAU_I + 1]
    H_e = params[..., _P_H_E : _P_H_E + 1]
    H_i = params[..., _P_H_I : _P_H_I + 1]

    kappa_e = 1.0 / tau_e
    kappa_i = 1.0 / tau_i

    # E/I alternating: E_s(0), I_s(1), E_g(2), I_g(3), E_d(4), I_d(5)
    kappa = torch.cat([kappa_e, kappa_i, kappa_e, kappa_i, kappa_e, kappa_i], dim=-1)
    H = torch.cat([H_e, H_i, H_e, H_i, H_e, H_i], dim=-1)

    W = _build_W(params[..., _P_GAINS])  # [..., 6, 6]
    r = sigmoid_cmc(v)  # [..., 6]

    if cortical_mask is not None:
        r = r * cortical_mask

    # W @ r: batched matrix-vector product
    input_current = (W @ r.unsqueeze(-1)).squeeze(-1) + ext_input  # [..., 6]

    dv = u
    du = kappa * H * input_current - 2.0 * kappa * u - kappa**2 * v

    if cortical_mask is not None:
        dv = dv * cortical_mask
        du = du * cortical_mask

    return torch.cat([dv, du], dim=-1)


class CMCSimulator(nn.Module):
    """Differentiable Euler integrator for the whole-brain CMC system.

    No learnable parameters — pure physics. Gradient flows through the Euler
    unrolling, so the inference network can backprop through simulations.

    Note: for long simulations (>200 steps), consider wrapping the loop body
    with torch.utils.checkpoint.checkpoint to trade compute for memory.
    """

    def __init__(self, dt: float = 1.0) -> None:
        super().__init__()
        self.dt = dt

    def forward(
        self,
        x0: Tensor,
        params: Tensor,
        g_ff: Tensor,
        g_fb: Tensor,
        n_steps: int,
        cortical_masks: Tensor | None = None,
        distances: Tensor | None = None,
    ) -> Tensor:
        """Euler-integrate the whole-brain CMC with laminar inter-regional coupling.

        Coupling (model_spec.md Section 4):
            FF: E_s(src) → E_g(tgt): ext[tgt, EG] += g_ff[tgt,src] * r_es[src]
            FB: E_d(src) → E_s(tgt): ext[tgt, ES] += g_fb[tgt,src] * r_ed[src]

        g_ff and g_fb are the *complete* effective coupling matrices — any SC
        masking or polysynaptic weighting must be applied by the caller before
        passing them here. The simulator does not re-multiply by SC.

        Args:
            x0:            [B, R, 12]  initial state
            params:        [B, R, N_PARAMS]  constrained CMC parameters
            g_ff:          [B, R, R]  feedforward effective connectivity
            g_fb:          [B, R, R]  feedback effective connectivity
            n_steps:       number of Euler steps
            cortical_masks:[R, 6] or [B, R, 6]  binary population activity masks

        Returns:
            trajectory: [B, n_steps+1, R, 12]
        """
        B, R, _ = x0.shape
        dtype, device = x0.dtype, x0.device

        if cortical_masks is not None and cortical_masks.dim() == 2:
            masks: Tensor | None = cortical_masks.unsqueeze(0).expand(B, -1, -1)
        else:
            masks = cortical_masks

        steps = [x0]
        state = x0

        for _ in range(n_steps):
            r = sigmoid_cmc(state[:, :, :N_POPS])  # [B, R, 6]
            r_es = r[:, :, _IDX_ES]  # [B, R]
            r_ed = r[:, :, _IDX_ED]  # [B, R]

            ext = torch.zeros(B, R, N_POPS, dtype=dtype, device=device)
            ext[:, :, _IDX_EG] = ext[:, :, _IDX_EG] + torch.bmm(g_ff, r_es.unsqueeze(2)).squeeze(2)
            ext[:, :, _IDX_ES] = ext[:, :, _IDX_ES] + torch.bmm(g_fb, r_ed.unsqueeze(2)).squeeze(2)

            state = state + self.dt * cmc_derivatives(state, ext, params, cortical_mask=masks)
            state = state.clamp(-500.0, 500.0)  # prevent runaway with untrained params
            steps.append(state)

        return torch.stack(steps, dim=1)  # [B, n_steps+1, R, 12]
