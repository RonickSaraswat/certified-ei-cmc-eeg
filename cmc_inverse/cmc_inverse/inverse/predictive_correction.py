"""Predictive error-correction loop — the scientific core of Stage 4.

At each iteration k the loop:
    1. Simulates whole-brain CMC dynamics from current beliefs → trajectory
    2. Projects trajectory through the lead-field → predicted EEG Y_hat_k
    3. Computes prediction error E_k = Y - Y_hat_k
    4. Backprojects error into cortical source space: R_k = E_k @ L
    5. Pools R_k over time to get a per-region error signal  [B, R]
    6. Projects [B, R] → [B, R, node_dim] via a learned linear
    7. Runs graph message passing over SC to propagate the error
    8. Feeds the result through UpdateNetwork to get belief deltas

Biological reading: the loop mimics predictive coding — top-down predictions
are compared to bottom-up EEG, errors are back-projected and used to refine
generative-model beliefs (latent states, parameters, connectivity).

Computational reading: this is an amortised iterative optimiser whose
update rules are learned end-to-end from data.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from cmc_inverse.cmc.node_torch import N_PARAMS, N_STATE, CMCSimulator, constrain_params
from cmc_inverse.eeg.observation_torch import EEGForwardModelTorch


@dataclass
class LoopBeliefs:
    """Mutable belief state threaded through the error-correction iterations.

    All connectivity fields are in *unconstrained* space (pre-softplus).
    """

    x0: Tensor  # [B, R, N_STATE]    initial CMC state
    params_raw: Tensor  # [B, R, N_PARAMS]  unconstrained CMC parameters
    g_ff_raw: Tensor  # [B, R, R]          unconstrained FF connectivity
    g_fb_raw: Tensor  # [B, R, R]          unconstrained FB connectivity


class _UpdateNetwork(nn.Module):
    """Learns belief deltas from the graph-propagated prediction error.

    Input per region: [graph_feat | x0 | params_raw | g_ff_summary | g_fb_summary]
    where g_summary = [row_sum, col_sum] of the connectivity matrix.
    """

    def __init__(self, graph_dim: int, g_rank: int = 4) -> None:
        super().__init__()
        # 4 extra scalars per region: g_ff rowsum, g_ff colsum, g_fb rowsum, g_fb colsum
        in_dim = graph_dim + N_STATE + N_PARAMS + 4

        hidden = max(128, in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.x0_delta = nn.Linear(hidden, N_STATE)
        self.params_delta = nn.Linear(hidden, N_PARAMS)

        # Low-rank outer-product connectivity deltas
        self.g_ff_tgt = nn.Linear(hidden, g_rank)
        self.g_ff_src = nn.Linear(hidden, g_rank)
        self.g_fb_tgt = nn.Linear(hidden, g_rank)
        self.g_fb_src = nn.Linear(hidden, g_rank)
        self.g_rank = g_rank

        # Small initialisation keeps first-iteration beliefs close to input
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear) and m.out_features in (N_STATE, N_PARAMS, g_rank):
                    nn.init.normal_(m.weight, std=0.01)
                    nn.init.zeros_(m.bias)

    def forward(
        self, graph_feat: Tensor, beliefs: LoopBeliefs, sc: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute belief deltas.

        Args:
            graph_feat: [B, R, graph_dim]
            beliefs:    current LoopBeliefs
            sc:         [R, R] for masking connectivity deltas

        Returns:
            dx0, dparams_raw, dg_ff_raw, dg_fb_raw
        """
        g_ff_row = beliefs.g_ff_raw.sum(dim=2)  # [B, R]
        g_ff_col = beliefs.g_ff_raw.sum(dim=1)
        g_fb_row = beliefs.g_fb_raw.sum(dim=2)
        g_fb_col = beliefs.g_fb_raw.sum(dim=1)
        g_summary = torch.stack([g_ff_row, g_ff_col, g_fb_row, g_fb_col], dim=-1)  # [B, R, 4]

        z_in = torch.cat([graph_feat, beliefs.x0, beliefs.params_raw, g_summary], dim=-1)
        z = self.mlp(z_in)

        dx0 = self.x0_delta(z)
        dparams = self.params_delta(z)

        u_ff = self.g_ff_tgt(z)  # [B, R, rank]
        v_ff = self.g_ff_src(z)
        u_fb = self.g_fb_tgt(z)
        v_fb = self.g_fb_src(z)

        sc_f = sc.to(graph_feat.dtype).unsqueeze(0)
        dg_ff = torch.bmm(u_ff, v_ff.transpose(1, 2)) / self.g_rank * sc_f
        dg_fb = torch.bmm(u_fb, v_fb.transpose(1, 2)) / self.g_rank * sc_f

        return dx0, dparams, dg_ff, dg_fb


class PredictiveErrorLoop(nn.Module):
    """K-step predictive error-correction loop.

    Parameters
    ----------
    simulator:       differentiable CMC Euler integrator
    forward_model:   EEG lead-field forward model
    graph_core:      connectome-conditioned MPNN (node_dim = graph_dim)
    update_net:      belief-update network
    error_proj:      nn.Linear(1, graph_dim) — projects scalar per-region error
                     into the node feature space expected by graph_core
    n_iterations:    number of predict → error → update cycles (K)
    n_sim_steps:     number of CMC Euler steps per forward prediction
    """

    def __init__(
        self,
        simulator: CMCSimulator,
        forward_model: EEGForwardModelTorch,
        graph_core: nn.Module,
        update_net: _UpdateNetwork,
        error_proj: nn.Linear,
        n_iterations: int = 3,
        n_sim_steps: int = 100,
    ) -> None:
        super().__init__()
        self.simulator = simulator
        self.forward_model = forward_model
        self.graph_core = graph_core
        self.update_net = update_net
        self.error_proj = error_proj
        self.n_iterations = n_iterations
        self.n_sim_steps = n_sim_steps

    def forward(
        self,
        y: Tensor,
        sc: Tensor,
        initial_beliefs: LoopBeliefs,
        cortical_masks: Tensor | None = None,
        structural_base: Tensor | None = None,
        distances: Tensor | None = None,
    ) -> tuple[LoopBeliefs, list[Tensor]]:
        """Run K iterations of predictive error correction.

        Args:
            y:               [B, T, C] observed EEG
            sc:              [R, R]    structural connectivity
            initial_beliefs: LoopBeliefs from RegionInitializer
            cortical_masks:  [R, 6] or None
            structural_base: [R, R] pre-computed effective structural matrix from
                             ConnectomeOperator (monosynaptic + polysynaptic).
                             If provided, g_ff = structural_base * softplus(g_raw);
                             otherwise g_ff = softplus(g_raw) * SC.
            distances:       [R, R] tract lengths in mm, forwarded to the
                             simulator for fractional delay interpolation when
                             using DelayedCMCSimulator. Ignored by CMCSimulator.

        Returns:
            final_beliefs: updated LoopBeliefs after K iterations
            y_hats:        list of K predicted EEG tensors [B, T_obs, C]
        """
        beliefs = initial_beliefs
        y_hats: list[Tensor] = []
        T_obs = y.shape[1]

        masks_f: Tensor | None = cortical_masks.float() if cortical_masks is not None else None

        for _ in range(self.n_iterations):
            params = constrain_params(beliefs.params_raw)
            if structural_base is not None:
                base = structural_base.to(beliefs.g_ff_raw.dtype).unsqueeze(0)
                g_ff = base * F.softplus(beliefs.g_ff_raw)
                g_fb = base * F.softplus(beliefs.g_fb_raw)
            else:
                sc_f = sc.to(beliefs.g_ff_raw.dtype)
                g_ff = F.softplus(beliefs.g_ff_raw) * sc_f.unsqueeze(0)
                g_fb = F.softplus(beliefs.g_fb_raw) * sc_f.unsqueeze(0)

            # CMC forward pass — g_ff/g_fb are the complete effective coupling matrices
            traj = self.simulator(
                beliefs.x0.float(),
                params.float(),
                g_ff.float(),
                g_fb.float(),
                n_steps=self.n_sim_steps,
                cortical_masks=masks_f,
                distances=distances,
            )  # [B, n_sim_steps+1, R, 12]

            y_hat = self.forward_model.observe(traj[:, :T_obs])  # [B, T_obs, C]
            y_hats.append(y_hat)

            # Prediction error → backproject → pool time → project to node_dim
            error = y.to(y_hat.dtype) - y_hat  # [B, T_obs, C]
            error_bp = self.forward_model.backproject(error)  # [B, T_obs, R]
            error_region = error_bp.mean(dim=1, keepdim=True)  # [B, 1, R]
            # [B, R, 1] → [B, R, graph_dim]
            graph_in = self.error_proj(error_region.transpose(1, 2))  # [B, R, graph_dim]

            # Graph message passing
            graph_feat = self.graph_core(graph_in, sc)  # [B, R, graph_dim]

            # Belief update
            dx0, dparams, dg_ff, dg_fb = self.update_net(graph_feat, beliefs, sc)

            beliefs = LoopBeliefs(
                x0=beliefs.x0 + dx0,
                params_raw=beliefs.params_raw + dparams,
                g_ff_raw=beliefs.g_ff_raw + dg_ff,
                g_fb_raw=beliefs.g_fb_raw + dg_fb,
            )

        return beliefs, y_hats
