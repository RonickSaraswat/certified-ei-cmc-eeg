"""Region initializer: maps EEG features to per-region initial beliefs.

The initializer performs two operations:
  1. Lead-field backprojection of the raw EEG (y @ L) to get a per-region
     time series, then pools over time for a compact region summary.
  2. Combines that summary with a learned region identity embedding and a
     cortical-type embedding, then outputs initial guesses for:
       - x0:         initial CMC state [B, R, 12]
       - params_raw: unconstrained CMC parameters [B, R, N_PARAMS]
       - g_ff_raw:   unconstrained feedforward connectivity [B, R, R]
       - g_fb_raw:   unconstrained feedback connectivity [B, R, R]

The connectivity matrices are initialised via a rank-1 outer product:
    g_raw[b, tgt, src] = u[b, tgt] * v[b, src]
masked by SC so only anatomically supported connections are non-zero.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from cmc_inverse.cmc.node_torch import N_PARAMS, N_STATE, default_params_raw


class RegionInitializer(nn.Module):
    """Project EEG features into per-region initial belief vectors.

    Parameters
    ----------
    n_eeg_channels:
        Number of EEG sensor channels (C).
    n_regions:
        Number of cortical regions (R).
    hidden_dim:
        Dimensionality of encoder output tokens (D from EEGEncoder).
    n_cortical_types:
        Number of distinct cortical types (default 3: granular/dysgranular/agranular).
    emb_dim:
        Dimensionality of region and type embeddings.
    """

    def __init__(
        self,
        n_eeg_channels: int,
        n_regions: int,
        hidden_dim: int = 64,
        n_cortical_types: int = 3,
        emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.n_regions = n_regions
        self.emb_dim = emb_dim

        # Lead-field backprojection pool: collapse [R] region-level signals over time
        # After backprojection: [B, T, R]; pool time → [B, R]; project to emb_dim
        self.bp_proj = nn.Linear(1, emb_dim)  # applied per region

        # Encoder feature pool: global time average then linear
        self.enc_proj = nn.Linear(hidden_dim, emb_dim)

        # Region identity and cortical-type embeddings
        self.region_emb = nn.Embedding(n_regions, emb_dim)
        self.type_emb = nn.Embedding(n_cortical_types, emb_dim)

        # Fusion MLP: 4 * emb_dim -> hidden
        fuse_dim = 4 * emb_dim
        self.fuse = nn.Sequential(
            nn.Linear(fuse_dim, fuse_dim),
            nn.GELU(),
            nn.Linear(fuse_dim, fuse_dim),
        )

        # Output heads
        self.x0_head = nn.Linear(fuse_dim, N_STATE)
        self.params_head = nn.Linear(fuse_dim, N_PARAMS)
        # Per-region tgt/src scalars for rank-1 g_ff and g_fb init
        self.g_ff_tgt = nn.Linear(fuse_dim, 1)
        self.g_ff_src = nn.Linear(fuse_dim, 1)
        self.g_fb_tgt = nn.Linear(fuse_dim, 1)
        self.g_fb_src = nn.Linear(fuse_dim, 1)

        # Initialise params_head to output ≈ default_params_raw so that the
        # initial parameter estimate is near the reference CMC configuration.
        with torch.no_grad():
            self.params_head.bias.copy_(default_params_raw(dtype=torch.float32))

    def forward(
        self,
        z_eeg: Tensor,
        y: Tensor,
        L: Tensor,
        sc: Tensor,
        region_types: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Initialise per-region beliefs from EEG.

        Args:
            z_eeg:        [B, T, hidden_dim]  encoded EEG features
            y:            [B, T, C]            raw EEG (for backprojection)
            L:            [C, R]               lead-field matrix
            sc:           [R, R]               structural connectivity (non-negative)
            region_types: [R] int64            cortical type index per region; 0 if None

        Returns:
            x0:        [B, R, 12]    initial CMC state (near zero)
            params_raw:[B, R, N_PARAMS]  unconstrained parameters
            g_ff_raw:  [B, R, R]     unconstrained feedforward connectivity
            g_fb_raw:  [B, R, R]     unconstrained feedback connectivity
        """
        B = z_eeg.shape[0]
        R = self.n_regions
        device = z_eeg.device
        dtype = z_eeg.dtype

        L_f = L.to(dtype)

        # 1. Lead-field backprojection: [B, T, C] @ [C, R] = [B, T, R]
        bp = y.to(dtype) @ L_f  # [B, T, R]
        bp_mean = bp.mean(dim=1)  # [B, R]
        bp_feat = self.bp_proj(bp_mean.unsqueeze(-1)).squeeze(-1)  # [B, R, emb_dim]

        # 2. Encoded feature global pool
        enc_mean = z_eeg.mean(dim=1)  # [B, hidden_dim]
        enc_feat = self.enc_proj(enc_mean)  # [B, emb_dim]
        enc_feat = enc_feat.unsqueeze(1).expand(B, R, -1)  # [B, R, emb_dim]

        # 3. Region and type embeddings
        r_ids = torch.arange(R, device=device)
        r_emb = self.region_emb(r_ids).unsqueeze(0).expand(B, -1, -1)  # [B, R, emb_dim]

        if region_types is not None:
            t_emb = self.type_emb(region_types.to(device)).unsqueeze(0).expand(B, -1, -1)
        else:
            t_emb = torch.zeros(B, R, self.emb_dim, device=device, dtype=dtype)

        # 4. Fuse
        z = torch.cat([bp_feat, enc_feat, r_emb, t_emb], dim=-1)  # [B, R, 4*emb_dim]
        z = self.fuse(z)

        # 5. Output heads
        x0 = self.x0_head(z)  # [B, R, 12]
        params_raw = self.params_head(z)  # [B, R, N_PARAMS]

        # 6. Rank-1 connectivity initialisation masked by SC
        sc_f = sc.to(dtype)
        u_ff = self.g_ff_tgt(z).squeeze(-1)  # [B, R]
        v_ff = self.g_ff_src(z).squeeze(-1)  # [B, R]
        u_fb = self.g_fb_tgt(z).squeeze(-1)
        v_fb = self.g_fb_src(z).squeeze(-1)

        # outer product: g_raw[b, tgt, src] = u[b,tgt] * v[b,src]
        g_ff_raw = torch.bmm(u_ff.unsqueeze(2), v_ff.unsqueeze(1)) * sc_f.unsqueeze(0)
        g_fb_raw = torch.bmm(u_fb.unsqueeze(2), v_fb.unsqueeze(1)) * sc_f.unsqueeze(0)

        return x0, params_raw, g_ff_raw, g_fb_raw
