"""Relational message-passing graph core for connectome-conditioned inference.

Each cortical region is a node; edges are defined by the structural connectome.
Edge features encode SC weight and an asymmetry score (proxy for feedforward
vs feedback direction).

Message-passing follows the MPNN pattern:
    message_{i→j} = phi(h_j, h_i, e_{ij})         (target, source, edge)
    aggregated_j  = sum_{i: SC[j,i]>thresh} message_{i→j}
    h_j_new       = psi(h_j, aggregated_j)

All region pairs (i,j) with SC[j,i] > sc_threshold contribute messages.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

_N_EDGE_FEATURES: int = 2  # [sc_weight, asymmetry]   used by RelationalGraphBlock
_N_EDGE_FEATURES_DIST: int = 3  # [sc_weight, asymmetry, distance]  used by GatedGraphBlock
_SC_THRESHOLD: float = 0.0  # include all non-zero SC entries


def _compute_edge_features(sc: Tensor) -> Tensor:
    """Build per-edge feature matrix from structural connectivity.

    Args:
        sc: [R, R] structural connectivity, non-negative

    Returns:
        edge_feat: [R, R, 2]  — [sc_weight, asymmetry]
            asymmetry = (sc[tgt,src] - sc[src,tgt]) / (sc[tgt,src] + sc[src,tgt] + 1e-8)
            range [-1, 1]; positive = feedforward-like, negative = feedback-like
    """
    asym = (sc - sc.T) / (sc + sc.T + 1e-8)
    return torch.stack([sc, asym], dim=-1)  # [R, R, 2]


def _compute_edge_features_with_distance(sc: Tensor, distance: Tensor) -> Tensor:
    """Build per-edge feature matrix with SC weight, asymmetry, and tract length.

    Args:
        sc:        [R, R] non-negative
        distance:  [R, R] non-negative tract lengths in mm; rescaled to ~unit scale

    Returns:
        edge_feat: [R, R, 3]
    """
    asym = (sc - sc.T) / (sc + sc.T + 1e-8)
    # Normalise distance to keep gradients well-conditioned; max-scaling keeps
    # the relative geometry while bounding the feature in [0, 1].
    dmax = distance.max().clamp(min=1.0)
    d_norm = distance / dmax
    return torch.stack([sc, asym, d_norm], dim=-1)


class _MPNNLayer(nn.Module):
    """Single relational message-passing layer.

    Parameters
    ----------
    node_dim:   dimensionality of input node features
    msg_dim:    dimensionality of messages (output of phi)
    out_dim:    dimensionality of updated node features (output of psi)
    """

    def __init__(self, node_dim: int, msg_dim: int, out_dim: int) -> None:
        super().__init__()
        # phi: [node_dim*2 + edge_feat_dim] -> [msg_dim]
        self.phi = nn.Sequential(
            nn.Linear(node_dim * 2 + _N_EDGE_FEATURES, msg_dim),
            nn.GELU(),
            nn.Linear(msg_dim, msg_dim),
        )
        # psi: [node_dim + msg_dim] -> [out_dim]
        self.psi = nn.Sequential(
            nn.Linear(node_dim + msg_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)
        # Residual projection when dims differ
        self.proj: nn.Module = (
            nn.Linear(node_dim, out_dim, bias=False) if node_dim != out_dim else nn.Identity()
        )

    def forward(self, h: Tensor, edge_feat: Tensor, sc_mask: Tensor) -> Tensor:
        """Apply one round of message passing.

        Args:
            h:         [B, R, node_dim]
            edge_feat: [R, R, 2]       — static edge features
            sc_mask:   [R, R] bool     — True where SC > threshold

        Returns:
            h_new: [B, R, out_dim]
        """
        B, R, D = h.shape

        # Broadcast node features for all (tgt, src) pairs
        h_tgt = h.unsqueeze(2).expand(B, R, R, D)  # [B, R, R, D] — tgt features
        h_src = h.unsqueeze(1).expand(B, R, R, D)  # [B, R, R, D] — src features

        # Edge features broadcast to batch
        ef = edge_feat.unsqueeze(0).expand(B, -1, -1, -1).to(h.dtype)  # [B, R, R, 2]

        # Concatenate and compute messages for all edges
        msg_in = torch.cat([h_tgt, h_src, ef], dim=-1)  # [B, R, R, 2D+2]
        messages = self.phi(msg_in)  # [B, R, R, msg_dim]

        # Zero out messages from non-connected sources
        mask = sc_mask.unsqueeze(0).unsqueeze(-1).to(messages.dtype)  # [1, R, R, 1]
        messages = messages * mask

        # Sum messages over source dimension
        agg = messages.sum(dim=2)  # [B, R, msg_dim]

        # Update
        h_new: Tensor = self.norm(self.psi(torch.cat([h, agg], dim=-1))) + self.proj(h)
        return h_new


class CMCGraphCore(nn.Module):
    """Connectome-conditioned graph inference core.

    Runs n_layers of relational message-passing over the SC graph.
    Edge features (SC weight + asymmetry) are computed once and reused.

    Parameters
    ----------
    node_dim:  input and output node feature dimensionality
    n_layers:  number of message-passing rounds
    msg_dim:   internal message dimensionality
    sc_threshold:
        SC entries below this value are treated as absent (no message).
    """

    def __init__(
        self,
        node_dim: int,
        n_layers: int = 2,
        msg_dim: int | None = None,
        sc_threshold: float = _SC_THRESHOLD,
    ) -> None:
        super().__init__()
        if msg_dim is None:
            msg_dim = node_dim
        self.layers = nn.ModuleList(
            [_MPNNLayer(node_dim, msg_dim, node_dim) for _ in range(n_layers)]
        )
        self.sc_threshold = sc_threshold

    def forward(self, h: Tensor, sc: Tensor) -> Tensor:
        """Run message passing over the structural connectome.

        Args:
            h:  [B, R, node_dim]
            sc: [R, R]  structural connectivity

        Returns:
            h_out: [B, R, node_dim]
        """
        edge_feat = _compute_edge_features(sc.float())  # [R, R, 2]
        sc_mask = sc > self.sc_threshold  # [R, R] bool

        for layer in self.layers:
            h = layer(h, edge_feat, sc_mask)
        return h


# Public alias matching the spec's terminology.
RelationalGraphBlock = CMCGraphCore


# ---------------------------------------------------------------------------
# Gated graph block (Stage 6)
# ---------------------------------------------------------------------------


class _GatedMessageLayer(nn.Module):
    """One gated message-passing round with explicit self-token preservation.

    Update rule (cmc_inverse_coder_prompt.md:392-399):
        msg_{i->j} = phi(h_j, h_i, e_{ij})
        agg_j      = sum_i mask_{ij} * msg_{i->j}
        cand_j     = psi(h_j, agg_j)
        gate_j     = sigmoid(W_gate(h_j, agg_j))
        h_j_new    = (1 - gate_j) * h_j + gate_j * cand_j

    The sigmoid gate lets the layer downweight the message-passing contribution
    when over-smoothing would otherwise wash out region-specific structure.
    """

    def __init__(
        self,
        node_dim: int,
        msg_dim: int,
        edge_feat_dim: int = _N_EDGE_FEATURES_DIST,
    ) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_feat_dim, msg_dim),
            nn.GELU(),
            nn.Linear(msg_dim, msg_dim),
        )
        self.psi = nn.Sequential(
            nn.Linear(node_dim + msg_dim, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(node_dim + msg_dim, node_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, h: Tensor, edge_feat: Tensor, sc_mask: Tensor) -> Tensor:
        B, R, D = h.shape
        h_tgt = h.unsqueeze(2).expand(B, R, R, D)
        h_src = h.unsqueeze(1).expand(B, R, R, D)
        ef = edge_feat.unsqueeze(0).expand(B, -1, -1, -1).to(h.dtype)

        msg = self.phi(torch.cat([h_tgt, h_src, ef], dim=-1))  # [B, R, R, msg_dim]
        mask = sc_mask.unsqueeze(0).unsqueeze(-1).to(msg.dtype)
        msg = msg * mask
        agg = msg.sum(dim=2)  # [B, R, msg_dim]

        h_cand = self.psi(torch.cat([h, agg], dim=-1))  # [B, R, node_dim]
        gate = self.gate(torch.cat([h, agg], dim=-1))  # [B, R, node_dim]
        h_new: Tensor = self.norm((1.0 - gate) * h + gate * h_cand)
        return h_new


class GatedGraphBlock(nn.Module):
    """Shallow gated relational MPNN with SC + distance edge features.

    Differences from RelationalGraphBlock / CMCGraphCore:
      * Sigmoid gate around the residual update — guards against oversmoothing.
      * Distance-aware edge features.
      * Explicit self-token preservation (the residual `h` is always retained).

    Parameters
    ----------
    node_dim:  feature dim of input/output node vectors
    n_layers:  number of message-passing rounds (1..3 per spec)
    msg_dim:   internal message dim; defaults to node_dim
    sc_threshold:
        SC entries strictly above this threshold contribute messages.
    """

    def __init__(
        self,
        node_dim: int,
        n_layers: int = 2,
        msg_dim: int | None = None,
        sc_threshold: float = _SC_THRESHOLD,
    ) -> None:
        super().__init__()
        if msg_dim is None:
            msg_dim = node_dim
        self.layers = nn.ModuleList(
            [
                _GatedMessageLayer(node_dim, msg_dim, edge_feat_dim=_N_EDGE_FEATURES_DIST)
                for _ in range(n_layers)
            ]
        )
        self.sc_threshold = sc_threshold

    def forward(self, h: Tensor, sc: Tensor, distance: Tensor | None = None) -> Tensor:
        """Apply gated message passing.

        Args:
            h:        [B, R, node_dim]
            sc:       [R, R] structural connectivity (non-negative)
            distance: [R, R] tract lengths; defaults to zeros if None.

        Returns:
            h_out:    [B, R, node_dim]
        """
        if distance is None:
            distance = torch.zeros_like(sc)
        edge_feat = _compute_edge_features_with_distance(sc.float(), distance.float())
        sc_mask = sc > self.sc_threshold

        for layer in self.layers:
            h = layer(h, edge_feat, sc_mask)
        return h


def make_graph_block(
    block_type: str,
    node_dim: int,
    n_layers: int = 2,
    msg_dim: int | None = None,
) -> nn.Module:
    """Factory for graph blocks; selectable from config.

    Args:
        block_type: "relational" or "gated"
        node_dim, n_layers, msg_dim: passed through.

    Returns:
        nn.Module — RelationalGraphBlock or GatedGraphBlock.
    """
    if block_type == "relational":
        return RelationalGraphBlock(node_dim, n_layers=n_layers, msg_dim=msg_dim)
    if block_type == "gated":
        return GatedGraphBlock(node_dim, n_layers=n_layers, msg_dim=msg_dim)
    raise ValueError(f"unknown graph block type: {block_type!r}")
