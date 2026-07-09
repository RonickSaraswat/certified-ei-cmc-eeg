"""Top-level InverseModel assembling all Stage 4 components.

The model implements the CC-GSSM-CMC-NIO architecture:

    EEG + SC + L + metadata
        -> EEGEncoder                   temporal feature extraction
        -> [DiagonalSSMBlock]           optional temporal mixing (config: use_ssm)
        -> RegionInitializer            per-region initial beliefs
        -> PredictiveErrorLoop (K iters)
              CMCSimulator              differentiable forward simulation
              EEGForwardModelTorch      lead-field projection
              graph block               connectome-conditioned MPNN
                                          (relational | gated; config: graph_block_type)
              _UpdateNetwork            belief delta network
        -> posterior head               diagonal | low_rank | ensemble
                                          (config: posterior_head_type)
        -> InferenceOutput

Use `InverseModel.from_config(cfg, lead_field)` to build from a merged config
dict (see `cmc_inverse.utils.config.load_config`). All model-relevant config
keys under `cfg["model"]` and `cfg["posterior"]` are consumed; unknown keys
raise via `_consume_model_config`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from cmc_inverse.cmc.delays_torch import DelayedCMCSimulator
from cmc_inverse.cmc.node_torch import N_PARAMS, N_STATE, CMCSimulator, constrain_params
from cmc_inverse.eeg.observation_torch import EEGForwardModelTorch
from cmc_inverse.inverse.encoder import EEGEncoder
from cmc_inverse.inverse.graph_blocks import make_graph_block
from cmc_inverse.inverse.initializer import RegionInitializer
from cmc_inverse.inverse.posterior_head import (
    CMCPosterior,
    EnsembleCMCPosterior,
    LowRankCMCPosterior,
    make_posterior_head,
)
from cmc_inverse.inverse.predictive_correction import (
    LoopBeliefs,
    PredictiveErrorLoop,
    _UpdateNetwork,
)
from cmc_inverse.inverse.ssm_blocks import DiagonalSSMBlock
from cmc_inverse.wholebrain.connectome import ConnectomeConfig, ConnectomeOperator

# Number of scalar features appended to (x0, params_raw) when summarising
# beliefs into per-region node features: g_ff_row, g_ff_col, g_fb_row, g_fb_col.
_N_BELIEF_SUMMARY_SCALARS: int = 4
_RAW_NODE_DIM: int = N_STATE + N_PARAMS + _N_BELIEF_SUMMARY_SCALARS


_SUPPORTED_GRAPH_BLOCKS = ("relational", "gated")
_SUPPORTED_POSTERIOR_HEADS = ("diagonal", "low_rank", "ensemble")


@dataclass
class InferenceOutput:
    """Full output of one InverseModel forward pass.

    Attributes
    ----------
    posterior:
        Posterior distribution. Concrete type depends on `posterior_head_type`:
        diagonal → CMCPosterior, low_rank → LowRankCMCPosterior,
        ensemble → EnsembleCMCPosterior.
    y_hats:
        List of K predicted EEG tensors [B, T, C], one per error-correction
        iteration. Used in the predictive-coding energy loss.
    final_beliefs:
        LoopBeliefs after K iterations — raw (unconstrained) estimates.
    """

    posterior: CMCPosterior | LowRankCMCPosterior | EnsembleCMCPosterior
    y_hats: list[Tensor]
    final_beliefs: LoopBeliefs


class InverseModel(nn.Module):
    """Connectome-conditioned CMC neural inverse operator.

    Parameters
    ----------
    n_eeg_channels:        number of EEG sensor channels
    n_regions:             number of cortical regions
    lead_field:            [C, R] float tensor — stored as buffer, not trained
    hidden_dim:            encoder and graph feature dimensionality
    enc_layers:            number of causal conv blocks in the encoder
    enc_kernel:            kernel size for causal convolutions
    graph_layers:          number of MPNN rounds in the graph core
    graph_block_type:      "relational" | "gated"
    use_ssm:               if True, insert a DiagonalSSMBlock after the encoder
    ssm_state_dim:         hidden dim for SSM (must equal hidden_dim; kept as
                           explicit config key so failure is loud if mis-set)
    posterior_head_type:   "diagonal" | "low_rank" | "ensemble"
    low_rank_r:            low-rank factor dim for low_rank posterior head
    ensemble_size:         number of members for ensemble posterior head
    n_iterations:          K — number of error-correction iterations
    n_sim_steps:           CMC Euler steps per forward prediction
    g_rank:                rank for connectivity outer-product heads
    n_cortical_types:      number of cortical type labels (default 3)
    emb_dim:               region/type embedding dimensionality
    dt:                    CMC integration step size (ms)
    alpha_superficial:     source mixing weight for v_Es
    alpha_deep:            source mixing weight for v_Ed
    """

    def __init__(
        self,
        n_eeg_channels: int,
        n_regions: int,
        lead_field: Tensor,
        hidden_dim: int = 64,
        enc_layers: int = 3,
        enc_kernel: int = 7,
        graph_layers: int = 2,
        graph_block_type: str = "gated",
        use_ssm: bool = False,
        ssm_state_dim: int | None = None,
        posterior_head_type: str = "diagonal",
        low_rank_r: int = 4,
        ensemble_size: int = 4,
        n_iterations: int = 3,
        n_sim_steps: int = 100,
        g_rank: int = 4,
        n_cortical_types: int = 3,
        emb_dim: int = 32,
        dt: float = 1.0,
        alpha_superficial: float = 1.0,
        alpha_deep: float = 0.0,
        use_connectome: bool = False,
        connectome_config: ConnectomeConfig | None = None,
        use_delays: bool = False,
        v_cond_init: float = 10.0,
    ) -> None:
        super().__init__()

        if graph_block_type not in _SUPPORTED_GRAPH_BLOCKS:
            raise ValueError(
                f"graph_block_type={graph_block_type!r} not in {_SUPPORTED_GRAPH_BLOCKS}"
            )
        if posterior_head_type not in _SUPPORTED_POSTERIOR_HEADS:
            raise ValueError(
                f"posterior_head_type={posterior_head_type!r} not in "
                f"{_SUPPORTED_POSTERIOR_HEADS}"
            )
        if use_ssm and ssm_state_dim is not None and ssm_state_dim != hidden_dim:
            # SSM operates on the encoder feature stream; its channel dim must
            # match hidden_dim. We keep the config key as a guard so users get
            # a loud error rather than silent dimension mismatch downstream.
            raise ValueError(
                f"ssm_state_dim ({ssm_state_dim}) must equal hidden_dim ({hidden_dim}) "
                "when use_ssm=True"
            )

        self.n_regions = n_regions
        self.n_sim_steps = n_sim_steps
        self.hidden_dim = hidden_dim
        self.graph_block_type = graph_block_type
        self.use_ssm = use_ssm
        self.posterior_head_type = posterior_head_type
        self.use_connectome = use_connectome
        self.use_delays = use_delays

        # ---------- Components ----------
        self.encoder = EEGEncoder(n_eeg_channels, hidden_dim, enc_layers, enc_kernel)

        # Optional temporal-mixing SSM after the encoder. The DiagonalSSMBlock
        # expects [B, T, R, d]; we treat the encoder's [B, T, hidden_dim]
        # stream as a single-region [B, T, 1, hidden_dim] sequence and squeeze
        # afterwards. This is an honest minimal wiring — cross-region mixing
        # remains the graph block's job.
        self.ssm: nn.Module | None
        if use_ssm:
            self.ssm = DiagonalSSMBlock(d_model=hidden_dim)
        else:
            self.ssm = None

        self.initializer = RegionInitializer(
            n_eeg_channels, n_regions, hidden_dim, n_cortical_types, emb_dim
        )

        if use_delays:
            self.simulator: CMCSimulator | DelayedCMCSimulator = DelayedCMCSimulator(
                dt=dt, v_cond_init=v_cond_init
            )
        else:
            self.simulator = CMCSimulator(dt=dt)

        # Distances buffer — populated via set_distances() before training.
        # Registered as non-persistent so it is not saved in state dicts, which
        # lets the same weights be used with different anatomies.
        self.register_buffer(
            "_distances", torch.zeros(n_regions, n_regions), persistent=False
        )
        self._has_distances: bool = False

        # Optional polysynaptic connectome operator (Direction 5).
        # When use_connectome=True, structural_base = connectome_op(sc) replaces
        # the plain SC mask in the predictive loop, enabling monosynaptic +
        # polysynaptic coupling with learnable mixing weights.
        self.connectome_op: ConnectomeOperator | None
        if use_connectome:
            cfg = connectome_config or ConnectomeConfig(mode="direct_plus_polysynaptic")
            self.connectome_op = ConnectomeOperator(n_regions, config=cfg)
        else:
            self.connectome_op = None

        self.forward_model = EEGForwardModelTorch(
            lead_field, alpha_superficial=alpha_superficial, alpha_deep=alpha_deep
        )

        self.graph_core = make_graph_block(
            graph_block_type, node_dim=hidden_dim, n_layers=graph_layers
        )

        update_net = _UpdateNetwork(hidden_dim, g_rank=g_rank)
        error_proj = nn.Linear(1, hidden_dim)

        self.error_loop = PredictiveErrorLoop(
            simulator=self.simulator,
            forward_model=self.forward_model,
            graph_core=self.graph_core,
            update_net=update_net,
            error_proj=error_proj,
            n_iterations=n_iterations,
            n_sim_steps=n_sim_steps,
        )

        self.posterior_head = make_posterior_head(
            posterior_head_type,
            node_dim=hidden_dim,
            g_rank=g_rank,
            low_rank_r=low_rank_r,
            ensemble_size=ensemble_size,
        )

        # Final projection: per-region node features → hidden_dim for posterior head
        self.node_proj = nn.Linear(hidden_dim, hidden_dim)

        # Eagerly construct the projection from the raw belief summary into
        # the graph node-feature space. Eager init means the optimizer,
        # checkpoint loader, and parameter counter all see this module before
        # any forward pass, which is required for reproducibility.
        self._raw_proj = nn.Linear(_RAW_NODE_DIM, hidden_dim)

    # ------------------------------------------------------------------
    # Construction from config
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: dict[str, dict[str, Any]],
        lead_field: Tensor,
        n_sim_steps: int | None = None,
        dt: float | None = None,
    ) -> "InverseModel":
        """Build an InverseModel from a merged config dict.

        All model-relevant config keys are consumed here. Unknown keys raise.
        """
        n_eeg_channels = int(lead_field.shape[0])
        n_regions = int(lead_field.shape[1])

        m = dict(cfg.get("model", {}))
        post = dict(cfg.get("posterior", {}))
        conn = dict(cfg.get("connectome", {}))

        # Pull n_sim_steps/dt from simulation block when caller doesn't override.
        sim = cfg.get("simulation", {}) if n_sim_steps is None or dt is None else {}
        if n_sim_steps is None:
            n_sim_steps = int(sim["n_steps"]) if "n_steps" in sim else 100
        if dt is None:
            dt = float(sim["dt"]) if "dt" in sim else 1.0

        kwargs = _consume_model_config(m, post)

        # Build ConnectomeConfig from the connectome: YAML block (if any).
        # Only applied when use_connectome=True; otherwise the operator is None.
        if conn:
            kwargs["connectome_config"] = _build_connectome_config(conn)

        return cls(
            n_eeg_channels=n_eeg_channels,
            n_regions=n_regions,
            lead_field=lead_field,
            n_sim_steps=int(n_sim_steps),
            dt=float(dt),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Anatomy mutation (used for cross-anatomy training; see A4)
    # ------------------------------------------------------------------
    def set_lead_field(self, lead_field: Tensor) -> None:
        """Replace the lead field used by the forward model.

        Shape must match the original (C, R). Raises if dimensions disagree —
        changing C or R requires reconstructing the full model because the
        encoder, initializer, and posterior heads were sized for those values.
        """
        L = torch.as_tensor(lead_field).float()
        if L.ndim != 2:
            raise ValueError(f"lead_field must be 2-D, got shape {tuple(L.shape)}")
        old = self.forward_model.L
        if tuple(L.shape) != tuple(old.shape):
            raise ValueError(
                f"lead_field shape {tuple(L.shape)} does not match model "
                f"(C, R) = {tuple(old.shape)}; rebuild the model to change "
                "channel or region counts."
            )
        # In-place copy preserves buffer identity → no optimizer / state-dict churn.
        self.forward_model.L.data.copy_(L.to(old.device, dtype=old.dtype))

    def set_distances(self, distances: Tensor) -> None:
        """Set the inter-regional distance matrix used by DelayedCMCSimulator.

        Shape must be [R, R] with non-negative values in mm. Call once per
        batch pivot when training with variable anatomy.
        """
        D = torch.as_tensor(distances).float()
        if D.ndim != 2 or D.shape != (self.n_regions, self.n_regions):
            raise ValueError(
                f"distances must be [{self.n_regions}, {self.n_regions}], got {tuple(D.shape)}"
            )
        self._distances.data.copy_(D.to(self._distances.device))
        self._has_distances = True

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """Return a dict describing the resolved architecture.

        Useful for logging at run start, saving alongside checkpoints, and
        verifying that two configs produce different models.
        """
        return {
            "n_eeg_channels": int(self.forward_model.n_channels),
            "n_regions": int(self.forward_model.n_regions),
            "hidden_dim": int(self.hidden_dim),
            "graph_block_type": self.graph_block_type,
            "use_ssm": bool(self.use_ssm),
            "posterior_head_type": self.posterior_head_type,
            "n_iterations": int(self.error_loop.n_iterations),
            "n_sim_steps": int(self.n_sim_steps),
            "n_parameters": int(sum(p.numel() for p in self.parameters())),
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        y: Tensor,
        sc: Tensor,
        region_types: Tensor | None = None,
        cortical_masks: Tensor | None = None,
    ) -> InferenceOutput:
        """Run the full inverse inference pass.

        Args:
            y:             [B, T, C]  observed EEG
            sc:            [R, R]     structural connectivity (non-negative)
            region_types:  [R] int64  cortical type per region (0 if absent)
            cortical_masks:[R, 6] bool population activity masks (None = all active)

        Returns:
            InferenceOutput
        """
        L = self.forward_model.L  # [C, R]

        # 1. Encode EEG
        z_eeg = self.encoder(y)  # [B, T, hidden_dim]

        # 1b. Optional SSM temporal mixing
        if self.ssm is not None:
            # [B, T, hidden_dim] → [B, T, 1, hidden_dim] → SSM → squeeze
            z4 = z_eeg.unsqueeze(2)
            z4 = self.ssm(z4)
            z_eeg = z4.squeeze(2)

        # 2. Initialise beliefs
        x0, params_raw, g_ff_raw, g_fb_raw = self.initializer(z_eeg, y, L, sc, region_types)
        beliefs = LoopBeliefs(
            x0=x0,
            params_raw=params_raw,
            g_ff_raw=g_ff_raw,
            g_fb_raw=g_fb_raw,
        )

        # 3. Predictive error-correction loop
        structural_base: Tensor | None = None
        if self.connectome_op is not None:
            structural_base = self.connectome_op(sc)
        distances: Tensor | None = self._distances if self._has_distances else None
        final_beliefs, y_hats = self.error_loop(
            y,
            sc,
            beliefs,
            cortical_masks=cortical_masks,
            structural_base=structural_base,
            distances=distances,
        )

        # 4. Node features for posterior: graph-propagate final beliefs
        node_feat = self._beliefs_to_node_features(final_beliefs, sc)  # [B, R, hidden_dim]
        node_feat = self.node_proj(node_feat)

        # 5. Posterior heads
        posterior = self.posterior_head(node_feat)

        return InferenceOutput(
            posterior=posterior,
            y_hats=y_hats,
            final_beliefs=final_beliefs,
        )

    def _beliefs_to_node_features(self, beliefs: LoopBeliefs, sc: Tensor) -> Tensor:
        """Summarise final beliefs into per-region node features for the posterior head.

        Concatenates x0 and a summary of params_raw and connectivity, then
        projects to hidden_dim via a graph pass.
        """
        g_ff_row = beliefs.g_ff_raw.sum(dim=2, keepdim=True)
        g_ff_col = beliefs.g_ff_raw.sum(dim=1, keepdim=True).transpose(1, 2)
        g_fb_row = beliefs.g_fb_raw.sum(dim=2, keepdim=True)
        g_fb_col = beliefs.g_fb_raw.sum(dim=1, keepdim=True).transpose(1, 2)
        raw = torch.cat(
            [beliefs.x0, beliefs.params_raw, g_ff_row, g_ff_col, g_fb_row, g_fb_col], dim=-1
        )
        node_feat = self._raw_proj(raw)  # [B, R, hidden_dim]
        result: Tensor = self.graph_core(node_feat, sc)
        return result

    def predict_eeg(
        self,
        x0: Tensor,
        params_raw: Tensor,
        g_ff_raw: Tensor,
        g_fb_raw: Tensor,
        sc: Tensor,
        cortical_masks: Tensor | None = None,
    ) -> Tensor:
        """Run the CMC forward model and return predicted EEG.

        Convenience method for validation — does not require observed EEG.

        Args:
            x0, params_raw, g_ff_raw, g_fb_raw: belief tensors (unconstrained)
            sc: [R, R]

        Returns:
            y_hat: [B, n_sim_steps+1, C]
        """
        import torch.nn.functional as F

        params = constrain_params(params_raw)
        if self.connectome_op is not None:
            base = self.connectome_op(sc).unsqueeze(0).to(g_ff_raw.dtype)
            g_ff = base * F.softplus(g_ff_raw)
            g_fb = base * F.softplus(g_fb_raw)
        else:
            sc_f = sc.to(g_ff_raw.dtype)
            g_ff = F.softplus(g_ff_raw) * sc_f.unsqueeze(0)
            g_fb = F.softplus(g_fb_raw) * sc_f.unsqueeze(0)

        masks_f: Tensor | None = cortical_masks.float() if cortical_masks is not None else None
        dist: Tensor | None = self._distances if self._has_distances else None
        traj = self.simulator(
            x0.float(),
            params.float(),
            g_ff.float(),
            g_fb.float(),
            n_steps=self.n_sim_steps,
            cortical_masks=masks_f,
            distances=dist,
        )
        return self.forward_model.observe(traj)


# ---------------------------------------------------------------------------
# Config consumption (strict)
# ---------------------------------------------------------------------------

# Keys the `model` block recognises; every key here is plumbed through to
# InverseModel.__init__. Anything else in `model` raises in strict mode.
_KNOWN_MODEL_KEYS: tuple[str, ...] = (
    "hidden_dim",
    "enc_layers",
    "enc_kernel",
    "graph_layers",
    "graph_block_type",
    "use_ssm",
    "ssm_state_dim",
    "n_iterations",
    "g_rank",
    "n_cortical_types",
    "emb_dim",
    "alpha_superficial",
    "alpha_deep",
    "use_connectome",
    "use_delays",
    "v_cond_init",
)

# Keys the `posterior` block recognises.
_KNOWN_POSTERIOR_KEYS: tuple[str, ...] = ("head", "low_rank_r", "ensemble_size")

# Keys the `connectome` block recognises.
_KNOWN_CONNECTOME_KEYS: tuple[str, ...] = (
    "mode",
    "alpha",
    "beta",
    "polysynaptic_hops",
    "sparse_l1",
)


def _build_connectome_config(conn_cfg: dict[str, Any]) -> ConnectomeConfig:
    """Translate the merged `connectome:` YAML block into a ConnectomeConfig.

    Raises ValueError on unknown keys so config typos fail loudly rather than
    silently falling back to defaults.
    """
    unknown = set(conn_cfg) - set(_KNOWN_CONNECTOME_KEYS)
    if unknown:
        raise ValueError(
            f"unknown connectome config keys: {sorted(unknown)}; "
            f"supported: {_KNOWN_CONNECTOME_KEYS}"
        )
    kwargs: dict[str, Any] = {}
    if "mode" in conn_cfg:
        kwargs["mode"] = str(conn_cfg["mode"])
    if "alpha" in conn_cfg:
        kwargs["alpha"] = float(conn_cfg["alpha"])
    if "beta" in conn_cfg:
        kwargs["beta"] = float(conn_cfg["beta"])
    if "polysynaptic_hops" in conn_cfg:
        kwargs["polysynaptic_hops"] = int(conn_cfg["polysynaptic_hops"])
    if "sparse_l1" in conn_cfg:
        kwargs["sparse_l1"] = float(conn_cfg["sparse_l1"])
    return ConnectomeConfig(**kwargs)


def _consume_model_config(
    model_cfg: dict[str, Any],
    posterior_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Translate the merged YAML config into InverseModel kwargs (strict).

    Raises ValueError if any key in `model_cfg` or `posterior_cfg` is unknown.
    """
    unknown_m = set(model_cfg) - set(_KNOWN_MODEL_KEYS)
    if unknown_m:
        raise ValueError(
            f"unknown model config keys: {sorted(unknown_m)}; " f"supported: {_KNOWN_MODEL_KEYS}"
        )
    unknown_p = set(posterior_cfg) - set(_KNOWN_POSTERIOR_KEYS)
    if unknown_p:
        raise ValueError(
            f"unknown posterior config keys: {sorted(unknown_p)}; "
            f"supported: {_KNOWN_POSTERIOR_KEYS}"
        )

    kwargs: dict[str, Any] = {}
    if "hidden_dim" in model_cfg:
        kwargs["hidden_dim"] = int(model_cfg["hidden_dim"])
    if "enc_layers" in model_cfg:
        kwargs["enc_layers"] = int(model_cfg["enc_layers"])
    if "enc_kernel" in model_cfg:
        kwargs["enc_kernel"] = int(model_cfg["enc_kernel"])
    if "graph_layers" in model_cfg:
        kwargs["graph_layers"] = int(model_cfg["graph_layers"])
    if "graph_block_type" in model_cfg:
        kwargs["graph_block_type"] = str(model_cfg["graph_block_type"])
    if "use_ssm" in model_cfg:
        kwargs["use_ssm"] = bool(model_cfg["use_ssm"])
    if "ssm_state_dim" in model_cfg:
        kwargs["ssm_state_dim"] = int(model_cfg["ssm_state_dim"])
    if "n_iterations" in model_cfg:
        kwargs["n_iterations"] = int(model_cfg["n_iterations"])
    if "g_rank" in model_cfg:
        kwargs["g_rank"] = int(model_cfg["g_rank"])
    if "n_cortical_types" in model_cfg:
        kwargs["n_cortical_types"] = int(model_cfg["n_cortical_types"])
    if "emb_dim" in model_cfg:
        kwargs["emb_dim"] = int(model_cfg["emb_dim"])
    if "alpha_superficial" in model_cfg:
        kwargs["alpha_superficial"] = float(model_cfg["alpha_superficial"])
    if "alpha_deep" in model_cfg:
        kwargs["alpha_deep"] = float(model_cfg["alpha_deep"])
    if "use_connectome" in model_cfg:
        kwargs["use_connectome"] = bool(model_cfg["use_connectome"])
    if "use_delays" in model_cfg:
        kwargs["use_delays"] = bool(model_cfg["use_delays"])
    if "v_cond_init" in model_cfg:
        kwargs["v_cond_init"] = float(model_cfg["v_cond_init"])

    if "head" in posterior_cfg:
        kwargs["posterior_head_type"] = str(posterior_cfg["head"])
    if "low_rank_r" in posterior_cfg:
        kwargs["low_rank_r"] = int(posterior_cfg["low_rank_r"])
    if "ensemble_size" in posterior_cfg:
        kwargs["ensemble_size"] = int(posterior_cfg["ensemble_size"])

    return kwargs
