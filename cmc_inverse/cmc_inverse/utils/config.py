"""YAML config loader.

Configs live in cmc_inverse/configs/*.yaml. Each top-level key corresponds to
a subsystem (`simulation`, `model`, `connectome`, `delays`, `posterior`,
`training`). The loader merges YAML over a typed default dict and returns a
plain dict[str, dict[str, Any]] — downstream callers pull subkeys explicitly
so each module owns its own schema.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from cmc_inverse.training.simulate import SimulationConfig


def _default_config() -> dict[str, dict[str, Any]]:
    """Return the canonical default config tree.

    Anything in a YAML file overrides these values; missing keys keep the
    defaults. Add new sections here when subsystems require new switches.
    """
    return {
        "simulation": {
            "n_regions": 16,
            "n_channels": 32,
            "n_steps": 200,
            "dt": 1.0,
            "noise_std": 0.01,
            "v_cond": 10.0,
            "g_ff_range": [0.5, 2.0],
            "g_fb_range": [0.1, 1.0],
            "sc_density": 0.3,
            "sc_max": 1.0,
            "dist_range": [10.0, 80.0],
            "tau_e_range": [3.0, 6.0],
            "tau_i_range": [12.0, 20.0],
            "H_e_range": [3.0, 6.0],
            "H_i_range": [24.0, 40.0],
            # Gain parameterization for FF/FB coupling matrices.
            # "scalar_times_sc" (legacy): g_ff_mat = scalar * sc (raw SC perfectly
            #   correlates with truth on nonzero edges; metric structurally confounded).
            # "edgewise": each nonzero SC edge gets its own gain draw; raw SC
            #   baseline drops to ~0 on nonzero-edge correlation.
            "gain_mode": "scalar_times_sc",
        },
        "model": {
            "hidden_dim": 64,
            "enc_layers": 3,
            "enc_kernel": 7,
            "graph_layers": 2,
            "graph_block_type": "gated",  # "gated" | "relational"
            "use_ssm": False,
            "ssm_state_dim": 16,
            "n_iterations": 3,
            "g_rank": 4,
            "emb_dim": 32,
            "alpha_superficial": 1.0,
            "alpha_deep": 0.0,
        },
        "connectome": {
            # mode ∈ {"hard_sc_mask", "soft_sc_prior", "direct_plus_polysynaptic"}
            "mode": "soft_sc_prior",
            "alpha": 1.0,
            "beta": 0.3,
            "polysynaptic_hops": 2,
            "sparse_l1": 1e-3,
        },
        "delays": {
            "mode": "v1",  # "v0" | "v1" | "v2"
            "conduction_velocity": 10.0,
            "num_bins": 4,
        },
        "posterior": {
            "head": "diagonal",  # "diagonal" | "low_rank" | "ensemble"
            "low_rank_r": 4,
            "ensemble_size": 4,
        },
        "training": {
            "epochs": 5,
            "batch_size": 8,
            "lr": 3e-4,
            "n_train": 64,
            "n_test": 32,
            "seed": 0,
            # If True, the train script rotates the lead-field / SC pivot per
            # batch so the optimiser sees a range of operators across the run.
            # Set False to reproduce the v0.2 single-anatomy behaviour
            # (samples[0] for the whole run) — useful for identifiability
            # experiments where anatomy must be held fixed.
            "variable_anatomy": True,
            # KL weight and linear warmup schedule.
            # kl_weight: base beta for the ELBO KL term (matches LossWeights.kl default).
            # kl_warmup_epochs: ramp kl_weight from 0 → kl_weight linearly over this
            # many epochs. 0 means no annealing (full weight from epoch 1).
            "kl_weight": 1e-4,
            "kl_warmup_epochs": 0,
        },
        "sensitivity": {
            "n_samples": 4,
            "delta_frac": 0.25,
            "a_threshold": 0.5,
            "b_threshold": 0.1,
        },
        "identifiability": {
            "targets": ["tau_e", "tau_i", "H_e", "H_i"],
        },
    }


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _packaged_config_name(path: Path) -> str | None:
    """Return a packaged config file name when ``path`` names a known config.

    The command-line docs historically pass paths such as
    ``cmc_inverse/configs/small_synthetic.yaml``. Installed console scripts can
    also pass the basename ``small_synthetic.yaml``. Any other missing path
    remains an error instead of triggering broad search-path behavior.
    """
    if path.is_absolute() or path.suffix not in {".yaml", ".yml"}:
        return None
    parts = path.parts
    if len(parts) == 1:
        return path.name
    if len(parts) == 3 and parts[:2] == ("cmc_inverse", "configs"):
        return path.name
    return None


def _open_config(path: Path) -> IO[str]:
    """Open an explicit filesystem config or a packaged config resource."""
    if path.exists():
        return path.open("r", encoding="utf-8")

    resource_name = _packaged_config_name(path)
    if resource_name is not None:
        resource = resources.files("cmc_inverse.configs").joinpath(resource_name)
        if resource.is_file():
            return resource.open("r", encoding="utf-8")

    raise FileNotFoundError(f"config file not found: {path}")


def load_config(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load a YAML config and merge it over the default tree.

    Args:
        path: filesystem path to a YAML file, or a packaged config name such as
            ``small_synthetic.yaml`` or ``cmc_inverse/configs/small_synthetic.yaml``.

    Returns:
        merged config dict. Top-level keys are subsystems (e.g. "simulation").
    """
    p = Path(path)
    with _open_config(p) as fh:
        overlay = yaml.safe_load(fh) or {}
    if not isinstance(overlay, dict):
        raise ValueError(f"config root must be a mapping, got {type(overlay).__name__}")
    merged: dict[str, dict[str, Any]] = _deep_merge(_default_config(), overlay)
    return merged


def make_simulation_config(cfg: dict[str, dict[str, Any]]) -> "SimulationConfig":
    """Build a SimulationConfig dataclass from the simulation subkey."""
    from cmc_inverse.training.simulate import SimulationConfig as _SC

    s = cfg["simulation"]
    return _SC(
        n_regions=int(s["n_regions"]),
        n_channels=int(s["n_channels"]),
        n_steps=int(s["n_steps"]),
        dt=float(s["dt"]),
        noise_std=float(s["noise_std"]),
        v_cond=float(s["v_cond"]),
        g_ff_range=(float(s["g_ff_range"][0]), float(s["g_ff_range"][1])),
        g_fb_range=(float(s["g_fb_range"][0]), float(s["g_fb_range"][1])),
        sc_density=float(s["sc_density"]),
        sc_max=float(s["sc_max"]),
        dist_range=(float(s["dist_range"][0]), float(s["dist_range"][1])),
        tau_e_range=(float(s["tau_e_range"][0]), float(s["tau_e_range"][1])),
        tau_i_range=(float(s["tau_i_range"][0]), float(s["tau_i_range"][1])),
        H_e_range=(float(s["H_e_range"][0]), float(s["H_e_range"][1])),
        H_i_range=(float(s["H_i_range"][0]), float(s["H_i_range"][1])),
        gain_mode=str(s.get("gain_mode", "scalar_times_sc")),
    )
