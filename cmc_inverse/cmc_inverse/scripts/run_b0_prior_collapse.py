"""Run B0 prior-collapse diagnostics for local CMC E/I contrasts.

This script tests whether certified non-estimable contrasts receive data
information under a prior-aware Laplace approximation. It reports, per contrast,

  1. c^T pinv(F) c              -- the naive pseudoinverse trap value,
  2. c^T (F + Pi)^-1 c          -- honest prior-aware Laplace variance,
  3. c^T Pi^-1 c                -- prior variance,
  4. posterior_var / prior_var  -- contraction ratio.

All quantities are evaluated in the raw theta coordinates used by the local
CMC FIM. Physical contrasts are mapped into raw coordinates by the chain rule.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import N_PARAMS, _PARAM_LOW, _PARAM_RANGE
from cmc_inverse.evaluation.fisher_information import compute_fim, marginal_crlb
from cmc_inverse.evaluation.prior_collapse import (
    ContrastLaplaceDiagnostic,
    confounder_scaled_prior_precision,
    global_log_ratio_contrast,
    global_physical_difference_contrast,
    laplace_contrast_diagnostic,
    local_theta_prior_precision_diag,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import SimulationSample, simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

P_TAU_E = 0
P_TAU_I = 1
P_H_E = 2
P_H_I = 3
P_G_I_TO_E = (4, 8, 11)
P_G_E_TO_I = (7, 9, 12)
PARAM_NAMES = (
    "tau_e",
    "tau_i",
    "H_e",
    "H_i",
    "g0_I_s_to_E_s",
    "g1_E_g_to_E_s",
    "g2_E_d_to_E_s",
    "g3_E_s_to_I_s",
    "g4_I_g_to_E_g",
    "g5_E_g_to_I_g",
    "g6_E_s_to_E_d",
    "g7_I_d_to_E_d",
    "g8_E_d_to_I_d",
)


def parse_noise_stds(text: str) -> list[float]:
    """Parse a comma-separated list of positive observation-noise stds."""

    vals = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not vals:
        raise ValueError("at least one noise std is required")
    bad = [v for v in vals if not np.isfinite(v) or v <= 0.0]
    if bad:
        raise ValueError(f"noise stds must be finite and positive, got {bad}")
    return vals


def parse_prior_scales(text: str) -> list[float]:
    """Parse a comma-separated list of non-negative confounder-prior scales."""

    vals = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not vals:
        raise ValueError("at least one prior scale is required")
    bad = [v for v in vals if not np.isfinite(v) or v < 0.0]
    if bad:
        raise ValueError(f"prior scales must be finite and non-negative, got {bad}")
    return vals


def _parse_band(text: str) -> tuple[float, float] | None:
    if text == "broadband":
        return None
    lo, hi = (float(x) for x in text.split(","))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"band must be 'broadband' or 'lo,hi', got {text!r}")
    return lo, hi


def _theta_raw_from_sample(sample: SimulationSample) -> np.ndarray:
    params = sample.params.float()
    low = _PARAM_LOW.to(params.device)
    rng = _PARAM_RANGE.to(params.device)
    u = ((params - low) / rng).clamp(1e-4, 1 - 1e-4)
    theta = torch.log(u / (1.0 - u))
    return theta.detach().cpu().numpy().astype(np.float64, copy=False)


def _contrast_vectors(theta_raw: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "global_physical_H_e_minus_H_i": global_physical_difference_contrast(
            theta_raw, positive=(P_H_E,), negative=(P_H_I,)
        ),
        "global_log_H_e_over_H_i": global_log_ratio_contrast(
            theta_raw, numerator=(P_H_E,), denominator=(P_H_I,)
        ),
        "global_physical_tau_e_minus_tau_i": global_physical_difference_contrast(
            theta_raw, positive=(P_TAU_E,), negative=(P_TAU_I,)
        ),
        "global_log_tau_e_over_tau_i": global_log_ratio_contrast(
            theta_raw, numerator=(P_TAU_E,), denominator=(P_TAU_I,)
        ),
        "global_log_E_to_I_over_I_to_E_gains": global_log_ratio_contrast(
            theta_raw, numerator=P_G_E_TO_I, denominator=P_G_I_TO_E
        ),
    }


def _top_fim_eigenvector(fim: np.ndarray) -> tuple[np.ndarray, float]:
    fim_sym = 0.5 * (fim + fim.T)
    eigvals, eigvecs = np.linalg.eigh(fim_sym)
    idx = int(np.argmax(eigvals))
    eigval = float(max(eigvals[idx], 0.0))
    vec = eigvecs[:, idx].astype(np.float64, copy=False)
    return vec, eigval


def _best_named_conditional_coordinate(
    fim: np.ndarray,
    *,
    rcond: float,
) -> tuple[str, np.ndarray, dict[str, float]]:
    """Return the single raw-theta coordinate with strongest conditional ratio."""

    fim_t = torch.as_tensor(fim, dtype=torch.float64)
    best_idx = 0
    best_ratio = -np.inf
    best_direct = 0.0
    best_conditional = 0.0
    for idx in range(fim.shape[0]):
        info = marginal_crlb(fim_t, target_indices=[idx], rcond=rcond)
        direct = float(info["direct_fii"][0].clamp(min=0.0).item())
        conditional = float(info["conditional_info"][0].clamp(min=0.0).item())
        ratio = conditional / max(direct, 1e-300)
        if ratio > best_ratio:
            best_idx = idx
            best_ratio = ratio
            best_direct = direct
            best_conditional = conditional

    region = best_idx // N_PARAMS
    param_idx = best_idx % N_PARAMS
    contrast = np.zeros(fim.shape[0], dtype=np.float64)
    contrast[best_idx] = 1.0
    name = f"positive_control_region{region}_{PARAM_NAMES[param_idx]}"
    return (
        name,
        contrast,
        {
            "coordinate_index": float(best_idx),
            "conditional_over_direct": float(best_ratio),
            "conditional_info": float(best_conditional),
            "direct_info": float(best_direct),
        },
    )


def _diagnostic_row(
    *,
    sample_index: int,
    noise_std: float,
    confounder_prior_scale: float,
    contrast_name: str,
    contrast_kind: str,
    direct_info: float,
    diagnostic: ContrastLaplaceDiagnostic,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "sample_index": int(sample_index),
        "noise_std": float(noise_std),
        "confounder_prior_scale": float(confounder_prior_scale),
        "contrast": contrast_name,
        "contrast_kind": contrast_kind,
        "direct_info": float(direct_info),
        "pinv_trap_variance": float(diagnostic.pinv_trap_variance),
        "posterior_variance": float(diagnostic.posterior_variance),
        "prior_variance": float(diagnostic.prior_variance),
        "contraction_ratio": float(diagnostic.contraction_ratio),
        "prior_sd_delta": float(np.sqrt(max(diagnostic.prior_variance, 0.0))),
        "posterior_sd_delta": float(np.sqrt(max(diagnostic.posterior_variance, 0.0))),
    }
    if extra:
        row.update(extra)
    return row


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, float, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            float(row["noise_std"]),
            float(row["confounder_prior_scale"]),
            str(row["contrast"]),
        )
        grouped.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for (noise_std, prior_scale, contrast), group in sorted(
        grouped.items(),
        key=lambda x: (x[0][0], x[0][1], x[0][2]),
    ):
        out.append(
            {
                "noise_std": noise_std,
                "confounder_prior_scale": prior_scale,
                "contrast": contrast,
                "contrast_kind": str(group[0]["contrast_kind"]),
                "n": len(group),
                "direct_info_median": float(np.median([r["direct_info"] for r in group])),
                "pinv_trap_variance_median": float(
                    np.median([r["pinv_trap_variance"] for r in group])
                ),
                "posterior_variance_median": float(
                    np.median([r["posterior_variance"] for r in group])
                ),
                "prior_variance_median": float(np.median([r["prior_variance"] for r in group])),
                "contraction_ratio_median": float(
                    np.median([r["contraction_ratio"] for r in group])
                ),
                "prior_sd_delta_median": float(np.median([r["prior_sd_delta"] for r in group])),
                "posterior_sd_delta_median": float(
                    np.median([r["posterior_sd_delta"] for r in group])
                ),
            }
        )
    return out


def run_b0(
    *,
    config: Path,
    n_anatomies: int,
    n_steps: int,
    seed: int,
    observable: str,
    band_text: str,
    noise_stds: list[float],
    confounder_prior_scales: list[float],
    rcond: float,
) -> dict[str, Any]:
    cfg = load_config(config)
    sim_cfg = make_simulation_config(cfg)
    sim_cfg = replace(sim_cfg, n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = simulate_batch(sim_cfg, n_anatomies, rng)
    model = InverseModel.from_config(
        cfg,
        lead_field=samples[0].lead_field,
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    band = _parse_band(band_text)
    rows: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(samples):
        model.set_lead_field(sample.lead_field)
        if model.use_delays:
            model.set_distances(sample.distances)
        fim_unscaled = (
            compute_fim(
                model,
                sample,
                wrt="theta",
                observable=observable,  # type: ignore[arg-type]
                n_steps=n_steps,
                band=band,
                fs=fs,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        n_regions = int(sample.sc.shape[0])
        prior_precision = local_theta_prior_precision_diag(n_regions)
        theta_raw = _theta_raw_from_sample(sample)
        contrasts = _contrast_vectors(theta_raw)
        control_name, control_contrast, control_info = _best_named_conditional_coordinate(
            fim_unscaled,
            rcond=rcond,
        )

        for noise_std in noise_stds:
            fim_scaled = fim_unscaled / (noise_std * noise_std)
            for contrast_name, contrast in contrasts.items():
                direct_info = float(contrast @ (fim_scaled @ contrast))
                for prior_scale in confounder_prior_scales:
                    prior_matrix = confounder_scaled_prior_precision(
                        prior_precision,
                        contrast,
                        scale=prior_scale,
                    )
                    diag = laplace_contrast_diagnostic(
                        fim_scaled,
                        prior_matrix,
                        contrast,
                        rcond=rcond,
                    )
                    rows.append(
                        _diagnostic_row(
                            sample_index=sample_index,
                            noise_std=noise_std,
                            confounder_prior_scale=prior_scale,
                            contrast_name=contrast_name,
                            contrast_kind="candidate",
                            direct_info=direct_info,
                            diagnostic=diag,
                        )
                    )

            top_vec, top_eig = _top_fim_eigenvector(fim_scaled)
            controls = [
                (
                    control_name,
                    "positive_control_named_conditional",
                    control_contrast,
                    float(control_info["direct_info"]) / (noise_std * noise_std),
                    {
                        "control_coordinate_index": int(control_info["coordinate_index"]),
                        "control_conditional_over_direct": float(
                            control_info["conditional_over_direct"]
                        ),
                        "control_conditional_info_unscaled": float(
                            control_info["conditional_info"]
                        ),
                    },
                ),
                (
                    "sanity_check_top_fim_eigenvector",
                    "synthetic_algebra_sanity_check",
                    top_vec,
                    top_eig,
                    {},
                ),
            ]
            for control_name_i, control_kind, control_vec, direct_info_i, extra in controls:
                for prior_scale in confounder_prior_scales:
                    prior_matrix = confounder_scaled_prior_precision(
                        prior_precision,
                        control_vec,
                        scale=prior_scale,
                    )
                    diag = laplace_contrast_diagnostic(
                        fim_scaled,
                        prior_matrix,
                        control_vec,
                        rcond=rcond,
                    )
                    rows.append(
                        _diagnostic_row(
                            sample_index=sample_index,
                            noise_std=noise_std,
                            confounder_prior_scale=prior_scale,
                            contrast_name=control_name_i,
                            contrast_kind=control_kind,
                            direct_info=direct_info_i,
                            diagnostic=diag,
                            extra=extra,
                        )
                    )

    return {
        "config": str(config),
        "n_anatomies": int(n_anatomies),
        "n_steps": int(n_steps),
        "seed": int(seed),
        "observable": observable,
        "band": band_text,
        "noise_stds": [float(v) for v in noise_stds],
        "confounder_prior_scales": [float(v) for v in confounder_prior_scales],
        "fisher_noise_scaling": "fim_likelihood = J^T J / noise_std^2",
        "parameterization": (
            "F, prior precision, and contrasts are all in raw local-theta coordinates. "
            "Physical contrasts are delta-method gradients with respect to raw theta."
        ),
        "prior": "local theta block uses THETA_PRIOR_LOG_STD repeated by region",
        "confounder_prior_sweep": (
            "For each contrast c, Pi is decomposed into a rank-one target prior "
            "that preserves c^T Pi^-1 c plus an orthogonal confounder precision. "
            "confounder_prior_scale=0 keeps only the scalar target prior."
        ),
        "rows": rows,
        "summary": _summarize(rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-anatomies", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--noise-stds", default="0.025,0.05,0.1")
    parser.add_argument("--confounder-prior-scales", default="1,0.1,0.01,0")
    parser.add_argument("--rcond", type=float, default=1e-8)
    args = parser.parse_args(argv)

    if args.n_anatomies <= 0:
        raise ValueError("--n-anatomies must be positive")
    if args.n_steps <= 0:
        raise ValueError("--n-steps must be positive")
    noise_stds = parse_noise_stds(args.noise_stds)
    prior_scales = parse_prior_scales(args.confounder_prior_scales)
    out = run_b0(
        config=args.config,
        n_anatomies=args.n_anatomies,
        n_steps=args.n_steps,
        seed=args.seed,
        observable=args.observable,
        band_text=args.band,
        noise_stds=noise_stds,
        confounder_prior_scales=prior_scales,
        rcond=args.rcond,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
