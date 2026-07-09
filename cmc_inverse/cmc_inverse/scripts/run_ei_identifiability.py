"""RA2 audit step 1: which local E/I (microcircuit) parameters are identifiable from EEG?

RA2 targets inference of LOCAL microcircuit parameters (the neural-mass / Izhikevich
E/I parameters), not long-range FF/FB gains. The proposal's Q2 asks how sensitive
EEG is to microscale mechanisms generating an E/I imbalance. This script answers
that at the Fisher-information level on the neural-mass CMC proxy: it forms the
Jacobian of the EEG observable with respect to the local CMC parameter vector
theta = [tau_e, tau_i, H_e, H_i, g0..g8] per region (long-range coupling fixed at
ground truth), builds FIM = J^T J, and reports

  * effective rank of the local-parameter FIM (vs the R*13 parameter count),
  * the marginal Cramer-Rao bound for each E/I parameter family
    (tau_e, tau_i, H_e, H_i) -- which local parameters are recoverable,
  * the CRLB on a global E/I-balance contrast (+H_e, -H_i) -- the headline
    "how precisely can EEG pin the E/I balance" number.

The Jacobian is computed in forward mode (one jvp per parameter), which is fast
because the parameter count (R*13) is far below the CSD observable dimension.

Usage:
    python -m cmc_inverse.scripts.run_ei_identifiability \
        --config cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml \
        --output reports/ei_identifiability/ei.json \
        --n-anatomies 8 --n-steps 160 --band 1,45
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import (
    _PARAM_LOW,
    _PARAM_RANGE,
    N_PARAMS,
    constrain_params,
)
from cmc_inverse.evaluation.fisher_information import (
    _eeg_to_observable,
    _run_eeg_forward,
    identifiability_spectrum,
    marginal_crlb,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

P_TAU_E, P_TAU_I, P_H_E, P_H_I = 0, 1, 2, 3
P_G_I_TO_E = (4, 8, 11)  # inhibitory population -> excitatory population gains
P_G_E_TO_I = (7, 9, 12)  # excitatory population -> inhibitory population gains


def _as_float(value: Any) -> float:
    return float(value)


def _jacobian_fwd(fn, x):
    cols = []
    for i in range(x.numel()):
        v = torch.zeros_like(x)
        v[i] = 1.0
        _, jv = torch.autograd.functional.jvp(fn, x, v, strict=False)
        cols.append(jv.reshape(-1).detach())
    return torch.stack(cols, dim=1)  # [obs, P]


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("contrast vector must have a finite non-zero norm")
    return vec / norm


def _physical_derivative(raw: np.ndarray) -> np.ndarray:
    """Derivative of constrained CMC params with respect to raw params.

    The FIM is in raw coordinates. For physical ratio contrasts such as
    log(H_e / H_i), the contrast vector must be the gradient of the physical
    contrast with respect to those raw coordinates at the operating point.
    """
    rng = _PARAM_RANGE.detach().cpu().numpy().astype(np.float64)
    u = 1.0 / (1.0 + np.exp(-raw))
    return rng * u * (1.0 - u)


def _contrast_metrics(
    fim_np: np.ndarray,
    contrast: np.ndarray,
    *,
    rcond: float,
    estimability_tol: float,
) -> dict[str, float | bool | None]:
    """Evaluate direct and conditional information for a scalar contrast."""
    d = _unit_vector(contrast.astype(np.float64, copy=False))
    pinv = np.linalg.pinv(fim_np, rcond=rcond)
    direct_info = float(d @ fim_np @ d)
    residual = d - fim_np @ (pinv @ d)
    residual_norm = float(np.linalg.norm(residual))
    estimable = bool(residual_norm < estimability_tol)
    if estimable:
        crlb_var = max(float(d @ pinv @ d), 0.0)
        crlb_sd = float(np.sqrt(crlb_var))
        conditional_info = float(1.0 / crlb_var) if crlb_var > 0.0 else float("inf")
    else:
        crlb_sd = None
        conditional_info = 0.0
    ratio = conditional_info / direct_info if direct_info > 1e-30 else 0.0
    return {
        "direct_info": direct_info,
        "conditional_info": conditional_info,
        "conditional_over_direct": ratio,
        "estimability_residual_norm": residual_norm,
        "estimable": estimable,
        "crlb_sd_when_estimable": crlb_sd,
    }


def _summarize_contrast(
    rows: list[dict[str, float | bool | None]],
) -> dict[str, float | None]:
    crlbs = [
        _as_float(row["crlb_sd_when_estimable"])
        for row in rows
        if row["crlb_sd_when_estimable"] is not None
    ]
    return {
        "direct_info_median": _as_float(np.median([r["direct_info"] for r in rows])),
        "conditional_info_median": _as_float(np.median([r["conditional_info"] for r in rows])),
        "conditional_over_direct_median": _as_float(
            np.median([r["conditional_over_direct"] for r in rows])
        ),
        "estimability_residual_norm_median": _as_float(
            np.median([r["estimability_residual_norm"] for r in rows])
        ),
        "fraction_estimable": _as_float(
            np.mean([1.0 if bool(r["estimable"]) else 0.0 for r in rows])
        ),
        "crlb_sd_median_when_estimable": _as_float(np.median(crlbs)) if crlbs else None,
    }


def _idx(region: int, param_idx: int) -> int:
    return region * N_PARAMS + param_idx


def _global_raw_difference(
    n_params: int,
    n_regions: int,
    positive: tuple[int, ...],
    negative: tuple[int, ...],
) -> np.ndarray:
    d = np.zeros(n_params, dtype=np.float64)
    for region in range(n_regions):
        for param_idx in positive:
            d[_idx(region, param_idx)] += 1.0 / max(len(positive), 1)
        for param_idx in negative:
            d[_idx(region, param_idx)] -= 1.0 / max(len(negative), 1)
    return d


def _global_log_ratio(
    raw_flat: np.ndarray,
    phys_flat: np.ndarray,
    n_regions: int,
    numerator: tuple[int, ...],
    denominator: tuple[int, ...],
) -> np.ndarray:
    d = np.zeros(raw_flat.size, dtype=np.float64)
    deriv = _physical_derivative(raw_flat.reshape(n_regions, N_PARAMS)).reshape(-1)
    for region in range(n_regions):
        for param_idx in numerator:
            j = _idx(region, param_idx)
            d[j] += deriv[j] / max(float(phys_flat[j]), 1e-30) / max(len(numerator), 1)
        for param_idx in denominator:
            j = _idx(region, param_idx)
            d[j] -= deriv[j] / max(float(phys_flat[j]), 1e-30) / max(len(denominator), 1)
    return d


def _regional_log_ratio(
    raw_flat: np.ndarray,
    phys_flat: np.ndarray,
    n_regions: int,
    numerator: tuple[int, ...],
    denominator: tuple[int, ...],
    region: int,
) -> np.ndarray:
    d = np.zeros(raw_flat.size, dtype=np.float64)
    deriv = _physical_derivative(raw_flat.reshape(n_regions, N_PARAMS)).reshape(-1)
    for param_idx in numerator:
        j = _idx(region, param_idx)
        d[j] += deriv[j] / max(float(phys_flat[j]), 1e-30) / max(len(numerator), 1)
    for param_idx in denominator:
        j = _idx(region, param_idx)
        d[j] -= deriv[j] / max(float(phys_flat[j]), 1e-30) / max(len(denominator), 1)
    return d


def _contrast_vectors(
    theta_raw: np.ndarray,
    params_phys: np.ndarray,
    n_regions: int,
) -> dict[str, np.ndarray]:
    n_params = theta_raw.size
    phys_flat = params_phys.reshape(-1).astype(np.float64, copy=False)
    raw_flat = theta_raw.astype(np.float64, copy=False)
    return {
        "global_raw_H_e_minus_H_i": _global_raw_difference(
            n_params, n_regions, (P_H_E,), (P_H_I,)
        ),
        "global_log_H_e_over_H_i": _global_log_ratio(
            raw_flat, phys_flat, n_regions, (P_H_E,), (P_H_I,)
        ),
        "global_raw_tau_e_minus_tau_i": _global_raw_difference(
            n_params, n_regions, (P_TAU_E,), (P_TAU_I,)
        ),
        "global_log_tau_e_over_tau_i": _global_log_ratio(
            raw_flat, phys_flat, n_regions, (P_TAU_E,), (P_TAU_I,)
        ),
        "global_raw_E_to_I_minus_I_to_E_gains": _global_raw_difference(
            n_params, n_regions, P_G_E_TO_I, P_G_I_TO_E
        ),
        "global_log_E_to_I_over_I_to_E_gains": _global_log_ratio(
            raw_flat, phys_flat, n_regions, P_G_E_TO_I, P_G_I_TO_E
        ),
    }


def _pad_contrast(contrast: np.ndarray, n_total: int) -> np.ndarray:
    """Pad a local-parameter contrast with zeros for nuisance coordinates."""
    if contrast.size > n_total:
        raise ValueError(f"contrast length {contrast.size} exceeds FIM dimension {n_total}")
    if contrast.size == n_total:
        return contrast
    out = np.zeros(n_total, dtype=np.float64)
    out[: contrast.size] = contrast
    return out


def _regional_contrast_vectors(
    theta_raw: np.ndarray,
    params_phys: np.ndarray,
    n_regions: int,
) -> dict[str, list[np.ndarray]]:
    phys_flat = params_phys.reshape(-1).astype(np.float64, copy=False)
    raw_flat = theta_raw.astype(np.float64, copy=False)
    return {
        "regional_log_H_e_over_H_i": [
            _regional_log_ratio(raw_flat, phys_flat, n_regions, (P_H_E,), (P_H_I,), r)
            for r in range(n_regions)
        ],
        "regional_log_tau_e_over_tau_i": [
            _regional_log_ratio(raw_flat, phys_flat, n_regions, (P_TAU_E,), (P_TAU_I,), r)
            for r in range(n_regions)
        ],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-anatomies", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    p.add_argument("--band", default="1,45")
    p.add_argument("--rcond", type=float, default=1e-8)
    p.add_argument("--estimability-tol", type=float, default=1e-4)
    p.add_argument(
        "--coupling-nuisance",
        default="fixed",
        choices=["fixed", "global_scale"],
        help=(
            "'fixed' differentiates only local CMC parameters. 'global_scale' "
            "adds eta_ff, eta_fb nuisance coordinates where effective coupling "
            "is exp(eta_*) times the true FF/FB matrix."
        ),
    )
    args = p.parse_args(argv)
    band = None
    if args.band != "broadband":
        lo, hi = (float(x) for x in args.band.split(","))
        band = (lo, hi)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, args.n_anatomies, rng)
    model = InverseModel.from_config(
        cfg, lead_field=samples[0].lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    low, rng_p = _PARAM_LOW, _PARAM_RANGE

    ranks, ei_sd = [], []
    per_param = {n: [] for n in ["tau_e", "tau_i", "H_e", "H_i"]}
    global_contrast_rows: dict[str, list[dict[str, float | bool | None]]] = {}
    regional_contrast_rows: dict[str, list[list[dict[str, float | bool | None]]]] = {}
    for s in samples:
        R = int(s.sc.shape[0])
        model.set_lead_field(s.lead_field)
        if model.use_delays:
            model.set_distances(s.distances)
        params = s.params.float()
        x0 = s.trajectory[0].float()
        dist = s.distances if model.use_delays else None
        g_ff, g_fb = s.g_ff.float(), s.g_fb.float()  # long-range coupling fixed

        # raw (unconstrained) coordinates of the true local parameters
        u = ((params - low) / rng_p).clamp(1e-4, 1 - 1e-4)
        theta0 = torch.log(u / (1 - u)).reshape(-1).detach().clone().requires_grad_(True)
        local_n_params = int(theta0.numel())

        if args.coupling_nuisance == "global_scale":
            param0 = (
                torch.cat([theta0.detach(), torch.zeros(2, dtype=theta0.dtype)])
                .detach()
                .clone()
                .requires_grad_(True)
            )

            def obs(tv):
                theta_local = tv[:local_n_params]
                eta_ff = tv[local_n_params]
                eta_fb = tv[local_n_params + 1]
                p_phys = constrain_params(theta_local.reshape(R, N_PARAMS))
                eeg = _run_eeg_forward(
                    g_ff * torch.exp(eta_ff),
                    g_fb * torch.exp(eta_fb),
                    x0,
                    p_phys,
                    model.simulator,
                    model.forward_model,
                    args.n_steps,
                    dist,
                )
                return _eeg_to_observable(eeg, args.observable, band=band, fs=fs)

        else:
            param0 = theta0

            def obs(tv):
                p_phys = constrain_params(tv.reshape(R, N_PARAMS))
                eeg = _run_eeg_forward(
                    g_ff,
                    g_fb,
                    x0,
                    p_phys,
                    model.simulator,
                    model.forward_model,
                    args.n_steps,
                    dist,
                )
                return _eeg_to_observable(eeg, args.observable, band=band, fs=fs)

        J = _jacobian_fwd(obs, param0)
        fim = J.T @ J
        fim_np = fim.numpy()
        ranks.append(int(identifiability_spectrum(fim)["rank"]))

        # Per-parameter: DIRECT Fisher info (FIM diagonal) and CONDITIONAL info
        # after marginalizing all other params (Schur complement). Conditional ~ 0
        # => degenerate/unidentifiable (NOT the inverted pinv-CRLB=0 artifact).
        for name, p_idx in [
            ("tau_e", P_TAU_E),
            ("tau_i", P_TAU_I),
            ("H_e", P_H_E),
            ("H_i", P_H_I),
        ]:
            idx = [r * N_PARAMS + p_idx for r in range(R)]
            mc = marginal_crlb(fim, target_indices=idx, rcond=args.rcond)
            direct = mc["direct_fii"].clamp(min=0).numpy()
            cond = mc["conditional_info"].clamp(min=0).numpy()
            # fraction of direct information that survives marginalization
            ratio = np.median(cond / np.clip(direct, 1e-30, None))
            per_param[name].append(float(np.median(ratio)))

        theta_raw_np = theta0.detach().cpu().numpy().astype(np.float64, copy=False)
        params_phys_np = params.detach().cpu().numpy().astype(np.float64, copy=False)
        for name, contrast in _contrast_vectors(theta_raw_np, params_phys_np, R).items():
            contrast_eval = _pad_contrast(contrast, fim_np.shape[0])
            metrics = _contrast_metrics(
                fim_np,
                contrast_eval,
                rcond=args.rcond,
                estimability_tol=args.estimability_tol,
            )
            global_contrast_rows.setdefault(name, []).append(metrics)
            if name == "global_raw_H_e_minus_H_i":
                ei_sd.append(
                    {
                        "fisher_along_ei": metrics["direct_info"],
                        "estimable": metrics["estimable"],
                        "crlb_sd": metrics["crlb_sd_when_estimable"],
                    }
                )

        regional_vectors = _regional_contrast_vectors(theta_raw_np, params_phys_np, R)
        for name, vectors in regional_vectors.items():
            if name not in regional_contrast_rows:
                regional_contrast_rows[name] = [[] for _ in range(R)]
            for region, contrast in enumerate(vectors):
                contrast_eval = _pad_contrast(contrast, fim_np.shape[0])
                regional_contrast_rows[name][region].append(
                    _contrast_metrics(
                        fim_np,
                        contrast_eval,
                        rcond=args.rcond,
                        estimability_tol=args.estimability_tol,
                    )
                )

    fisher_vals = [e["fisher_along_ei"] for e in ei_sd]
    frac_estimable = float(np.mean([e["estimable"] for e in ei_sd]))
    finite_crlb = [e["crlb_sd"] for e in ei_sd if e["crlb_sd"] is not None]
    global_contrasts = {
        name: _summarize_contrast(rows) for name, rows in global_contrast_rows.items()
    }
    regional_contrasts = {
        name: {
            "regions": [_summarize_contrast(rows) for rows in by_region],
            "fraction_estimable_by_region": [
                _as_float(np.mean([1.0 if bool(r["estimable"]) else 0.0 for r in rows]))
                for rows in by_region
            ],
        }
        for name, by_region in regional_contrast_rows.items()
    }
    out = {
        "config": str(args.config),
        "n_anatomies": args.n_anatomies,
        "n_steps": args.n_steps,
        "seed": args.seed,
        "observable": args.observable,
        "band": args.band,
        "coupling_nuisance": args.coupling_nuisance,
        "n_local_params": int(N_PARAMS * R),
        "n_coupling_nuisance": 2 if args.coupling_nuisance == "global_scale" else 0,
        "n_params": int(fim_np.shape[0]),
        "rcond": args.rcond,
        "estimability_tol": args.estimability_tol,
        "effective_rank_median": float(np.median(ranks)),
        "per_parameter_conditional_over_direct_info_median": {
            k: float(np.median(v)) for k, v in per_param.items()
        },
        "ei_balance_contrast": {
            "fisher_along_median": float(np.median(fisher_vals)),
            "fraction_estimable": frac_estimable,
            "crlb_sd_median_when_estimable": (
                float(np.median(finite_crlb)) if finite_crlb else None
            ),
        },
        "global_contrasts": global_contrasts,
        "regional_contrasts": regional_contrasts,
        "note": "per-parameter value = median(conditional/direct Fisher info) across regions: "
        "~1 = cleanly identifiable, ~0 = degenerate after marginalizing other params. "
        "E/I contrast (+H_e,-H_i): fisher_along = direct info along the axis (higher=more "
        "sensitive); estimable = lies in range(FIM). global_contrasts use unit-normalized "
        "raw-coordinate contrast vectors; log-ratio contrasts are gradients of physical "
        "log-ratios with respect to raw coordinates at the operating point. "
        "coupling_nuisance='fixed' keeps long-range coupling fixed at truth; "
        "'global_scale' marginalizes eta_ff/eta_fb log-scales as nuisance coordinates.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
