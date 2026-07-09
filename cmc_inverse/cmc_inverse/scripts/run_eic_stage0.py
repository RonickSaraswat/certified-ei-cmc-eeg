"""Stage-0 effective identifiable coordinate (EIC) of named E/I contrasts.

This is the smallest decisive experiment of the certified-estimator program
(memo: ``STAGE0_CERTIFIED_ESTIMATOR_MEMO_20260703.md``). It writes no model,
trains nothing, and fits no MAP. It recomputes one deterministic raw-theta FIM at
the anchored setting and does dense linear algebra to answer, for each designated
interpretable contrast ``c``:

  * ``rho``          = ||P_S c|| / ||c||        (K1: energy of c inside the
                                                  data-identified subspace S)
  * ``d_star``       = P_S c / ||P_S c||         (the effective coordinate)
  * ``kappa_dstar``  = scale=0 contraction of d* (K2: is d* itself identified?)
  * ``crlb_sd_raw``  = sqrt(d*^T (F+Pi)^-1 d*)    (full-prior posterior SD of phi_eff)
  * named physical loadings of d* and of the discarded residual (I-P_S)c.

The identifiable subspace ``S`` is defined *by the contraction instrument*, not by
an eigenvalue cutoff:  S = span{ v_i : kappa(v_i; sigma) <= kappa_star }, where the
v_i are raw-theta FIM eigenvectors and kappa is the target-only (confounder-free)
scale=0 Laplace contraction the project already trusts. This deliberately avoids
the Euclidean rcond trap flagged in the memo's Objection 2; the anti-tautology
check kappa(d*) <= kappa_star is verified separately, not assumed.

Pre-registered kill criteria (verdict is on the PRIMARY raw-theta definition):
  * kill_K1 if rho < rho_min
  * kill_K2 if kappa(d*) > kappa_star
  * survive iff rho >= rho_min AND kappa(d*) <= kappa_star.

A prior-whitened robustness variant (rho_whitened, using M = Pi^-1/2 F Pi^-1/2 and
the data-to-prior information ratio s_k) is reported alongside but does NOT drive
the verdict, to keep the decision matched to pre-registration.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.evaluation.estimable_directions import (
    parameter_energy_by_name,
    parameter_labels,
    physical_delta_from_raw_direction,
    physical_template_vectors,
    raw_contrast_from_physical_template,
    top_abs_loadings,
)
from cmc_inverse.evaluation.fisher_information import (
    compute_fim,
    theta_observable_at_raw,
)
from cmc_inverse.evaluation.prior_collapse import (
    confounder_scaled_prior_precision,
    laplace_contrast_diagnostic,
    local_theta_prior_precision_diag,
    raw_physical_derivative,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.run_estimable_direction_naming import (
    _apply_lead_field_reference,
    _flat_observable_std,
    _lead_field_numpy,
    _parse_band,
    _tensor_lead_field,
    _theta_raw_from_sample,
)
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

DEFAULT_CONTRASTS: tuple[str, ...] = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)


def _sorted_psd_eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending symmetric eigendecomposition with negatives clipped to zero."""

    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    return eigvals, eigvecs[:, order]


def build_anchor_fim(
    *,
    config: Path,
    seed: int,
    n_anatomies: int,
    n_steps: int,
    observable: str,
    band_text: str,
    lead_field_reference: str,
    anatomy_index: int = 0,
) -> dict[str, Any]:
    """Reconstruct the anchored raw-theta FIM exactly as the certificate does.

    This mirrors ``run_estimable_direction_naming.run_analysis``. With the default
    ``anatomy_index=0`` and ``n_anatomies=1`` the FIM is bit-for-bit the object
    behind the accepted certificate-vs-B3 comparison; larger ``n_anatomies`` with a
    non-zero ``anatomy_index`` selects a distinct anatomy from the same seeded batch
    for robustness sweeps (``sample[0]`` is invariant to the batch size).
    """

    cfg = load_config(config)
    sim_cfg = make_simulation_config(cfg)
    sim_cfg = replace(sim_cfg, n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = simulate_batch(sim_cfg, n_anatomies, rng)
    if not 0 <= anatomy_index < len(samples):
        raise ValueError(
            f"anatomy_index {anatomy_index} out of range for {len(samples)} anatomies"
        )
    sample = samples[anatomy_index]

    lead_field_np = _apply_lead_field_reference(
        _lead_field_numpy(sample.lead_field),
        reference=lead_field_reference,
    )
    model = InverseModel.from_config(
        cfg,
        lead_field=_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype),
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    model.eval()
    model.set_lead_field(_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype))
    if model.use_delays:
        model.set_distances(sample.distances)

    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    band = _parse_band(band_text)
    theta_raw = _theta_raw_from_sample(sample)  # [R, 13]

    with torch.no_grad():
        clean_observable = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=torch.as_tensor(
                theta_raw.reshape(-1),
                dtype=sample.params.dtype,
                device=sample.params.device,
            ),
            observable=observable,  # type: ignore[arg-type]
            n_steps=n_steps,
            band=band,
            fs=fs,
        )
    signal_std = _flat_observable_std(clean_observable)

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
    return {
        "fim_unscaled": fim_unscaled,
        "theta_raw": theta_raw,
        "n_regions": n_regions,
        "signal_std": float(signal_std),
    }


def eigendirection_scale0_contractions(
    fim_scaled: np.ndarray,
    prior_diag: np.ndarray,
    eigvecs: np.ndarray,
    *,
    rcond: float,
) -> np.ndarray:
    """Target-only scale=0 contraction kappa(v_i; sigma) for each eigenvector."""

    contractions = np.empty(eigvecs.shape[1], dtype=np.float64)
    for idx in range(eigvecs.shape[1]):
        v = eigvecs[:, idx].astype(np.float64, copy=False)
        prior_matrix = confounder_scaled_prior_precision(prior_diag, v, scale=0.0)
        diag = laplace_contrast_diagnostic(fim_scaled, prior_matrix, v, rcond=rcond)
        contractions[idx] = float(diag.contraction_ratio)
    return contractions


def contrast_scale0_contraction(
    fim_scaled: np.ndarray,
    prior_diag: np.ndarray,
    contrast: np.ndarray,
    *,
    rcond: float,
) -> float:
    """Target-only scale=0 contraction of an arbitrary raw-theta direction."""

    prior_matrix = confounder_scaled_prior_precision(prior_diag, contrast, scale=0.0)
    diag = laplace_contrast_diagnostic(fim_scaled, prior_matrix, contrast, rcond=rcond)
    return float(diag.contraction_ratio)


def _orthonormal_columns(matrix: np.ndarray, *, rcond: float) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, sv, _ = np.linalg.svd(mat, full_matrices=False)
    max_sv = float(sv[0]) if sv.size else 0.0
    if max_sv <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    return u[:, sv > (float(rcond) * max_sv)]


# Named single-parameter and gain-group physical templates used only to report the
# *physical identity* of d* (Jacobian-invariant sanity read, not a verdict driver).
_IDENTITY_TEMPLATES: tuple[str, ...] = (
    "global_tau_e",
    "global_tau_i",
    "global_H_e",
    "global_H_i",
    "global_E_to_I_gains",
    "global_I_to_E_gains",
    "global_E_to_E_gains",
)


def run_eic(
    *,
    config: Path,
    seed: int,
    n_anatomies: int,
    n_steps: int,
    observable: str,
    band_text: str,
    sigma: float,
    kappa_star: float,
    rho_min: float,
    contrasts: tuple[str, ...],
    lead_field_reference: str,
    rcond: float,
    anatomy_index: int = 0,
) -> dict[str, Any]:
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not 0.0 < kappa_star < 1.0:
        raise ValueError(f"kappa_star must be in (0, 1), got {kappa_star}")
    if not 0.0 <= rho_min <= 1.0:
        raise ValueError(f"rho_min must be in [0, 1], got {rho_min}")

    anchor = build_anchor_fim(
        config=config,
        seed=seed,
        n_anatomies=n_anatomies,
        n_steps=n_steps,
        observable=observable,
        band_text=band_text,
        lead_field_reference=lead_field_reference,
        anatomy_index=anatomy_index,
    )
    fim_unscaled: np.ndarray = anchor["fim_unscaled"]
    theta_raw: np.ndarray = anchor["theta_raw"]
    n_regions: int = anchor["n_regions"]
    n_params = int(fim_unscaled.shape[0])
    labels = parameter_labels(n_regions)

    fim_scaled = fim_unscaled / (sigma * sigma)
    prior_diag = local_theta_prior_precision_diag(n_regions)

    # --- Primary subspace S: raw-theta eigen-directions selected by contraction ---
    eigvals, eigvecs = _sorted_psd_eig(fim_scaled)
    eig_kappa = eigendirection_scale0_contractions(
        fim_scaled, prior_diag, eigvecs, rcond=rcond
    )
    in_S = eig_kappa <= kappa_star
    basis_S = eigvecs[:, in_S]  # [p, |S|], orthonormal columns
    n_S = int(basis_S.shape[1])

    # --- Prior-whitened robustness subspace (data-to-prior info ratio s_k) ---
    pi_sqrt = np.sqrt(prior_diag)
    pi_inv_sqrt = 1.0 / pi_sqrt
    m_matrix = (pi_inv_sqrt[:, None] * fim_scaled) * pi_inv_sqrt[None, :]
    s_vals, q_vecs = _sorted_psd_eig(m_matrix)
    tau = kappa_star / (1.0 - kappa_star)  # s_k >= tau  <=>  1/(1+s_k) <= kappa_star
    in_Sw = s_vals >= tau
    basis_Sw = q_vecs[:, in_Sw]
    n_Sw = int(basis_Sw.shape[1])

    templates = physical_template_vectors(n_regions)
    physical_deriv = physical_delta_from_raw_direction  # alias for clarity

    # Jacobian-consistent physical estimable subspace: delta-map the S eigenvectors
    # into physical perturbation coordinates and orthonormalize. Projecting a
    # physical template onto this basis is invariant to the raw-theta softplus
    # weighting, so it cannot relabel a single identifiable parameter as a contrast.
    deriv_flat = raw_physical_derivative(theta_raw).reshape(-1)
    physical_modes_S = deriv_flat[:, None] * basis_S if n_S > 0 else basis_S
    physical_basis_S = _orthonormal_columns(physical_modes_S, rcond=rcond)

    # Raw single-parameter identity templates for reporting d*'s physical identity.
    identity_raw: dict[str, np.ndarray] = {}
    for name in _IDENTITY_TEMPLATES:
        if name not in templates:
            continue
        vec = raw_contrast_from_physical_template(theta_raw, templates[name])
        identity_raw[name] = vec / max(float(np.linalg.norm(vec)), 1e-300)

    rows: list[dict[str, Any]] = []
    for name in contrasts:
        if name not in templates:
            raise ValueError(f"unknown contrast template {name!r}")
        c_raw = raw_contrast_from_physical_template(theta_raw, templates[name])
        c_norm = float(np.linalg.norm(c_raw))
        if c_norm <= 0.0:
            raise ValueError(f"contrast {name!r} maps to a zero raw vector")

        # Primary (raw-theta Euclidean) projection onto S.
        if n_S > 0:
            proj = basis_S @ (basis_S.T @ c_raw)
        else:
            proj = np.zeros_like(c_raw)
        proj_norm = float(np.linalg.norm(proj))
        rho = proj_norm / c_norm

        # Jacobian-invariant physical-space projection of the contrast onto S.
        c_phys = templates[name]
        c_phys_norm = float(np.linalg.norm(c_phys))
        if physical_basis_S.shape[1] > 0 and c_phys_norm > 0.0:
            proj_phys = physical_basis_S @ (physical_basis_S.T @ c_phys)
            rho_physical = float(np.linalg.norm(proj_phys) / c_phys_norm)
        else:
            rho_physical = 0.0

        if proj_norm > 0.0:
            d_star = proj / proj_norm
            kappa_dstar = contrast_scale0_contraction(
                fim_scaled, prior_diag, d_star, rcond=rcond
            )
            crlb = laplace_contrast_diagnostic(
                fim_scaled, prior_diag, d_star, rcond=rcond
            )
            crlb_sd_raw = float(np.sqrt(max(crlb.posterior_variance, 0.0)))
            prior_sd_raw = float(np.sqrt(max(crlb.prior_variance, 0.0)))
            d_star_phys = physical_deriv(theta_raw, d_star)
            residual = c_raw - proj
            d_star_loadings = top_abs_loadings(d_star_phys, labels, top_k=6)
            residual_loadings = top_abs_loadings(
                physical_deriv(theta_raw, residual)
                if float(np.linalg.norm(residual)) > 0.0
                else residual,
                labels,
                top_k=6,
            )
            d_star_energy_raw = parameter_energy_by_name(d_star, n_regions)
            d_star_energy_phys = parameter_energy_by_name(d_star_phys, n_regions)
            # Physical identity of d*: |cos| with each named single-parameter axis.
            physical_identity: list[dict[str, Any]] = [
                {"axis": nm, "abs_cosine": abs(float(d_star @ vec))}
                for nm, vec in identity_raw.items()
            ]
            physical_identity.sort(
                key=lambda item: float(item["abs_cosine"]), reverse=True
            )
        else:
            d_star = np.zeros_like(c_raw)
            kappa_dstar = 1.0
            crlb_sd_raw = float("nan")
            prior_sd_raw = float("nan")
            d_star_loadings = []
            residual_loadings = []
            d_star_energy_raw = {}
            d_star_energy_phys = {}
            physical_identity = []

        # Whitened robustness rho (does not drive the verdict).
        b_white = pi_inv_sqrt * c_raw
        b_white_norm = float(np.linalg.norm(b_white))
        if n_Sw > 0 and b_white_norm > 0.0:
            proj_w = basis_Sw @ (basis_Sw.T @ b_white)
            rho_white = float(np.linalg.norm(proj_w) / b_white_norm)
        else:
            rho_white = 0.0

        # Contraction of the *raw target contrast itself* (for context: expect ~1).
        kappa_c = contrast_scale0_contraction(fim_scaled, prior_diag, c_raw, rcond=rcond)

        # Pre-registered raw-theta verdict (drives the nominal decision).
        if rho < rho_min:
            verdict = "kill_K1"
        elif kappa_dstar > kappa_star:
            verdict = "kill_K2"
        else:
            verdict = "survive"

        # Jacobian-invariant verdict: the contrast must survive as a *physical*
        # object, and d* must actually be a contrast (not a single named axis).
        top_axis = physical_identity[0] if physical_identity else None
        is_single_axis = bool(top_axis and float(top_axis["abs_cosine"]) >= 0.9)
        if rho_physical < rho_min:
            verdict_physical = "kill_K1_physical"
        elif kappa_dstar > kappa_star:
            verdict_physical = "kill_K2"
        elif is_single_axis:
            verdict_physical = "collapses_to_single_axis"
        else:
            verdict_physical = "survive"

        rows.append(
            {
                "contrast": name,
                "rho": float(rho),
                "rho_squared": float(rho * rho),
                "rho_whitened": float(rho_white),
                "rho_physical": float(rho_physical),
                "kappa_dstar": float(kappa_dstar),
                "kappa_contrast_raw": float(kappa_c),
                "crlb_sd_raw": crlb_sd_raw,
                "prior_sd_raw": prior_sd_raw,
                "crlb_over_prior_sd": (
                    float(crlb_sd_raw / prior_sd_raw)
                    if prior_sd_raw and np.isfinite(crlb_sd_raw)
                    else float("nan")
                ),
                "verdict": verdict,
                "verdict_physical": verdict_physical,
                "dstar_physical_identity": physical_identity,
                "dstar_top_loadings": d_star_loadings,
                "residual_top_loadings": residual_loadings,
                "dstar_param_energy_raw": d_star_energy_raw,
                "dstar_param_energy_physical": d_star_energy_phys,
            }
        )

    rows_sorted = sorted(rows, key=lambda r: float(r["rho_physical"]), reverse=True)
    survivors = [r for r in rows_sorted if r["verdict"] == "survive"]
    survivors_physical = [
        r for r in rows_sorted if r["verdict_physical"] == "survive"
    ]
    overall = (
        "survive" if survivors else ("all_kill" if rows_sorted else "no_contrasts")
    )
    overall_physical = (
        "survive"
        if survivors_physical
        else ("all_kill" if rows_sorted else "no_contrasts")
    )
    stage1_primary = survivors[0]["contrast"] if survivors else None
    stage1_primary_physical = (
        survivors_physical[0]["contrast"] if survivors_physical else None
    )

    return {
        "meta": {
            "script": "run_eic_stage0.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": str(config),
            "seed": int(seed),
            "n_anatomies": int(n_anatomies),
            "n_steps": int(n_steps),
            "observable": observable,
            "band": band_text,
            "lead_field_provider": "sample",
            "lead_field_reference": lead_field_reference,
            "sigma": float(sigma),
            "observable_signal_std": float(anchor["signal_std"]),
            "anatomy_index": int(anatomy_index),
            "kappa_star": float(kappa_star),
            "rho_min": float(rho_min),
            "rcond": float(rcond),
            "n_params": n_params,
            "n_regions": n_regions,
        },
        "subspace": {
            "n_identified_primary": n_S,
            "n_identified_whitened": n_Sw,
            "kappa_star": float(kappa_star),
            "whitened_s_threshold": float(tau),
            "fim_top_eigenvalues_scaled": eigvals[: min(12, n_params)].tolist(),
            "eig_kappa_sorted_head": eig_kappa[: min(12, n_params)].tolist(),
            "whitened_s_head": s_vals[: min(12, n_params)].tolist(),
        },
        "verdict_overall": overall,
        "verdict_overall_physical": overall_physical,
        "stage1_primary": stage1_primary,
        "stage1_primary_physical": stage1_primary_physical,
        "rows": rows_sorted,
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "contrast",
        "rho",
        "rho_physical",
        "rho_whitened",
        "kappa_dstar",
        "kappa_contrast_raw",
        "crlb_sd_raw",
        "prior_sd_raw",
        "crlb_over_prior_sd",
        "verdict",
        "verdict_physical",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("cmc_inverse/configs/small_synthetic.yaml")
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-anatomies", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--sigma", type=float, default=0.7587576866149902)
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--rho-min", type=float, default=0.5)
    parser.add_argument(
        "--lead-field-reference", default="none", choices=["none", "common-average"]
    )
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument("--contrasts", nargs="+", default=list(DEFAULT_CONTRASTS))
    parser.add_argument(
        "--robustness-anatomies",
        type=int,
        default=1,
        help=(
            "If >1, after the anchor (anatomy 0) also evaluate anatomies 1..K-1 from "
            "the same seeded batch and write a verdict-stability summary."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.robustness_anatomies < 1:
        raise ValueError("--robustness-anatomies must be >= 1")
    batch_size = max(int(args.n_anatomies), int(args.robustness_anatomies))

    result = run_eic(
        config=args.config,
        seed=args.seed,
        n_anatomies=args.n_anatomies,
        n_steps=args.n_steps,
        observable=args.observable,
        band_text=args.band,
        sigma=args.sigma,
        kappa_star=args.kappa_star,
        rho_min=args.rho_min,
        contrasts=tuple(args.contrasts),
        lead_field_reference=args.lead_field_reference,
        rcond=args.rcond,
        anatomy_index=0,
    )

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eic_stage0_rows.json").write_text(
        json.dumps(result, indent=2, allow_nan=True)
    )
    _write_csv(result["rows"], out_dir / "eic_stage0_rows.csv")

    meta = result["meta"]
    sub = result["subspace"]
    print("=" * 78)
    print("EIC Stage-0  —  effective identifiable coordinate of named E/I contrasts")
    print("=" * 78)
    print(
        f"anchor: seed={meta['seed']} n={meta['n_anatomies']} n_steps={meta['n_steps']} "
        f"sigma={meta['sigma']:.6f}  p={meta['n_params']}  R={meta['n_regions']}"
    )
    print(
        f"identified subspace |S|={sub['n_identified_primary']}/{meta['n_params']} "
        f"(kappa*={meta['kappa_star']})  whitened |S_w|={sub['n_identified_whitened']}"
    )
    print("-" * 78)
    header = (
        f"{'contrast':<34}{'rho_raw':>8}{'rho_phys':>9}{'k(d*)':>8}"
        f"  d*identity        verdict_physical"
    )
    print(header)
    for row in result["rows"]:
        ident = row["dstar_physical_identity"]
        ident_str = (
            f"{ident[0]['axis'].replace('global_',''):<12}{ident[0]['abs_cosine']:.2f}"
            if ident
            else "-"
        )
        print(
            f"{row['contrast']:<34}{row['rho']:>8.3f}{row['rho_physical']:>9.3f}"
            f"{row['kappa_dstar']:>8.3f}  {ident_str:<17} {row['verdict_physical']}"
        )
    print("-" * 78)
    print(
        f"RAW verdict: {result['verdict_overall']} (stage1={result['stage1_primary']})  |  "
        f"JACOBIAN-INVARIANT: {result['verdict_overall_physical']} "
        f"(stage1={result['stage1_primary_physical']})"
    )
    print(f"wrote {out_dir / 'eic_stage0_rows.json'}")
    print(f"wrote {out_dir / 'eic_stage0_rows.csv'}")

    if args.robustness_anatomies > 1:
        per_anatomy: list[dict[str, Any]] = [
            {
                "anatomy_index": 0,
                "rows": {
                    r["contrast"]: {
                        "rho_physical": r["rho_physical"],
                        "kappa_dstar": r["kappa_dstar"],
                        "verdict_physical": r["verdict_physical"],
                        "dstar_top_axis": (
                            r["dstar_physical_identity"][0]
                            if r["dstar_physical_identity"]
                            else None
                        ),
                    }
                    for r in result["rows"]
                },
            }
        ]
        for idx in range(1, int(args.robustness_anatomies)):
            res_i = run_eic(
                config=args.config,
                seed=args.seed,
                n_anatomies=batch_size,
                n_steps=args.n_steps,
                observable=args.observable,
                band_text=args.band,
                sigma=args.sigma,
                kappa_star=args.kappa_star,
                rho_min=args.rho_min,
                contrasts=tuple(args.contrasts),
                lead_field_reference=args.lead_field_reference,
                rcond=args.rcond,
                anatomy_index=idx,
            )
            per_anatomy.append(
                {
                    "anatomy_index": idx,
                    "rows": {
                        r["contrast"]: {
                            "rho_physical": r["rho_physical"],
                            "kappa_dstar": r["kappa_dstar"],
                            "verdict_physical": r["verdict_physical"],
                            "dstar_top_axis": (
                                r["dstar_physical_identity"][0]
                                if r["dstar_physical_identity"]
                                else None
                            ),
                        }
                        for r in res_i["rows"]
                    },
                }
            )

        # Per-contrast stability summary across anatomies.
        stability: dict[str, Any] = {}
        for name in args.contrasts:
            rho_phys_vals = [a["rows"][name]["rho_physical"] for a in per_anatomy]
            verdicts = [a["rows"][name]["verdict_physical"] for a in per_anatomy]
            stability[name] = {
                "rho_physical_min": float(np.min(rho_phys_vals)),
                "rho_physical_median": float(np.median(rho_phys_vals)),
                "rho_physical_max": float(np.max(rho_phys_vals)),
                "verdicts_physical": verdicts,
                "verdict_stable": len(set(verdicts)) == 1,
            }
        robustness = {
            "n_anatomies_evaluated": int(args.robustness_anatomies),
            "seed": int(args.seed),
            "per_anatomy": per_anatomy,
            "stability": stability,
        }
        (out_dir / "eic_stage0_robustness.json").write_text(
            json.dumps(robustness, indent=2, allow_nan=True)
        )
        print("=" * 78)
        print(f"ROBUSTNESS across {args.robustness_anatomies} anatomies (physical verdict):")
        print(
            f"{'contrast':<34}{'rho_phys[min..max]':>22}  stable  verdicts"
        )
        for name in args.contrasts:
            s = stability[name]
            print(
                f"{name:<34}"
                f"{s['rho_physical_min']:>9.3f}..{s['rho_physical_max']:<11.3f}"
                f"{str(s['verdict_stable']):>7}  {set(s['verdicts_physical'])}"
            )
        print(f"wrote {out_dir / 'eic_stage0_robustness.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
