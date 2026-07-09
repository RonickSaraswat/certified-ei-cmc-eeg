"""Track A v_cond identifiability via the Fisher Information Matrix.

Computes the Schur-complement Cramer-Rao lower bound on conduction velocity
v_cond after marginalising the FF/FB nuisance block, across a small grid of
observables and frequency bands. This converts the single-anatomy delay-gain
ridge diagnostic into a reviewer-grade identifiability statement.

The FIM is evaluated at the synthetic ground-truth v_cond. v_cond enters the
joint parameter block as eta = log(v_cond / v0); after computing the CRLB on
eta we convert back to mm/ms by std_v = v0 * std_eta (delta method at eta=0).

Output:
    <output-dir>/summary.json   structured result
    <output-dir>/summary.md     reviewer-readable table

Usage:
    python -m cmc_inverse.scripts.run_vcond_fim \
        --config cmc_inverse/configs/delayed_synthetic_v2_per_target.yaml \
        --output-dir cmc_inverse/reports/track_a_vcond_fim \
        --n-samples 8
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.evaluation.fisher_information import (
    DEFAULT_EEG_BANDS,
    ObservableMode,
    compute_fim,
    marginal_crlb,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

CELLS: list[dict[str, Any]] = [
    {"observable": "magnitude", "band_name": "broadband"},
    {"observable": "csd", "band_name": "broadband"},
    {"observable": "csd", "band_name": "alpha"},
    {"observable": "csd", "band_name": "theta"},
    {"observable": "complex", "band_name": "alpha"},
    {"observable": "complex", "band_name": "theta"},
]


def _band_hz(name: str) -> tuple[float, float] | None:
    if name == "broadband":
        return None
    return DEFAULT_EEG_BANDS[name]


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _aggregate(per_sample: list[dict[str, Any]], threshold_mm_ms: float) -> dict[str, float]:
    """Collapse per-sample diagnostics into median + IQR + fraction summaries."""
    keys = ("direct_fii", "conditional_info", "crlb_var_eta", "crlb_std_v_mm_ms")
    out: dict[str, float] = {}
    for k in keys:
        vals = [
            float(r[k])
            for r in per_sample
            if _is_finite_number(r.get(k)) and not bool(r.get("crlb_unstable", False))
        ]
        out[f"median_{k}"] = _percentile(vals, 50)
        out[f"iqr_lo_{k}"] = _percentile(vals, 25)
        out[f"iqr_hi_{k}"] = _percentile(vals, 75)
    # A cell is "no_content" when the v_cond direct information is identically
    # zero in every sample, which means the band has no rfft bins or the
    # observable is otherwise degenerate at this n_steps. We must NOT count
    # this as identifiable (CRLB var on a degenerate FIM goes to zero via the
    # pseudoinverse). It just means we collected no information about v_cond.
    direct_vals = [
        float(r["direct_fii"])
        for r in per_sample
        if _is_finite_number(r.get("direct_fii"))
    ]
    no_content = bool(direct_vals) and all(v == 0.0 for v in direct_vals)
    out["no_content"] = no_content
    if no_content:
        out["frac_std_v_gt_threshold"] = float("nan")
    elif per_sample:
        finite_std = [
            float(r["crlb_std_v_mm_ms"])
            for r in per_sample
            if _is_finite_number(r.get("crlb_std_v_mm_ms"))
            and not bool(r.get("crlb_unstable", False))
        ]
        unstable = sum(1 for r in per_sample if bool(r.get("crlb_unstable", False)))
        gt_count = sum(v > threshold_mm_ms for v in finite_std) + unstable
        out["frac_std_v_gt_threshold"] = float(gt_count / len(per_sample))
        out["unstable_crlb_frac"] = float(unstable / len(per_sample))
    else:
        out["frac_std_v_gt_threshold"] = float("nan")
        out["unstable_crlb_frac"] = float("nan")
    out["pinv_used_frac"] = float(np.mean([r["pseudoinverse_used"] for r in per_sample]))
    return out


def _row_markdown(cell: dict[str, Any], agg: dict[str, float]) -> str:
    if agg.get("no_content"):
        return (
            f"| {cell['observable']} | {cell['band_name']} | {cell['n_valid']} | "
            f"0 | 0 | no_content | n/a |"
        )
    return (
        f"| {cell['observable']} | {cell['band_name']} | {cell['n_valid']} | "
        f"{agg['median_direct_fii']:.3e} | "
        f"{agg['median_conditional_info']:.3e} | "
        f"{agg['median_crlb_std_v_mm_ms']:.3e} "
        f"[{agg['iqr_lo_crlb_std_v_mm_ms']:.3e}, {agg['iqr_hi_crlb_std_v_mm_ms']:.3e}] | "
        f"{agg['frac_std_v_gt_threshold']:.2f} |"
    )


def _write_summary_md(
    out_path: Path,
    config_path: Path,
    n_samples: int,
    v0: float,
    threshold_mm_ms: float,
    rows: list[str],
    verdict: str,
) -> None:
    lines = [
        "# Track A v_cond identifiability (FIM Schur-complement CRLB)",
        "",
        f"- config: `{config_path}`",
        f"- ground-truth v_cond (v0): {v0:.3f} mm/ms",
        f"- samples per cell: {n_samples}",
        f"- non-identifiability threshold: std_v > {threshold_mm_ms:g} mm/ms",
        "",
        "The joint FIM block is (g_ff, g_fb, eta=log v_cond) with the v_cond entry "
        "last. The CRLB column reports std_v in mm/ms after marginalising the FF/FB "
        "nuisance via the Schur complement; uncertainty is converted to mm/ms via "
        "std_v = v0 * std_eta (delta method at eta=0). Pseudoinverse is used "
        "throughout because the FF/FB block is sloppy. Samples with non-positive "
        "CRLB variance from the pseudoinverse are counted conservatively as above "
        "threshold and excluded from the median/IQR.",
        "",
        "| observable | band | n | median direct F_vv | median conditional I_eff | "
        "median CRLB std_v (mm/ms) [IQR] | frac std_v > threshold |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## Verdict",
        "",
        verdict,
    ]
    out_path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Override simulation length. Defaults to config simulation.n_steps.",
    )
    p.add_argument(
        "--threshold-mm-ms",
        type=float,
        default=1.0,
        help="Std-deviation threshold used to call a cell non-identifiable.",
    )
    args = p.parse_args(argv)

    cfg_yaml = load_config(args.config)
    sim_cfg = make_simulation_config(cfg_yaml)
    if args.n_steps is not None:
        sim_cfg = replace(sim_cfg, n_steps=int(args.n_steps))
    # Determinism: noise_std=0 so the FIM is evaluated on a clean operating point.
    sim_cfg = replace(sim_cfg, noise_std=0.0)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    samples = simulate_batch(sim_cfg, args.n_samples, rng)

    pivot = samples[0]
    model = InverseModel.from_config(
        cfg_yaml, lead_field=pivot.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    if not model.use_delays:
        raise RuntimeError(
            "The chosen config has use_delays=False; v_cond FIM analysis requires delays."
        )
    v0 = float(sim_cfg.v_cond)
    model.simulator.v_cond.data = torch.tensor(v0, dtype=torch.float32)

    R = int(pivot.sc.shape[0])
    v_idx = 2 * R * R

    fs = 1000.0 / float(sim_cfg.dt)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cells_report: list[dict[str, Any]] = []
    md_rows: list[str] = []

    print(
        f"[run_vcond_fim] R={R}  n_samples={args.n_samples}  v0={v0:.3f} mm/ms  "
        f"v_idx={v_idx}  cells={len(CELLS)}"
    )

    for cell_i, cell in enumerate(CELLS, start=1):
        obs: ObservableMode = cell["observable"]  # type: ignore[assignment]
        band_name = cell["band_name"]
        band = _band_hz(band_name)
        cell_t0 = time.time()
        per_sample: list[dict[str, float]] = []
        errors: list[str] = []
        # Anchor anatomy-dependent forward-model pieces on the current sample.
        for s_i, sample in enumerate(samples, start=1):
            sample_t0 = time.time()
            model.set_lead_field(sample.lead_field)
            if model.use_delays:
                model.set_distances(sample.distances)
            try:
                fim = compute_fim(
                    model,
                    sample,
                    wrt="g_ff_g_fb_vcond",
                    observable=obs,
                    band=band,
                    fs=fs,
                    vectorize=True,
                )
                mcr = marginal_crlb(fim, target_indices=[v_idx])
                direct = float(mcr["direct_fii"][0])
                cond_info = float(mcr["conditional_info"][0])
                cond_info_schur = float(mcr["conditional_info_schur"][0])
                crlb_var_eta = float(mcr["crlb_var"][0])
                crlb_unstable = not math.isfinite(crlb_var_eta) or crlb_var_eta <= 0.0
                if not math.isfinite(cond_info) or cond_info < 0.0:
                    cond_info = 0.0
                # delta method: std_v = v0 * std_eta at eta=0.
                std_v_mm_ms = None if crlb_unstable else v0 * math.sqrt(crlb_var_eta)
                per_sample.append(
                    {
                        "direct_fii": direct,
                        "conditional_info": cond_info,
                        "conditional_info_schur": cond_info_schur,
                        "crlb_var_eta": crlb_var_eta,
                        "crlb_std_v_mm_ms": std_v_mm_ms,
                        "crlb_unstable": crlb_unstable,
                        "pseudoinverse_used": bool(mcr["pseudoinverse_used"]),
                        "nuisance_rank_deficit": int(mcr["nuisance_rank_deficit"]),
                    }
                )
                std_label = "unstable" if crlb_unstable else f"{std_v_mm_ms:.3e} mm/ms"
                print(
                    f"  [{cell_i}/{len(CELLS)} {obs}/{band_name}] s{s_i}: "
                    f"std_v={std_label}  ({time.time()-sample_t0:.1f}s)",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                errors.append(f"sample {s_i}: {e!r}")
                print(
                    f"  [{cell_i}/{len(CELLS)} {obs}/{band_name}] s{s_i}: ERROR {e!r}",
                    flush=True,
                )

        n_valid = len(per_sample)
        cell_summary: dict[str, Any] = {
            "observable": obs,
            "band_name": band_name,
            "band_hz": list(band) if band is not None else None,
            "n_valid": n_valid,
            "n_attempted": len(samples),
            "errors": errors,
            "per_sample": per_sample,
            "cell_runtime_s": time.time() - cell_t0,
        }
        if per_sample:
            cell_summary["aggregate"] = _aggregate(per_sample, args.threshold_mm_ms)
            md_rows.append(_row_markdown({**cell, "n_valid": n_valid}, cell_summary["aggregate"]))
        else:
            md_rows.append(
                f"| {obs} | {band_name} | 0 | err | err | err | err |"
            )
        cells_report.append(cell_summary)
        print(
            f"[run_vcond_fim] cell {cell_i}/{len(CELLS)} done in "
            f"{cell_summary['cell_runtime_s']:.1f}s ({n_valid}/{len(samples)} valid)"
        )

    payload = {
        "config": str(args.config),
        "seed": args.seed,
        "n_samples": args.n_samples,
        "n_steps": int(sim_cfg.n_steps),
        "v0_mm_ms": v0,
        "threshold_mm_ms": args.threshold_mm_ms,
        "R": R,
        "v_cond_index": v_idx,
        "cells": cells_report,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    # Verdict: which observables drove std_v below threshold in a majority of samples.
    # Exclude no_content cells. Those carry no information about v_cond and a
    # pseudoinverse-zero CRLB on them must not be misread as "identified".
    identified = [
        c for c in cells_report
        if c.get("aggregate")
        and not c["aggregate"].get("no_content")
        and math.isfinite(c["aggregate"].get("frac_std_v_gt_threshold", float("nan")))
        and (1.0 - c["aggregate"]["frac_std_v_gt_threshold"]) > 0.5
    ]
    no_content_cells = [
        c for c in cells_report if c.get("aggregate", {}).get("no_content")
    ]
    if identified:
        bullet = "\n".join(
            f"- {c['observable']} / {c['band_name']}: median std_v = "
            f"{c['aggregate']['median_crlb_std_v_mm_ms']:.3e} mm/ms "
            f"(frac > threshold = {c['aggregate']['frac_std_v_gt_threshold']:.2f})"
            for c in identified
        )
        verdict = (
            f"Identifiable cells (majority of samples below the {args.threshold_mm_ms:g} mm/ms "
            "CRLB threshold):\n\n" + bullet
        )
    else:
        verdict = (
            f"No cell pushed the CRLB on v_cond below {args.threshold_mm_ms:g} mm/ms in a "
            "majority of samples. The Track A paper's conservative wording on conduction-"
            "velocity recovery is supported: broadband and band-resolved spectral CSD/complex "
            "observables all leave v_cond effectively non-identifiable after marginalising "
            "the FF/FB block."
        )

    if no_content_cells:
        nc = ", ".join(f"{c['observable']}/{c['band_name']}" for c in no_content_cells)
        verdict += (
            f"\n\nWarning: {len(no_content_cells)} cell(s) had no observable content "
            f"(direct F_vv = 0) and are excluded from the verdict: {nc}. This usually "
            "means n_steps is too short for the band's rfft bins; re-run with a longer "
            "trajectory."
        )

    _write_summary_md(
        args.output_dir / "summary.md",
        args.config,
        args.n_samples,
        v0,
        args.threshold_mm_ms,
        md_rows,
        verdict,
    )
    print(f"[run_vcond_fim] wrote {args.output_dir/'summary.json'}")
    print(f"[run_vcond_fim] wrote {args.output_dir/'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
