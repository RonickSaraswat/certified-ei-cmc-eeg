"""Non-amortized MAP baseline for global FF/FB effective connectivity.

This script fits one synthetic EEG sample at a time by optimizing only the
global single-matrix feedforward and feedback couplings:

    g_ff: [R, R]
    g_fb: [R, R]

Local CMC parameters and initial state are fixed at synthetic ground truth.
That makes this a clean observability check for global FF/FB connectivity,
not a local-parameter inversion experiment.

Usage:
    python -m cmc_inverse.scripts.run_map_baseline \
        --config cmc_inverse/configs/delayed_synthetic_v1.yaml \
        --output reports/map_baseline/global_ff_fb.json \
        --n-samples 8 \
        --iters 200 \
        --observable csd \
        --band alpha
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.evaluation.fisher_information import (
    DEFAULT_EEG_BANDS,
    ObservableMode,
    _eeg_to_observable,
    _run_eeg_forward,
)
from cmc_inverse.evaluation.recovery_metrics import (
    edge_metrics,
    mean_metric,
    residual_gain_metrics,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import SimulationSample, simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

BandSpec = tuple[str, tuple[float, float] | None]


def _resolve_bands(names: list[str]) -> list[BandSpec]:
    if len(names) == 1 and names[0] == "all":
        names = list(DEFAULT_EEG_BANDS)
    out: list[BandSpec] = []
    for name in names:
        if name == "broadband":
            out.append(("broadband", None))
            continue
        if name not in DEFAULT_EEG_BANDS:
            allowed = ["all", "broadband", *DEFAULT_EEG_BANDS.keys()]
            raise ValueError(f"unknown band {name!r}; expected one of {allowed}")
        out.append((name, DEFAULT_EEG_BANDS[name]))
    return out


def _band_label(bands: list[BandSpec]) -> str:
    return "+".join(name for name, _ in bands)


def _band_hz_for_json(bands: list[BandSpec]) -> list[dict[str, object]]:
    return [
        {"name": name, "hz": list(band) if band is not None else None}
        for name, band in bands
    ]


def _structural_base_for_sample(
    model: InverseModel, sample: SimulationSample, dtype: torch.dtype
) -> torch.Tensor:
    """Return G(SC) if the inverse model has a connectome operator, else SC."""
    op = getattr(model, "connectome_op", None)
    if op is not None:
        return op(sample.sc.to(dtype=dtype))
    return sample.sc.to(dtype=dtype)


def _raw_from_complete_coupling(g_complete: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """Invert softplus(raw) * SC for the global FF/FB FIM coordinate system."""
    sc_eps = sc.clamp(min=1e-6)
    return torch.log(torch.expm1((g_complete / sc_eps).clamp(min=1e-6)))


def _fit_sample(
    model: InverseModel,
    sample: SimulationSample,
    observable: ObservableMode,
    bands: list[BandSpec],
    iters: int,
    lr: float,
    l2: float,
    gain_mode: str = "edgewise",
) -> dict[str, object]:
    """Fit global FF/FB matrices for one sample with fixed x0 and theta.

    Parameterization branches on ``gain_mode``:
      * ``edgewise_per_target``: optimize 2R raw parameters; broadcast to
        g_ff[tgt, src] = softplus(a_ff[tgt]) * sc[tgt, src]. This is the
        identifiable subspace selected by the FIM spectrum.
      * otherwise (legacy / edgewise): optimize 2 R^2 raw parameters with
        g_ff[tgt, src] = softplus(raw[tgt, src]) * sc[tgt, src].
    """
    model.eval()
    model.set_lead_field(sample.lead_field)
    if model.use_delays:
        model.set_distances(sample.distances)

    simulator = model.simulator
    fs = 1000.0 / float(getattr(simulator, "dt", 1.0))
    n_steps = int(sample.trajectory.shape[0]) - 1
    sc = sample.sc.float()
    x0 = sample.trajectory[0].float()
    params = sample.params.float()
    distances = sample.distances if model.use_delays else None

    if not bands:
        raise ValueError("at least one band must be resolved for the MAP loss")
    targets = [
        _eeg_to_observable(sample.eeg.float(), observable, band=band, fs=fs).detach()
        for _, band in bands
    ]

    r = sc.shape[0]
    if gain_mode == "edgewise_per_target":
        g_ff_raw = torch.zeros(r, requires_grad=True)
        g_fb_raw = torch.zeros(r, requires_grad=True)
    else:
        g_ff_raw = torch.zeros_like(sc, requires_grad=True)
        g_fb_raw = torch.zeros_like(sc, requires_grad=True)
    opt = torch.optim.Adam([g_ff_raw, g_fb_raw], lr=lr)

    def _expand(raw: torch.Tensor) -> torch.Tensor:
        if gain_mode == "edgewise_per_target":
            return F.softplus(raw).unsqueeze(1) * sc
        return F.softplus(raw) * sc

    first_loss = float("nan")
    final_loss = float("nan")
    for idx in range(iters):
        g_ff = _expand(g_ff_raw)
        g_fb = _expand(g_fb_raw)
        eeg_hat = _run_eeg_forward(
            g_ff,
            g_fb,
            x0,
            params,
            simulator,
            model.forward_model,
            n_steps=n_steps,
            distances=distances,
        )
        per_band_losses = []
        for target, (_, band) in zip(targets, bands, strict=True):
            pred = _eeg_to_observable(eeg_hat, observable, band=band, fs=fs)
            per_band_losses.append(F.mse_loss(pred, target))
        loss = torch.stack(per_band_losses).mean()
        if l2 > 0.0:
            loss = loss + l2 * (g_ff_raw.pow(2).mean() + g_fb_raw.pow(2).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach().item())
        if idx == 0:
            first_loss = loss_val
        final_loss = loss_val

    with torch.no_grad():
        g_ff_fit = _expand(g_ff_raw).cpu().numpy()
        g_fb_fit = _expand(g_fb_raw).cpu().numpy()
        raw_fit = torch.cat([g_ff_raw.reshape(-1), g_fb_raw.reshape(-1)]).cpu().numpy()
        struct_base = _structural_base_for_sample(model, sample, sc.dtype).cpu().numpy()

    g_ff_true = sample.g_ff.cpu().numpy()
    g_fb_true = sample.g_fb.cpu().numpy()
    raw_sc = sample.sc.cpu().numpy()
    if gain_mode == "edgewise_per_target":
        # Collapse the per-row constant truth gains down to one raw scalar per target.
        sc_np = raw_sc
        mask = sc_np > 0
        a_ff_truth = np.zeros(r, dtype=np.float64)
        a_fb_truth = np.zeros(r, dtype=np.float64)
        for tgt in range(r):
            row_mask = mask[tgt]
            if not row_mask.any():
                continue
            a_ff_truth[tgt] = float(np.mean(g_ff_true[tgt, row_mask] / sc_np[tgt, row_mask]))
            a_fb_truth[tgt] = float(np.mean(g_fb_true[tgt, row_mask] / sc_np[tgt, row_mask]))
        raw_truth = np.concatenate(
            [
                np.log(np.expm1(np.clip(a_ff_truth, 1e-6, None))),
                np.log(np.expm1(np.clip(a_fb_truth, 1e-6, None))),
            ]
        )
    else:
        raw_truth = (
            torch.cat(
                [
                    _raw_from_complete_coupling(sample.g_ff.float(), sc).reshape(-1),
                    _raw_from_complete_coupling(sample.g_fb.float(), sc).reshape(-1),
                ]
            )
            .cpu()
            .numpy()
        )

    def _metric_block(truth: np.ndarray, pred: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            "edge": edge_metrics(truth, pred),
            "residual": residual_gain_metrics(truth, pred, raw_sc),
        }

    return {
        "first_loss": first_loss,
        "final_loss": final_loss,
        # Estimator and baseline metric blocks (per-sample).
        "g_ff_map": _metric_block(g_ff_true, g_ff_fit),
        "g_fb_map": _metric_block(g_fb_true, g_fb_fit),
        "g_ff_structural_base": _metric_block(g_ff_true, struct_base),
        "g_fb_structural_base": _metric_block(g_fb_true, struct_base),
        "g_ff_raw_sc": _metric_block(g_ff_true, raw_sc),
        "g_fb_raw_sc": _metric_block(g_fb_true, raw_sc),
        # Arrays kept on the row so a second pass can compute the sample-mean
        # baseline; both are stripped before JSON serialization.
        "predictions_internal": {
            "g_ff_map": g_ff_fit,
            "g_fb_map": g_fb_fit,
            "structural_base": struct_base,
            "raw_sc": raw_sc,
        },
        "truth_internal": {"g_ff": g_ff_true, "g_fb": g_fb_true, "sc": raw_sc},
        # Backwards-compatible serialization consumed by run_subspace_projection.py.
        "fit": {
            "g_ff": g_ff_fit.tolist(),
            "g_fb": g_fb_fit.tolist(),
            "raw_vector": raw_fit.tolist(),
        },
        "truth": {
            "g_ff": g_ff_true.tolist(),
            "g_fb": g_fb_true.tolist(),
            "raw_vector": raw_truth.tolist(),
        },
    }


def _fill_sample_mean_baseline(rows: list[dict[str, object]]) -> None:
    """Compute and back-fill the sample-mean MAP-prediction baseline."""
    if not rows:
        return
    ff_preds = np.stack(
        [row["predictions_internal"]["g_ff_map"] for row in rows],  # type: ignore[index]
        axis=0,
    )
    fb_preds = np.stack(
        [row["predictions_internal"]["g_fb_map"] for row in rows],  # type: ignore[index]
        axis=0,
    )
    ff_mean = ff_preds.mean(axis=0)
    fb_mean = fb_preds.mean(axis=0)
    for row in rows:
        ti = row["truth_internal"]  # type: ignore[index]
        sc = ti["sc"]  # type: ignore[index]
        row["g_ff_sample_mean"] = {
            "edge": edge_metrics(ti["g_ff"], ff_mean),  # type: ignore[index]
            "residual": residual_gain_metrics(ti["g_ff"], ff_mean, sc),  # type: ignore[index]
        }
        row["g_fb_sample_mean"] = {
            "edge": edge_metrics(ti["g_fb"], fb_mean),  # type: ignore[index]
            "residual": residual_gain_metrics(ti["g_fb"], fb_mean, sc),  # type: ignore[index]
        }


def _strip_arrays_for_json(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for row in rows:
        cleaned.append(
            {k: v for k, v in row.items() if k not in ("predictions_internal", "truth_internal")}
        )
    return cleaned


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except AttributeError:
        pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--l2", type=float, default=0.0)
    p.add_argument(
        "--observable",
        choices=["time", "magnitude", "complex", "csd"],
        default="csd",
    )
    p.add_argument(
        "--band",
        default="broadband",
        help="Backward-compatible single band. Ignored when --bands is provided.",
    )
    p.add_argument(
        "--bands",
        nargs="+",
        default=None,
        help="Bands for one joint MAP objective. Use all, broadband, or named EEG bands.",
    )
    p.add_argument(
        "--param-mode",
        default=None,
        choices=["edgewise", "edgewise_per_target"],
        help=(
            "Inference parameterization, decoupled from the data-generating "
            "gain_mode. Default None inherits the config's gain_mode (legacy "
            "behaviour). Set 'edgewise_per_target' on edgewise-truth data to run "
            "the FIM-guided per-target estimator against genuinely per-edge "
            "ground truth (the decisive 2x2 off-diagonal cell)."
        ),
    )
    args = p.parse_args(argv)

    band_specs = _resolve_bands(args.bands if args.bands is not None else [args.band])
    band_name = _band_label(band_specs)
    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, args.n_samples, rng)
    pivot = samples[0]
    model = InverseModel.from_config(
        cfg,
        lead_field=pivot.lead_field,
        n_sim_steps=sim_cfg.n_steps,
        dt=sim_cfg.dt,
    )

    print(
        "running global single-matrix MAP baseline: "
        f"n={args.n_samples}, iters={args.iters}, observable={args.observable}, "
        f"band={band_name}, data_gain_mode={sim_cfg.gain_mode}, "
        f"param_mode={args.param_mode or sim_cfg.gain_mode}"
    )
    t0 = time.time()
    rows: list[dict[str, object]] = []
    for idx, sample in enumerate(samples):
        sample_t0 = time.time()
        row = _fit_sample(
            model,
            sample,
            observable=args.observable,  # type: ignore[arg-type]
            bands=band_specs,
            iters=args.iters,
            lr=args.lr,
            l2=args.l2,
            gain_mode=(args.param_mode or sim_cfg.gain_mode),
        )
        rows.append(row)
        print(
            f"  sample {idx + 1}/{len(samples)} "
            f"loss {float(row['first_loss']):.4e}->{float(row['final_loss']):.4e} "
            f"edge_corr_ff={float(row['g_ff_map']['edge']['corr_nonzero']):+.3f} "  # type: ignore[index]
            f"resid_corr_ff={float(row['g_ff_map']['residual']['corr_residual']):+.3f} "  # type: ignore[index]
            f"({time.time() - sample_t0:.1f}s)"
        )

    _fill_sample_mean_baseline(rows)

    estimator_blocks = [
        "g_ff_map",
        "g_fb_map",
        "g_ff_structural_base",
        "g_fb_structural_base",
        "g_ff_raw_sc",
        "g_fb_raw_sc",
        "g_ff_sample_mean",
        "g_fb_sample_mean",
    ]
    means: dict[str, float] = {}
    for block in estimator_blocks:
        means[f"{block}.edge.corr_nonzero"] = mean_metric(rows, f"{block}.edge.corr_nonzero")
        means[f"{block}.edge.mae_nonzero"] = mean_metric(rows, f"{block}.edge.mae_nonzero")
        means[f"{block}.residual.corr_residual"] = mean_metric(
            rows, f"{block}.residual.corr_residual"
        )
        means[f"{block}.residual.mae_residual"] = mean_metric(
            rows, f"{block}.residual.mae_residual"
        )

    summary = {
        "config": str(args.config),
        "target": "global_single_matrix_g_ff_g_fb",
        "local_cmc_parameters": "fixed_at_ground_truth",
        "n_samples": args.n_samples,
        "iters": args.iters,
        "lr": args.lr,
        "l2": args.l2,
        "observable": args.observable,
        "band": band_name,
        "band_hz": _band_hz_for_json(band_specs),
        "gain_mode": sim_cfg.gain_mode,
        "data_gain_mode": sim_cfg.gain_mode,
        "param_mode": args.param_mode or sim_cfg.gain_mode,
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "means": means,
        "samples": _strip_arrays_for_json(rows),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    md_path = args.output.with_suffix(".md")

    def f(key: str) -> str:
        v = means.get(key, float("nan"))
        return f"{v:+.4f}" if np.isfinite(v) else "nan"

    md = [
        "# Global FF/FB MAP Baseline",
        "",
        f"Target: `{summary['target']}`",
        "",
        f"Local CMC parameters: `{summary['local_cmc_parameters']}`",
        "",
        f"Observable: `{args.observable}`; band: `{band_name}`; "
        f"gain_mode: `{sim_cfg.gain_mode}`",
        "",
        "## Edge-level correlation (complete coupling matrix, nonzero-support entries)",
        "",
        "| Estimator | g_ff corr | g_fb corr |",
        "|---|---:|---:|",
        f"| MAP | {f('g_ff_map.edge.corr_nonzero')} | "
        f"{f('g_fb_map.edge.corr_nonzero')} |",
        f"| structural-base baseline | {f('g_ff_structural_base.edge.corr_nonzero')} | "
        f"{f('g_fb_structural_base.edge.corr_nonzero')} |",
        f"| raw-SC baseline | {f('g_ff_raw_sc.edge.corr_nonzero')} | "
        f"{f('g_fb_raw_sc.edge.corr_nonzero')} |",
        f"| sample-mean baseline | {f('g_ff_sample_mean.edge.corr_nonzero')} | "
        f"{f('g_fb_sample_mean.edge.corr_nonzero')} |",
        "",
        "## Residual-edge-gain correlation (g / sc on structural support)",
        "",
        "This metric cancels structural geometry. Any predictor proportional "
        "to SC collapses to a constant on residual gains, so its correlation "
        "is zero. MAP must beat all three baselines on residual correlation "
        "to demonstrate edgewise FF/FB recovery from EEG.",
        "",
        "| Estimator | g_ff resid corr | g_fb resid corr |",
        "|---|---:|---:|",
        f"| MAP | {f('g_ff_map.residual.corr_residual')} | "
        f"{f('g_fb_map.residual.corr_residual')} |",
        f"| structural-base baseline | {f('g_ff_structural_base.residual.corr_residual')} | "
        f"{f('g_fb_structural_base.residual.corr_residual')} |",
        f"| raw-SC baseline | {f('g_ff_raw_sc.residual.corr_residual')} | "
        f"{f('g_fb_raw_sc.residual.corr_residual')} |",
        f"| sample-mean baseline | {f('g_ff_sample_mean.residual.corr_residual')} | "
        f"{f('g_fb_sample_mean.residual.corr_residual')} |",
        "",
    ]
    md_path.write_text("\n".join(md))
    print(f"wrote {args.output}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
