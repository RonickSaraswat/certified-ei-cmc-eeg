"""Evaluate amortized global FF/FB recovery from a trained checkpoint.

This script measures the posterior-mean global single-matrix feedforward and
feedback couplings predicted by the amortized inverse model:

    g_ff_hat: [R, R]
    g_fb_hat: [R, R]

The model anatomy is rotated per sample before inference, so the EEG, SC,
lead field, and distances match the synthetic sample being scored. Metrics are
reported against the same complete coupling matrices stored in SimulationSample.

Usage:
    python -m cmc_inverse.scripts.run_amortized_g_recovery \
        --checkpoint reports/delayed_v2_fixed/reduced_inverse.pt \
        --output reports/delayed_v2_fixed/amortized_g_recovery.json \
        --n-samples 32 \
        --seed 0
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

from cmc_inverse.evaluation.recovery_metrics import (
    edge_metrics,
    mean_metric,
    residual_gain_metrics,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import SimulationSample, simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _posterior_g_means(posterior: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Return posterior mean raw g_ff/g_fb tensors for any supported head."""
    if hasattr(posterior, "members") and not hasattr(posterior, "g_ff_mean"):
        g_ff = torch.stack([m.g_ff_mean for m in posterior.members], dim=0).mean(dim=0)
        g_fb = torch.stack([m.g_fb_mean for m in posterior.members], dim=0).mean(dim=0)
        return g_ff, g_fb
    if hasattr(posterior, "g_ff_mean") and hasattr(posterior, "g_fb_mean"):
        return posterior.g_ff_mean, posterior.g_fb_mean
    raise TypeError(f"unsupported posterior type {type(posterior).__name__}")


def _set_model_anatomy(model: InverseModel, sample: SimulationSample) -> None:
    model.set_lead_field(sample.lead_field)
    if model.use_delays:
        model.set_distances(sample.distances)


def _structural_base(
    model: InverseModel,
    sample: SimulationSample,
    dtype: torch.dtype,
) -> torch.Tensor:
    if getattr(model, "connectome_op", None) is not None:
        return model.connectome_op(sample.sc).to(dtype=dtype)
    return sample.sc.to(dtype=dtype)


def _score_sample(model: InverseModel, sample: SimulationSample) -> dict[str, object]:
    """Score one sample, returning estimator + baseline metrics on both edge
    correlation and residual-edge-gain correlation.

    Predictions captured (each is a [R, R] numpy array):
      - amortized:        F.softplus(g_raw) * structural_base
      - structural_base:  G(SC), the connectome operator output
      - raw_sc:           sc itself

    The sample-mean baseline is computed in a second pass over all samples
    in main() and back-filled before serialization.
    """
    model.eval()
    with torch.no_grad():
        _set_model_anatomy(model, sample)
        out = model(sample.eeg.unsqueeze(0), sample.sc)
        g_ff_raw, g_fb_raw = _posterior_g_means(out.posterior)
        base = _structural_base(model, sample, g_ff_raw.dtype).unsqueeze(0)
        g_ff_pred = (F.softplus(g_ff_raw) * base).squeeze(0).cpu().numpy()
        g_fb_pred = (F.softplus(g_fb_raw) * base).squeeze(0).cpu().numpy()
        base_pred = base.squeeze(0).cpu().numpy()

    g_ff_true = sample.g_ff.cpu().numpy()
    g_fb_true = sample.g_fb.cpu().numpy()
    raw_sc = sample.sc.cpu().numpy()

    def _metric_block(truth: np.ndarray, pred: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            "edge": edge_metrics(truth, pred),
            "residual": residual_gain_metrics(truth, pred, raw_sc),
        }

    return {
        "predictions": {
            "g_ff_amortized": g_ff_pred,
            "g_fb_amortized": g_fb_pred,
            "g_ff_structural_base": base_pred,
            "g_fb_structural_base": base_pred,
            "g_ff_raw_sc": raw_sc,
            "g_fb_raw_sc": raw_sc,
        },
        "truth": {"g_ff": g_ff_true, "g_fb": g_fb_true, "sc": raw_sc},
        "g_ff_amortized": _metric_block(g_ff_true, g_ff_pred),
        "g_fb_amortized": _metric_block(g_fb_true, g_fb_pred),
        "g_ff_structural_base": _metric_block(g_ff_true, base_pred),
        "g_fb_structural_base": _metric_block(g_fb_true, base_pred),
        "g_ff_raw_sc": _metric_block(g_ff_true, raw_sc),
        "g_fb_raw_sc": _metric_block(g_fb_true, raw_sc),
    }


def _fill_sample_mean_baseline(rows: list[dict[str, object]]) -> None:
    """Compute the sample-mean amortized prediction and back-fill its metrics.

    The sample-mean baseline answers: how much of the recovery is explained
    by a constant predictor identical across all samples? It uses the same
    family as the amortized prediction (softplus(raw) * structural_base)
    averaged across samples.
    """
    if not rows:
        return
    ff_preds = np.stack(
        [row["predictions"]["g_ff_amortized"] for row in rows],  # type: ignore[index]
        axis=0,
    )
    fb_preds = np.stack(
        [row["predictions"]["g_fb_amortized"] for row in rows],  # type: ignore[index]
        axis=0,
    )
    ff_mean = ff_preds.mean(axis=0)
    fb_mean = fb_preds.mean(axis=0)
    for row in rows:
        truth = row["truth"]  # type: ignore[index]
        sc = truth["sc"]  # type: ignore[index]
        row["g_ff_sample_mean"] = {
            "edge": edge_metrics(truth["g_ff"], ff_mean),  # type: ignore[index]
            "residual": residual_gain_metrics(truth["g_ff"], ff_mean, sc),  # type: ignore[index]
        }
        row["g_fb_sample_mean"] = {
            "edge": edge_metrics(truth["g_fb"], fb_mean),  # type: ignore[index]
            "residual": residual_gain_metrics(truth["g_fb"], fb_mean, sc),  # type: ignore[index]
        }


def _strip_arrays_for_json(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Remove large numpy arrays from rows before JSON serialization."""
    cleaned: list[dict[str, object]] = []
    for row in rows:
        cleaned.append({k: v for k, v in row.items() if k not in ("predictions", "truth")})
    return cleaned


def _count_positive(rows: list[dict[str, object]], matrix: str, metric_path: str) -> int:
    keys = metric_path.split(".")
    n = 0
    for row in rows:
        cur: object = row[matrix]  # type: ignore[index]
        for k in keys:
            cur = cur[k] if isinstance(cur, dict) else float("nan")  # type: ignore[index]
        try:
            v = float(cur)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0.0:
            n += 1
    return n


def _load_config_from_checkpoint(checkpoint: dict[str, object], config_path: Path | None) -> dict:
    if config_path is not None:
        return load_config(config_path)
    cfg = checkpoint.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("checkpoint has no embedded config; pass --config explicitly")
    return cfg


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except AttributeError:
        pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"checkpoint {args.checkpoint} is not a train_reduced_inverse output")
    cfg = _load_config_from_checkpoint(ckpt, args.config)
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
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing or unexpected:
        raise ValueError(f"state_dict mismatch: missing={missing}, unexpected={unexpected}")

    print(
        "running amortized global FF/FB recovery: "
        f"checkpoint={args.checkpoint}, n={args.n_samples}, seed={args.seed}"
    )
    t0 = time.time()
    rows: list[dict[str, object]] = []
    for idx, sample in enumerate(samples):
        sample_t0 = time.time()
        row = _score_sample(model, sample)
        rows.append(row)
        print(
            f"  sample {idx + 1}/{len(samples)} "
            f"edge_corr_ff={float(row['g_ff_amortized']['edge']['corr_nonzero']):+.3f} "  # type: ignore[index]
            f"resid_corr_ff={float(row['g_ff_amortized']['residual']['corr_residual']):+.3f} "  # type: ignore[index]
            f"({time.time() - sample_t0:.1f}s)"
        )

    _fill_sample_mean_baseline(rows)

    estimator_blocks = [
        "g_ff_amortized",
        "g_fb_amortized",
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
        "checkpoint": str(args.checkpoint),
        "config_source": str(args.config) if args.config is not None else "checkpoint",
        "target": "amortized_global_single_matrix_g_ff_g_fb",
        "anatomy_mode": ckpt.get("anatomy_mode"),
        "n_samples": args.n_samples,
        "seed": args.seed,
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "gain_mode": sim_cfg.gain_mode,
        "means": means,
        "positive_nonzero_corr_counts": {
            "g_ff_amortized_edge": _count_positive(
                rows, "g_ff_amortized", "edge.corr_nonzero"
            ),
            "g_fb_amortized_edge": _count_positive(
                rows, "g_fb_amortized", "edge.corr_nonzero"
            ),
            "g_ff_amortized_residual": _count_positive(
                rows, "g_ff_amortized", "residual.corr_residual"
            ),
            "g_fb_amortized_residual": _count_positive(
                rows, "g_fb_amortized", "residual.corr_residual"
            ),
        },
        "samples": _strip_arrays_for_json(rows),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    md_path = args.output.with_suffix(".md")

    def f(key: str) -> str:
        v = means.get(key, float("nan"))
        return f"{v:+.4f}" if np.isfinite(v) else "nan"

    md = [
        "# Amortized Global FF/FB Recovery",
        "",
        f"Checkpoint: `{args.checkpoint}`",
        "",
        f"Target: `{summary['target']}`",
        "",
        f"Samples: `{args.n_samples}`; seed: `{args.seed}`; gain_mode: `{sim_cfg.gain_mode}`",
        "",
        "## Edge-level correlation (complete coupling matrix, nonzero-support entries)",
        "",
        "| Estimator | g_ff corr | g_fb corr |",
        "|---|---:|---:|",
        f"| amortized | {f('g_ff_amortized.edge.corr_nonzero')} | "
        f"{f('g_fb_amortized.edge.corr_nonzero')} |",
        f"| structural-base baseline | {f('g_ff_structural_base.edge.corr_nonzero')} | "
        f"{f('g_fb_structural_base.edge.corr_nonzero')} |",
        f"| raw-SC baseline | {f('g_ff_raw_sc.edge.corr_nonzero')} | "
        f"{f('g_fb_raw_sc.edge.corr_nonzero')} |",
        f"| sample-mean baseline | {f('g_ff_sample_mean.edge.corr_nonzero')} | "
        f"{f('g_fb_sample_mean.edge.corr_nonzero')} |",
        "",
        "## Residual-edge-gain correlation (g / sc on structural support)",
        "",
        "This metric cancels structural geometry. Any predictor of the form "
        "`c * sc` collapses to a constant on residual gains and reports corr = 0. "
        "Beating these baselines on residual correlation is the test of "
        "edgewise FF/FB recovery from EEG.",
        "",
        "| Estimator | g_ff resid corr | g_fb resid corr |",
        "|---|---:|---:|",
        f"| amortized | {f('g_ff_amortized.residual.corr_residual')} | "
        f"{f('g_fb_amortized.residual.corr_residual')} |",
        f"| structural-base baseline | {f('g_ff_structural_base.residual.corr_residual')} | "
        f"{f('g_fb_structural_base.residual.corr_residual')} |",
        f"| raw-SC baseline | {f('g_ff_raw_sc.residual.corr_residual')} | "
        f"{f('g_fb_raw_sc.residual.corr_residual')} |",
        f"| sample-mean baseline | {f('g_ff_sample_mean.residual.corr_residual')} | "
        f"{f('g_fb_sample_mean.residual.corr_residual')} |",
        "",
    ]
    pc = summary["positive_nonzero_corr_counts"]
    md.append(
        f"Amortized samples with positive edge corr: "
        f"g_ff {pc['g_ff_amortized_edge']}/{args.n_samples}, "
        f"g_fb {pc['g_fb_amortized_edge']}/{args.n_samples}"
    )
    md.append("")
    md.append(
        f"Amortized samples with positive residual corr: "
        f"g_ff {pc['g_ff_amortized_residual']}/{args.n_samples}, "
        f"g_fb {pc['g_fb_amortized_residual']}/{args.n_samples}"
    )
    md.append("")
    md_path.write_text("\n".join(md))
    print(f"wrote {args.output}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
