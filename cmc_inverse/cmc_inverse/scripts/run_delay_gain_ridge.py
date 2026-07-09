"""Delay-gain ridge diagnostic for the Track A methods paper.

The diagnostic fixes one synthetic anatomy, one set of local CMC parameters,
and one ground-truth FF/FB matrix. It then sweeps candidate conduction
velocities and a common FF/FB gain scale, simulates the deterministic EEG, and
computes broadband CSD mismatch to the deterministic target EEG.

This is not a conduction-velocity recovery experiment. It is a local
observation-surface diagnostic: if many wrong velocities and gain scales achieve
low CSD error, the spectral objective has a delay-gain plateau/ridge and the
paper should avoid claiming unique conduction-velocity recovery.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.eeg.observation import EEGForwardModel
from cmc_inverse.evaluation.fisher_information import (
    DEFAULT_EEG_BANDS,
    ObservableMode,
    _eeg_to_observable,
)
from cmc_inverse.training.simulate import (
    Anatomy,
    SimulationConfig,
    SimulationSample,
    sample_anatomy,
    simulate_one_with_anatomy,
)
from cmc_inverse.utils.config import load_config, make_simulation_config
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork, build_delay_steps

BandName = Literal["broadband", "delta", "theta", "alpha", "beta", "gamma"]


def _resolve_band(name: BandName) -> tuple[float, float] | None:
    if name == "broadband":
        return None
    return DEFAULT_EEG_BANDS[name]


def _nodes_from_sample(sample: SimulationSample) -> list[CMCNode]:
    params = sample.params.detach().cpu().numpy().astype(np.float64)
    return [
        CMCNode(
            tau_e=float(row[0]),
            tau_i=float(row[1]),
            H_e=float(row[2]),
            H_i=float(row[3]),
            gains=row[4:13].copy(),
        )
        for row in params
    ]


def _simulate_eeg(
    cfg: SimulationConfig,
    anatomy: Anatomy,
    sample: SimulationSample,
    v_cond: float,
    gain_scale: float,
) -> torch.Tensor:
    """Run deterministic EEG for a candidate delay/gain setting."""
    delay_steps = build_delay_steps(anatomy.distances, v_cond=v_cond, dt=cfg.dt)
    net = WholeBrainNetwork(
        nodes=_nodes_from_sample(sample),
        sc=anatomy.sc,
        delay_steps=delay_steps,
        g_ff=sample.g_ff.detach().cpu().numpy().astype(np.float64) * gain_scale,
        g_fb=sample.g_fb.detach().cpu().numpy().astype(np.float64) * gain_scale,
    )
    trajectory = net.simulate(cfg.n_steps, cfg.dt)
    forward = EEGForwardModel(anatomy.lead_field, noise_std=0.0)
    eeg = forward.observe(trajectory)
    return torch.from_numpy(eeg.astype(np.float32))


def _observable_loss(
    eeg: torch.Tensor,
    target: torch.Tensor,
    observable: ObservableMode,
    band: tuple[float, float] | None,
    fs: float,
) -> float:
    pred = _eeg_to_observable(eeg.float(), observable, band=band, fs=fs)
    return float(F.mse_loss(pred, target).detach().cpu().item())


def _plot_heatmap(
    out_png: Path,
    out_pdf: Path,
    velocities: np.ndarray,
    scales: np.ndarray,
    rel_mse: np.ndarray,
    truth_v: float,
    best_scale_by_v: np.ndarray,
) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 3.6),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )

    eps = 1e-12
    im = axes[0].imshow(
        np.log10(rel_mse + eps),
        origin="lower",
        aspect="auto",
        extent=[velocities[0], velocities[-1], scales[0], scales[-1]],
        cmap="magma_r",
    )
    axes[0].axvline(truth_v, color="white", lw=1.2, ls=":")
    axes[0].plot(velocities, best_scale_by_v, color="cyan", lw=1.4)
    axes[0].set_xlabel("candidate conduction velocity (mm/ms)")
    axes[0].set_ylabel("common FF/FB gain scale")
    axes[0].set_title("CSD error surface")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label("log10 relative MSE")

    best_by_v = rel_mse.min(axis=0)
    axes[1].semilogy(velocities, best_by_v, color="#1f77b4", lw=1.8)
    axes[1].axvline(truth_v, color="0.25", lw=1.2, ls=":")
    axes[1].set_xlabel("candidate conduction velocity (mm/ms)")
    axes[1].set_ylabel("best relative MSE")
    axes[1].set_title("Gain-optimized loss by velocity")
    axes[1].grid(True, alpha=0.25)

    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def _write_markdown(
    path: Path,
    payload: dict[str, object],
    figure_png: Path,
) -> None:
    thresholds = payload["threshold_counts"]
    best_wrong = payload["best_wrong_velocity"]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Delay-Gain Plateau/Ridge Diagnostic\n\n")
        fh.write(
            "This deterministic diagnostic fixes one synthetic anatomy, one local "
            "CMC parameter draw, and one FF/FB ground-truth matrix. It sweeps "
            "candidate conduction velocity and a common FF/FB gain scale, then "
            "computes CSD mismatch to the target EEG. It tests observation-surface "
            "degeneracy, not estimator recovery.\n\n"
        )
        fh.write("## Configuration\n\n")
        fh.write(f"- config: `{payload['config']}`\n")
        fh.write(f"- seed: `{payload['seed']}`\n")
        fh.write(f"- observable: `{payload['observable']}`\n")
        fh.write(f"- band: `{payload['band']}`\n")
        fh.write(f"- n_steps: `{payload['n_steps']}`\n")
        fh.write(f"- truth v_cond: `{payload['truth_v_cond']:.4f}` mm/ms\n")
        fh.write(f"- target observable power: `{payload['target_power']:.6e}`\n\n")

        fh.write("## Main Result\n\n")
        fh.write(
            f"- Best grid point: v_cond `{payload['best_velocity']:.4f}` mm/ms, "
            f"gain scale `{payload['best_gain_scale']:.4f}`, relative MSE "
            f"`{payload['best_relative_mse']:.6e}`.\n"
        )
        fh.write(
            f"- Best wrong-velocity point: v_cond "
            f"`{best_wrong['velocity']:.4f}` mm/ms, gain scale "
            f"`{best_wrong['gain_scale']:.4f}`, relative MSE "
            f"`{best_wrong['relative_mse']:.6e}`.\n\n"
        )
        fh.write("| relative-MSE threshold | grid points | distinct velocities |\n")
        fh.write("|---:|---:|---:|\n")
        for row in thresholds:
            fh.write(
                f"| {row['threshold']:.1e} | {row['grid_points']} | "
                f"{row['distinct_velocities']} |\n"
            )
        fh.write("\n")

        fh.write("## Interpretation\n\n")
        if int(payload["low_loss_wrong_velocities"]) > 0:
            fh.write(
                "The diagnostic supports a delay-gain plateau/ridge: at least "
                "one wrong conduction velocity attains low CSD error, and the "
                "grid shows a broad low-error spectral surface over candidate "
                "velocity and gain scale. The Track A paper can state that "
                "differentiable delays expose a non-unique spectral delay-gain "
                "surface, so conduction velocity should not be claimed as "
                "recovered without a dedicated identifiability analysis.\n\n"
            )
        else:
            fh.write(
                "This grid did not find a low-loss wrong-velocity alternative "
                "under the configured threshold. The Track A paper should keep "
                "the conservative wording: differentiable delays are part of "
                "the forward model, but conduction-velocity recovery is not "
                "validated here.\n\n"
            )
        fh.write(f"![Delay-gain ridge]({figure_png.name})\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observable", choices=["time", "magnitude", "complex", "csd"], default="csd")
    parser.add_argument(
        "--band",
        choices=["broadband", "delta", "theta", "alpha", "beta", "gamma"],
        default="broadband",
    )
    parser.add_argument("--v-min", type=float, default=4.0)
    parser.add_argument("--v-max", type=float, default=16.0)
    parser.add_argument("--n-v", type=int, default=25)
    parser.add_argument("--scale-min", type=float, default=0.5)
    parser.add_argument("--scale-max", type=float, default=1.5)
    parser.add_argument("--n-scale", type=int, default=25)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument(
        "--low-loss-threshold",
        type=float,
        default=1e-3,
        help="Relative-MSE threshold used for the written ridge/no-ridge conclusion.",
    )
    args = parser.parse_args(argv)

    cfg_dict = load_config(args.config)
    cfg = make_simulation_config(cfg_dict)
    cfg = replace(cfg, noise_std=0.0)
    if args.n_steps is not None:
        cfg = replace(cfg, n_steps=int(args.n_steps))

    rng = np.random.default_rng(args.seed)
    anatomy = sample_anatomy(cfg, rng)
    sample = simulate_one_with_anatomy(cfg, rng, anatomy)

    observable: ObservableMode = args.observable  # type: ignore[assignment]
    band = _resolve_band(args.band)  # type: ignore[arg-type]
    fs = 1000.0 / cfg.dt
    target = _eeg_to_observable(sample.eeg.float(), observable, band=band, fs=fs).detach()
    target_power = float(target.pow(2).mean().detach().cpu().item())
    normalizer = max(target_power, 1e-12)

    velocities = np.linspace(args.v_min, args.v_max, args.n_v, dtype=np.float64)
    scales = np.linspace(args.scale_min, args.scale_max, args.n_scale, dtype=np.float64)
    mse = np.empty((len(scales), len(velocities)), dtype=np.float64)

    for j, v_cond in enumerate(velocities):
        for i, scale in enumerate(scales):
            eeg = _simulate_eeg(cfg, anatomy, sample, float(v_cond), float(scale))
            mse[i, j] = _observable_loss(eeg, target, observable, band, fs=fs)

    rel_mse = mse / normalizer
    best_idx = np.unravel_index(int(np.argmin(rel_mse)), rel_mse.shape)
    best_scale_by_v = scales[np.argmin(rel_mse, axis=0)]
    best_by_v = rel_mse.min(axis=0)

    truth_v = float(cfg.v_cond)
    wrong_v_mask = np.abs(velocities - truth_v) > 1e-9
    wrong_rel = np.where(wrong_v_mask[None, :], rel_mse, np.inf)
    best_wrong_idx = np.unravel_index(int(np.argmin(wrong_rel)), wrong_rel.shape)
    low_loss_wrong_velocities = int(
        np.unique(velocities[(best_by_v <= args.low_loss_threshold) & wrong_v_mask]).size
    )

    threshold_counts = []
    for threshold in [1e-4, 1e-3, 1e-2, 5e-2]:
        mask = rel_mse <= threshold
        threshold_counts.append(
            {
                "threshold": threshold,
                "grid_points": int(mask.sum()),
                "distinct_velocities": int(np.unique(velocities[mask.any(axis=0)]).size),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_png = args.output_dir / "delay_gain_ridge.png"
    fig_pdf = args.output_dir / "delay_gain_ridge.pdf"
    _plot_heatmap(fig_png, fig_pdf, velocities, scales, rel_mse, truth_v, best_scale_by_v)

    payload: dict[str, object] = {
        "config": str(args.config),
        "seed": args.seed,
        "observable": observable,
        "band": args.band,
        "n_steps": cfg.n_steps,
        "truth_v_cond": truth_v,
        "target_power": target_power,
        "velocities": velocities.tolist(),
        "gain_scales": scales.tolist(),
        "relative_mse": rel_mse.tolist(),
        "best_velocity": float(velocities[best_idx[1]]),
        "best_gain_scale": float(scales[best_idx[0]]),
        "best_relative_mse": float(rel_mse[best_idx]),
        "best_wrong_velocity": {
            "velocity": float(velocities[best_wrong_idx[1]]),
            "gain_scale": float(scales[best_wrong_idx[0]]),
            "relative_mse": float(rel_mse[best_wrong_idx]),
        },
        "threshold_counts": threshold_counts,
        "low_loss_threshold": float(args.low_loss_threshold),
        "low_loss_wrong_velocities": low_loss_wrong_velocities,
        "figure_png": str(fig_png),
        "figure_pdf": str(fig_pdf),
    }

    json_path = args.output_dir / "summary.json"
    md_path = args.output_dir / "summary.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(md_path, payload, fig_png)

    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {fig_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
