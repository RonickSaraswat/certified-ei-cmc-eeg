"""Run a Fisher-Information sweep over delay scales and observable modes.

Outputs a JSON report and a markdown summary table comparing the
identifiability of FF/FB connectivity under:

    delay_scale  ∈  {0, 0.5, 1, 2}        (distance multiplier)
    observable   ∈  {time, magnitude, complex, csd}

The central scientific question this script answers:
    Does spectral phase information (complex / csd) substantially increase the
    rank of the FIM block on (g_ff, g_fb) compared to the magnitude-only
    (magnitude) and time-domain (time) observables?

If yes, then conduction delays carry FF/FB connectivity information *through
spectral phase* — which is the core of Direction 1's claim.

Usage:
    python -m cmc_inverse.scripts.run_fim_sweep \
        --config cmc_inverse/configs/delayed_synthetic_v1.yaml \
        --output reports/fim_sweep/fim_sweep.json \
        --n-samples 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cmc_inverse.evaluation.fisher_information import DEFAULT_EEG_BANDS, BandSpec, fim_sweep
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _resolve_bands(names: list[str] | None) -> list[BandSpec]:
    """Resolve CLI band names to observable-side frequency windows."""
    if not names:
        return [("broadband", None)]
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


def _write_diag_heatmaps(results: list[dict], out_dir: Path) -> None:
    """Write FF/FB FIM diagonal maps as PNG heatmaps for visual inspection."""
    heatmap_rows = [r for r in results if "mean_g_ff_diag_map" in r]
    if not heatmap_rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    for row in heatmap_rows:
        band = str(row["band"])
        obs = str(row["observable"])
        scale = float(row["delay_scale"])
        for key, label in [
            ("mean_g_ff_diag_map", "g_ff"),
            ("mean_g_fb_diag_map", "g_fb"),
        ]:
            arr = np.asarray(row[key], dtype=np.float64)
            fig, ax = plt.subplots(figsize=(4.8, 4.2))
            im = ax.imshow(arr, cmap="magma", interpolation="nearest")
            ax.set_title(f"{label} FIM diag | {band} | {obs} | delay {scale:g}")
            ax.set_xlabel("source")
            ax.set_ylabel("target")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            safe = f"scale_{scale:g}_{band}_{obs}_{label}".replace(".", "p")
            fig.savefig(out_dir / f"{safe}.png", dpi=160)
            plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/fim_sweep/fim_sweep.json"))
    p.add_argument(
        "--n-samples", type=int, default=8, help="Number of synthetic samples to average FIM over."
    )
    p.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Override simulation length; default uses config simulation.n_steps."
        " Short signals are faster and still informative for rank counts.",
    )
    p.add_argument(
        "--wrt",
        choices=["g_ff_g_fb", "theta"],
        default="g_ff_g_fb",
        help="Parameter block to differentiate w.r.t.; default is global FF/FB.",
    )
    p.add_argument(
        "--observables",
        nargs="+",
        choices=["time", "magnitude", "complex", "csd"],
        default=["time", "magnitude", "complex", "csd"],
        help="Observable modes to sweep.",
    )
    p.add_argument(
        "--bands",
        nargs="*",
        default=None,
        help=(
            "Observable-side bands to sweep: all, broadband, or any of "
            f"{list(DEFAULT_EEG_BANDS)}. Default: broadband."
        ),
    )
    p.add_argument(
        "--delay-scales",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Distance multipliers for the delay sweep. Default [0.0, 0.5, 1.0, 2.0]."
            " Pass a single value (e.g. 1.0) to run only the matched-distance cell;"
            " useful for cutting broadband-CSD compute when only the subspace"
            " projection at delay_scale=1.0 is required."
        ),
    )
    p.add_argument(
        "--no-diag-heatmaps",
        action="store_true",
        help="Disable PNG heatmaps of global FF/FB FIM diagonal maps.",
    )
    p.add_argument(
        "--save-fim-matrices",
        action="store_true",
        help="Include mean FIM matrices for identifiable-subspace projection.",
    )
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    if args.n_steps is not None:
        sim_cfg = type(sim_cfg)(**{**sim_cfg.__dict__, "n_steps": args.n_steps})

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    samples = simulate_batch(sim_cfg, args.n_samples, rng)

    pivot = samples[0]
    model = InverseModel.from_config(
        cfg, lead_field=pivot.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    if model.use_delays:
        model.set_distances(pivot.distances)

    delay_scales = args.delay_scales if args.delay_scales is not None else [0.0, 0.5, 1.0, 2.0]
    results = fim_sweep(
        model,
        samples,
        delay_scales=delay_scales,
        observables=args.observables,
        bands=_resolve_bands(args.bands),
        wrt=args.wrt,
        save_fim_matrix=args.save_fim_matrices,
    )

    # Markdown summary table
    rows = []
    rows.append(
        "| delay_scale | band | observable | mean_rank | mean_condition | " "mean_total_info | n |"
    )
    rows.append("|---:|---|---|---:|---:|---:|---:|")
    for r in results:
        if r.get("n_samples", 0) == 0:
            rows.append(
                f"| {r['delay_scale']:.2f} | {r['band']} | {r['observable']} | "
                "err | err | err | 0 |"
            )
            continue
        rows.append(
            f"| {r['delay_scale']:.2f} | {r['band']} | {r['observable']} | "
            f"{r['mean_rank']:.1f} | {r['mean_condition']:.2e} | "
            f"{r['mean_total_info']:.2e} | {r['n_samples']} |"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(
            {
                "config_path": str(args.config),
                "wrt": args.wrt,
                "n_samples_per_cell": args.n_samples,
                "n_steps": int(sim_cfg.n_steps),
                "use_delays": bool(model.use_delays),
                "use_connectome": bool(model.use_connectome),
                "results": results,
            },
            f,
            indent=2,
            default=lambda x: (
                float(x) if isinstance(x, (np.floating, np.integer, torch.Tensor)) else str(x)
            ),
        )

    md_path = args.output.with_suffix(".md")
    md_path.write_text("# Fisher Information Sweep\n\n" + "\n".join(rows) + "\n")
    if args.wrt == "g_ff_g_fb" and not args.no_diag_heatmaps:
        _write_diag_heatmaps(results, args.output.with_name(args.output.stem + "_diag_maps"))

    print(f"Wrote {args.output}")
    print(f"Wrote {md_path}")
    if args.wrt == "g_ff_g_fb" and not args.no_diag_heatmaps:
        print(f"Wrote diag heatmaps to {args.output.with_name(args.output.stem + '_diag_maps')}")
    print()
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
