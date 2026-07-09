"""Matched recovery test: does designed input recover the GLOBAL FF/FB gain level?

The evoked-identifiability gate showed that source-localized input improves the
Fisher information on the *global* 2-parameter FF/FB-balance contrast by ~2x
(volume-controlled). This script is the matched recovery test for that exact
quantity. Per-target / per-edge recovery (run_evoked_recovery) targets something
the gate did NOT promise and is dispersion-dominated; here the estimand is the
single global FF gain and global FB gain of each anatomy.

Truth: gain_mode = scalar_times_sc, so each anatomy has one global g_ff_val and
one g_fb_val (drawn per anatomy), with g = g_val * SC exactly. We recover one
scalar gain per direction by MAP, under two observation designs, on honest NumPy
target data (nearest-int delays; no inverse crime). Recovery is scored ACROSS
anatomies: Pearson r and RMSE between the true and inferred global gains.

PASS: evoked across-anatomy recovery (r up, RMSE down) clearly beats autonomous,
on both FF and FB. If autonomous already recovers the global level well and
evoked does not improve it, the design's CRLB gain does not convert even for the
quantity it was supposed to help, and we commit to the identifiability paper.

Usage:
    python -m cmc_inverse.scripts.run_global_contrast_recovery \
        --config cmc_inverse/configs/delayed_synthetic_v1.yaml \
        --output reports/global_contrast/recovery.json \
        --n-samples 32 --iters 200 --n-steps 200 --stim-amp 5.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.cmc.node_torch import _IDX_EG
from cmc_inverse.evaluation.fisher_information import _eeg_to_observable, _run_eeg_forward
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.run_evoked_recovery import _numpy_target_eeg
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _fit_global(target_obs, x0_list, sample, model, n_steps, observable, fs, band, iters, lr):
    """MAP-fit a single global FF gain and FB gain scalar to a target observable."""
    sc = sample.sc.float()
    params = sample.params.float()
    distances = sample.distances if model.use_delays else None
    raw_ff = torch.zeros((), requires_grad=True)
    raw_fb = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([raw_ff, raw_fb], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        g_ff = F.softplus(raw_ff) * sc
        g_fb = F.softplus(raw_fb) * sc
        outs = []
        for x0 in x0_list:
            eeg = _run_eeg_forward(
                g_ff, g_fb, x0, params, model.simulator, model.forward_model, n_steps, distances
            )
            outs.append(_eeg_to_observable(eeg, observable, band=band, fs=fs))
        F.mse_loss(torch.cat(outs), target_obs).backward()
        opt.step()
    return float(F.softplus(raw_ff.detach())), float(F.softplus(raw_fb.detach()))


def _true_global(g: torch.Tensor, sc: torch.Tensor) -> float:
    """Recover the global scalar g_val from g = g_val * SC on the support."""
    m = sc > 1e-6
    return float((g[m] / sc[m]).median())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stim-amp", type=float, default=5.0)
    p.add_argument("--stim-regions", type=int, default=None)
    p.add_argument("--observable", default="csd", choices=["csd", "complex"])
    p.add_argument("--band", default="1,45", help="broadband or low,high in Hz")
    args = p.parse_args(argv)

    band = None
    if args.band != "broadband":
        lo, hi = (float(x) for x in args.band.split(","))
        band = (lo, hi)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.gain_mode = "scalar_times_sc"  # one global FF/FB gain per anatomy
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, args.n_samples, rng)
    pivot = samples[0]
    model = InverseModel.from_config(
        cfg, lead_field=pivot.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

    print(
        f"global-contrast recovery: n={args.n_samples}, iters={args.iters}, "
        f"n_steps={args.n_steps}, stim_amp={args.stim_amp}, band={args.band}"
    )
    rows = []
    t0 = time.time()
    for idx, sample in enumerate(samples):
        s_t0 = time.time()
        R = int(sample.sc.shape[0])
        model.set_lead_field(sample.lead_field)
        if model.use_delays:
            model.set_distances(sample.distances)

        x0_nat = torch.zeros(R, 12)
        n_stim = args.stim_regions or R
        stim_list = list(range(min(n_stim, R)))
        x0_evoked = []
        for j in stim_list:
            x0_j = x0_nat.clone()
            x0_j[j, _IDX_EG] = x0_j[j, _IDX_EG] + args.stim_amp
            x0_evoked.append(x0_j)

        def tgt(stim, seed):
            eeg = _numpy_target_eeg(
                sample, stim, args.stim_amp, args.n_steps, sim_cfg.dt, sim_cfg.noise_std, seed
            )
            return _eeg_to_observable(eeg, args.observable, band=band, fs=fs).detach()

        tgt_auto = tgt(None, args.seed + 1000 + idx)
        tgt_evoked = torch.cat([tgt(j, args.seed + 2000 + idx * 100 + j) for j in stim_list])

        true_ff = _true_global(sample.g_ff.float(), sample.sc.float())
        true_fb = _true_global(sample.g_fb.float(), sample.sc.float())
        ff_a, fb_a = _fit_global(
            tgt_auto, [x0_nat], sample, model, args.n_steps, args.observable, fs, band, args.iters, args.lr
        )
        ff_e, fb_e = _fit_global(
            tgt_evoked, x0_evoked, sample, model, args.n_steps, args.observable, fs, band, args.iters, args.lr
        )
        rows.append(
            {"sample": idx, "true_ff": true_ff, "true_fb": true_fb,
             "auto_ff": ff_a, "auto_fb": fb_a, "evoked_ff": ff_e, "evoked_fb": fb_e}
        )
        print(
            f"  sample {idx + 1}/{len(samples)}  "
            f"FF true={true_ff:.2f} auto={ff_a:.2f} evoked={ff_e:.2f} | "
            f"FB true={true_fb:.2f} auto={fb_a:.2f} evoked={fb_e:.2f}  ({time.time() - s_t0:.1f}s)"
        )

    def corr(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")

    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    tff = [r["true_ff"] for r in rows]; tfb = [r["true_fb"] for r in rows]
    summary = {
        "config": str(args.config),
        "gain_mode": "scalar_times_sc",
        "n_samples": args.n_samples,
        "iters": args.iters,
        "n_steps": args.n_steps,
        "stim_amp": args.stim_amp,
        "band": args.band,
        "recovery": {
            "FF": {
                "corr_autonomous": corr(tff, [r["auto_ff"] for r in rows]),
                "corr_evoked": corr(tff, [r["evoked_ff"] for r in rows]),
                "rmse_autonomous": rmse(tff, [r["auto_ff"] for r in rows]),
                "rmse_evoked": rmse(tff, [r["evoked_ff"] for r in rows]),
            },
            "FB": {
                "corr_autonomous": corr(tfb, [r["auto_fb"] for r in rows]),
                "corr_evoked": corr(tfb, [r["evoked_fb"] for r in rows]),
                "rmse_autonomous": rmse(tfb, [r["auto_fb"] for r in rows]),
                "rmse_evoked": rmse(tfb, [r["evoked_fb"] for r in rows]),
            },
        },
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "per_sample": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    rec = summary["recovery"]
    print(
        f"\nACROSS-ANATOMY recovery of global gain (n={args.n_samples}):\n"
        f"  FF  corr: autonomous={rec['FF']['corr_autonomous']:+.3f}  evoked={rec['FF']['corr_evoked']:+.3f}"
        f"   | RMSE: auto={rec['FF']['rmse_autonomous']:.3f} evoked={rec['FF']['rmse_evoked']:.3f}\n"
        f"  FB  corr: autonomous={rec['FB']['corr_autonomous']:+.3f}  evoked={rec['FB']['corr_evoked']:+.3f}"
        f"   | RMSE: auto={rec['FB']['rmse_autonomous']:.3f} evoked={rec['FB']['rmse_evoked']:.3f}"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
