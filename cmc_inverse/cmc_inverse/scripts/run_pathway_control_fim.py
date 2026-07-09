"""Control experiment: WHY is FB recoverable and FF not? (observability vs masking)

The global-contrast recovery showed feedback (FB) gain is coarsely recoverable
under designed input while feedforward (FF) is not. Two confounded explanations:

  H1 (observational proximity): the lead field observes E_s (alpha_s=1, alpha_d=0);
      FB terminates on E_s (observed), FF terminates on E_g (granular layer-4,
      which is NEVER in the observation y = alpha_s*v_Es + alpha_d*v_Ed).
  H2 (injection masking): the evoked impulse goes into E_g, FF's own target, so
      it specifically masks FF.

This script computes the low-dimensional Cramer-Rao bound on the GLOBAL FF gain
and GLOBAL FB gain under the evoked multi-input design, while varying:
  * the observation mixing (alpha_s, alpha_d), and
  * the injected population (E_s=0, E_g=2, E_d=4),
both set consistently in the differentiable forward model.

The CRLB is deterministic at the operating point, so a handful of anatomies
suffice -- no n=32 recovery averaging needed.

Decisive reads (committed before running):
  * If FF CRLB stays large for EVERY injection site -> FF's failure is
    observability (E_g unobservable), not masking. H1 supported, H2 rejected.
  * If FB CRLB blows up when alpha_s -> 0 (observe E_d only) -> FB's recoverability
    came from observing E_s. H1 supported.
  * If moving the injection OFF E_g sharply lowers FF CRLB -> H2 (masking) was
    the cause after all.

Usage:
    python -m cmc_inverse.scripts.run_pathway_control_fim \
        --config cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml \
        --output reports/pathway_control/crlb.json \
        --n-anatomies 6 --n-steps 160 --stim-amp 5.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.evaluation.fisher_information import (
    _eeg_to_observable,
    _run_eeg_forward,
    marginal_crlb,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

# membrane-potential indices within the 12-dim state (v[0:6], u[6:12])
POP_IDX = {"E_s": 0, "E_g": 2, "E_d": 4}

# (alpha_s, alpha_d, injected population) conditions
CONDITIONS = [
    ("obsEs_injEg", 1.0, 0.0, "E_g"),  # baseline (reproduces the asymmetry)
    ("obsEs_injEs", 1.0, 0.0, "E_s"),  # unmask E_g: if FF still dead -> not masking
    ("obsEs_injEd", 1.0, 0.0, "E_d"),  # inject FB source
    ("obsEd_injEg", 0.0, 1.0, "E_g"),  # observe E_d: does FB lose its advantage?
    ("obsBoth_injEg", 0.5, 0.5, "E_g"),  # observe both pyramidal pops
]


def _jvp_cols(fn, x):
    cols = []
    for i in range(x.numel()):
        v = torch.zeros_like(x)
        v[i] = 1.0
        _, jv = torch.autograd.functional.jvp(fn, x, v, strict=False)
        cols.append(jv.reshape(-1).detach())
    return torch.stack(cols, dim=1)


def _raw_from_truth(g, sc):
    sc_eps = sc.clamp(min=1e-6)
    return torch.log(torch.expm1((g / sc_eps).clamp(min=1e-6)))


def _lowdim_crlb(model, sample, x0_list, observable, fs, band, n_steps):
    """CRLB on (global FF gain shift, global FB gain shift) for one anatomy."""
    sc = sample.sc.float()
    R = int(sc.shape[0])
    params = sample.params.float()
    distances = sample.distances if model.use_delays else None
    base = torch.cat([
        _raw_from_truth(sample.g_ff.float(), sc).reshape(-1),
        _raw_from_truth(sample.g_fb.float(), sc).reshape(-1),
    ]).detach()

    def stacked_obs(s):
        g_ff = F.softplus(base[: R * R] + s[0]).reshape(R, R) * sc
        g_fb = F.softplus(base[R * R :] + s[1]).reshape(R, R) * sc
        outs = []
        for x0 in x0_list:
            eeg = _run_eeg_forward(
                g_ff, g_fb, x0, params, model.simulator, model.forward_model, n_steps, distances
            )
            outs.append(_eeg_to_observable(eeg, observable, band=band, fs=fs))
        return torch.cat(outs)

    s0 = torch.zeros(2, requires_grad=True)
    J = _jvp_cols(stacked_obs, s0)
    fim2 = J.T @ J
    crlb = marginal_crlb(fim2, target_indices=[0, 1])
    var = crlb["crlb_var"]
    return float(var[0].clamp(min=0).sqrt()), float(var[1].clamp(min=0).sqrt())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-anatomies", type=int, default=6)
    p.add_argument("--n-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stim-amp", type=float, default=5.0)
    p.add_argument("--stim-regions", type=int, default=None)
    p.add_argument("--observable", default="csd", choices=["csd", "complex"])
    p.add_argument("--band", default="1,45")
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

    print(f"pathway control (low-dim FF/FB CRLB), n_anat={args.n_anatomies}, n_steps={args.n_steps}")
    results = {}
    t0 = time.time()
    for name, a_s, a_d, pop in CONDITIONS:
        model.forward_model.alpha_superficial = a_s
        model.forward_model.alpha_deep = a_d
        inj = POP_IDX[pop]
        ff_sds, fb_sds = [], []
        for sample in samples:
            R = int(sample.sc.shape[0])
            model.set_lead_field(sample.lead_field)
            if model.use_delays:
                model.set_distances(sample.distances)
            x0_nat = torch.zeros(R, 12)
            n_stim = args.stim_regions or R
            x0_list = []
            for j in range(min(n_stim, R)):
                x0j = x0_nat.clone()
                x0j[j, inj] = x0j[j, inj] + args.stim_amp
                x0_list.append(x0j)
            ff, fb = _lowdim_crlb(model, sample, x0_list, args.observable, fs, band, args.n_steps)
            ff_sds.append(ff)
            fb_sds.append(fb)
        results[name] = {
            "alpha_s": a_s, "alpha_d": a_d, "inject": pop,
            "crlb_sd_ff_median": float(np.median(ff_sds)),
            "crlb_sd_fb_median": float(np.median(fb_sds)),
            "crlb_sd_ff_all": ff_sds, "crlb_sd_fb_all": fb_sds,
        }
        print(
            f"  {name:16s} obs(a_s={a_s},a_d={a_d}) inj={pop:3s} | "
            f"CRLB sd  FF={np.median(ff_sds):8.3g}  FB={np.median(fb_sds):8.3g}"
        )

    summary = {
        "config": str(args.config), "n_anatomies": args.n_anatomies,
        "n_steps": args.n_steps, "stim_amp": args.stim_amp, "band": args.band,
        "note": "lower CRLB sd = more identifiable. observation y mixes E_s(0) and E_d(4); E_g(2) is never observed.",
        "conditions": results, "elapsed_minutes": (time.time() - t0) / 60.0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
