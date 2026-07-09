"""Gate experiment: does a designed, source-localized input break the rank-R
exchangeability wall on edgewise FF/FB identifiability?

Background
----------
The resting/autonomous broadband-CSD FIM on the 2*R^2 edgewise FF/FB vector
collapses to effective rank ~ R (= number of regions). The diagnosis is source
*exchangeability*: under unstructured drive, every source that projects into a
target contributes drive with the same statistical signature, so a stationary
cross-spectrum can only constrain the per-target row aggregate, never the
individual edges. This script tests the fix: a KNOWN, source-localized input
(a sensory "kick" into layer-4 granular E_g of one region at a time) makes the
sources distinguishable, so stacking the per-source evoked responses should lift
the recoverable rank toward the full edgewise dimension.

No simulator changes are required: the localized stimulus is delivered through
the initial state x0 (an impulse into E_g), and the evoked response is the
network's deterministic impulse response, run through the existing differentiable
forward model. This is the impulse-response (Green's-function) form of the design;
a sustained-input / oddball form needs a one-line ext_input channel in the
simulator and is a follow-up, not part of this gate.

Designs compared (same observable type, same operating point, same anatomy):
  (A) AUTONOMOUS   - CSD of the response from the sample's natural x0.
                     Reproduces the rank ~ R wall.
  (B) EVOKED-MULTI - CSD of the stacked source-localized impulse responses,
                     one stimulated region per condition. Hypothesis: rank lifts.

Reported per design:
  * effective rank and condition number of the edgewise (2*R^2) FIM,
  * CRLB on a low-dimensional modulation (global FF gain, global FB gain) -
    the autism/predictive-coding-relevant "FF/FB balance" contrast.

PASS criterion (commit before reading the number):
  (B) edgewise rank materially exceeds (A) rank (target: > 2*R, ideally toward
  the lead-field-limited ceiling), AND the low-dim FF/FB-gain CRLB under (B)
  is at least ~2x tighter than under (A) on both directions.

Usage:
    python -m cmc_inverse.scripts.run_evoked_identifiability_gate \
        --config cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml \
        --output reports/evoked_gate/gate.json \
        --n-samples 2 --n-steps 160 --stim-amp 5.0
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
from cmc_inverse.evaluation.fisher_information import (
    _eeg_to_observable,
    _run_eeg_forward,
    identifiability_spectrum,
    marginal_crlb,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _jacobian_fwd(fn, x: torch.Tensor) -> torch.Tensor:
    """Forward-mode Jacobian of fn: R^P -> R^M, returned as [M, P].

    Loops over the P input basis vectors with jvp. This is memory-safe for the
    large CSD output dimension (reverse-mode vectorized over M would OOM on a
    laptop), and cheap here because P = 2*R^2 is small relative to M.
    """
    cols = []
    for i in range(x.numel()):
        v = torch.zeros_like(x)
        v[i] = 1.0
        _, jv = torch.autograd.functional.jvp(fn, x, v, strict=False)
        cols.append(jv.reshape(-1).detach())
    return torch.stack(cols, dim=1)  # [M, P]


def _raw_from_truth(g_true: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """softplus_inv(g_true / SC) on the SC support — the FIM coordinate system."""
    sc_eps = sc.clamp(min=1e-6)
    return torch.log(torch.expm1((g_true / sc_eps).clamp(min=1e-6)))


def _build_forward(model, sample, n_steps, observable, fs, band):
    """Return helpers closed over a single sample's operating point."""
    sc = sample.sc.float()
    R = int(sc.shape[0])
    params = sample.params.float()
    distances = sample.distances if model.use_delays else None
    simulator = model.simulator
    forward_model = model.forward_model
    model.set_lead_field(sample.lead_field)
    if model.use_delays:
        model.set_distances(sample.distances)

    def eeg_from(g_raw: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        g_ff = F.softplus(g_raw[: R * R]).reshape(R, R) * sc
        g_fb = F.softplus(g_raw[R * R :]).reshape(R, R) * sc
        return _run_eeg_forward(
            g_ff, g_fb, x0, params, simulator, forward_model, n_steps, distances
        )

    def obs(eeg: torch.Tensor) -> torch.Tensor:
        return _eeg_to_observable(eeg, observable, band=band, fs=fs)

    return R, eeg_from, obs


def _edgewise_fim(obs_fn, g_raw: torch.Tensor) -> dict:
    J = _jacobian_fwd(obs_fn, g_raw)  # [M, 2R^2]
    fim = J.T @ J
    spec = identifiability_spectrum(fim)
    return {
        "rank": int(spec["rank"]),
        "n_params": int(spec["n_params"]),
        "condition_number": float(spec["condition_number"]),
        "total_info": float(spec["total_info"]),
    }


def _lowdim_crlb(eeg_from, obs, sc: torch.Tensor, x0_list, base_raw: torch.Tensor) -> dict:
    """CRLB on a 2-parameter global modulation: (FF gain scale, FB gain scale).

    g_ff = softplus(base_ff + s_ff) * SC ; g_fb = softplus(base_fb + s_fb) * SC.
    s = (s_ff, s_fb) perturb every edge's raw gain by a shared scalar. The CRLB
    on s is the precision with which broadband CSD pins down overall FF / FB
    strength - the 'FF/FB balance' contrast that predictive-coding / ASD
    accounts care about.
    """
    R = int(sc.shape[0])

    def stacked_obs(s: torch.Tensor) -> torch.Tensor:
        g_raw = base_raw.clone()
        g_raw = torch.cat(
            [g_raw[: R * R] + s[0], g_raw[R * R :] + s[1]]
        )
        outs = [obs(eeg_from(g_raw, x0)) for x0 in x0_list]
        return torch.cat(outs)

    s0 = torch.zeros(2, requires_grad=True)
    J = _jacobian_fwd(stacked_obs, s0)  # [M, 2]
    fim2 = J.T @ J
    crlb = marginal_crlb(fim2, target_indices=[0, 1])
    var = crlb["crlb_var"]
    return {
        "fim_lowdim": fim2.tolist(),
        "crlb_var_ff": float(var[0]),
        "crlb_var_fb": float(var[1]),
        "crlb_sd_ff": float(var[0].clamp(min=0).sqrt()),
        "crlb_sd_fb": float(var[1].clamp(min=0).sqrt()),
        "condition_number": float(crlb["condition_number_nuisance"])
        if crlb["condition_number_nuisance"] == crlb["condition_number_nuisance"]
        else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-samples", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stim-amp", type=float, default=5.0)
    p.add_argument(
        "--stim-regions",
        type=int,
        default=None,
        help="How many regions to stimulate (default: all R). Fewer = faster, "
        "and tests how rank grows with the number of independent inputs.",
    )
    p.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    p.add_argument(
        "--band",
        default="broadband",
        help="broadband or low,high in Hz (e.g. 1,45) to cap the CSD dimension.",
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
    samples = simulate_batch(sim_cfg, args.n_samples, rng)

    pivot = samples[0]
    model = InverseModel.from_config(
        cfg, lead_field=pivot.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

    print(
        f"evoked identifiability gate: n_samples={args.n_samples}, "
        f"n_steps={args.n_steps}, stim_amp={args.stim_amp}, observable={args.observable}, "
        f"band={args.band}"
    )

    per_sample = []
    t0 = time.time()
    for idx, sample in enumerate(samples):
        s_t0 = time.time()
        R, eeg_from, obs = _build_forward(
            model, sample, args.n_steps, args.observable, fs, band
        )
        base_raw = torch.cat(
            [
                _raw_from_truth(sample.g_ff.float(), sample.sc.float()).reshape(-1),
                _raw_from_truth(sample.g_fb.float(), sample.sc.float()).reshape(-1),
            ]
        ).detach()

        x0_nat = sample.trajectory[0].float()
        n_stim = args.stim_regions or R
        stim_regions = list(range(min(n_stim, R)))

        # Source-localized impulse initial states: kick into E_g of region j.
        x0_evoked = []
        for j in stim_regions:
            x0_j = x0_nat.clone()
            x0_j[j, _IDX_EG] = x0_j[j, _IDX_EG] + args.stim_amp
            x0_evoked.append(x0_j)

        # (A) AUTONOMOUS edgewise FIM
        def obs_A(g_raw: torch.Tensor) -> torch.Tensor:
            return obs(eeg_from(g_raw, x0_nat))

        fim_A = _edgewise_fim(obs_A, base_raw.clone().requires_grad_(True))

        # (B) EVOKED-MULTI edgewise FIM (stack per-source impulse responses)
        def obs_B(g_raw: torch.Tensor) -> torch.Tensor:
            return torch.cat([obs(eeg_from(g_raw, x0)) for x0 in x0_evoked])

        fim_B = _edgewise_fim(obs_B, base_raw.clone().requires_grad_(True))

        # Low-dim FF/FB-balance CRLB under each design
        crlb_A = _lowdim_crlb(eeg_from, obs, sample.sc.float(), [x0_nat], base_raw)
        crlb_B = _lowdim_crlb(eeg_from, obs, sample.sc.float(), x0_evoked, base_raw)

        rec = {
            "sample": idx,
            "R": R,
            "n_stim_regions": len(stim_regions),
            "edgewise": {"autonomous": fim_A, "evoked_multi": fim_B},
            "lowdim_crlb": {"autonomous": crlb_A, "evoked_multi": crlb_B},
        }
        per_sample.append(rec)
        print(
            f"  sample {idx + 1}/{len(samples)}  "
            f"rank A={fim_A['rank']}  rank B={fim_B['rank']}  (2R^2={2 * R * R})  "
            f"| lowdim CRLB sd FF A={crlb_A['crlb_sd_ff']:.3g}->B={crlb_B['crlb_sd_ff']:.3g}  "
            f"FB A={crlb_A['crlb_sd_fb']:.3g}->B={crlb_B['crlb_sd_fb']:.3g}  "
            f"({time.time() - s_t0:.1f}s)"
        )

    # Aggregate
    rA = [s["edgewise"]["autonomous"]["rank"] for s in per_sample]
    rB = [s["edgewise"]["evoked_multi"]["rank"] for s in per_sample]
    summary = {
        "config": str(args.config),
        "n_samples": args.n_samples,
        "n_steps": args.n_steps,
        "stim_amp": args.stim_amp,
        "observable": args.observable,
        "band": args.band,
        "R": per_sample[0]["R"],
        "mean_rank_autonomous": float(np.mean(rA)),
        "mean_rank_evoked_multi": float(np.mean(rB)),
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "per_sample": per_sample,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    print(
        f"\nMEAN edgewise rank: autonomous={summary['mean_rank_autonomous']:.1f}  "
        f"evoked_multi={summary['mean_rank_evoked_multi']:.1f}  (2R^2={2 * per_sample[0]['R'] ** 2})"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
