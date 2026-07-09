"""Does designed multi-input observation RECOVER FF/FB gains where resting CSD fails?

This is the positive analog of the Cell-A control. Cell A showed that MAP on the
autonomous broadband CSD recovers edgewise-truth FF/FB gains at ~0 residual
correlation (the rank-R exchangeability wall). The evoked-identifiability gate
then showed that source-localized input lifts the recoverable rank and tightens
the low-dim FF/FB CRLB. Identifiability (CRLB) is necessary but not sufficient,
so here we test the estimator directly: run MAP under both observation designs on
the SAME anatomies and score the residual-edge-gain metric against baselines.

Designs (within-anatomy A/B):
  AUTONOMOUS   - MAP fits the CSD of the response from the natural x0
                 (reproduces Cell A).
  EVOKED-MULTI - MAP fits the stacked CSDs of K source-localized impulse
                 responses (a known sensory kick into layer-4 E_g per region).

Recovery is scored on residual gains g/SC over the structural support, exactly as
in run_map_baseline, with structural-base and sample-mean baselines. A real
positive result requires EVOKED MAP to beat both baselines on both directions
AND to clearly exceed the AUTONOMOUS recovery on the same anatomies.

Usage:
    python -m cmc_inverse.scripts.run_evoked_recovery \
        --config cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml \
        --output reports/evoked_recovery/per_target.json \
        --param-mode edgewise_per_target \
        --n-samples 8 --iters 150 --n-steps 160 --stim-amp 5.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.cmc.node_torch import _IDX_EG
from cmc_inverse.eeg.observation import EEGForwardModel
from cmc_inverse.evaluation.fisher_information import _eeg_to_observable, _run_eeg_forward
from cmc_inverse.evaluation.recovery_metrics import residual_gain_metrics
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork


def _numpy_target_eeg(sample, stim_region, amp, n_steps, dt, noise_std, seed):
    """Honest target EEG from the NumPy generator (nearest-integer delays).

    This is the *no-inverse-crime* data path: the target is produced by the
    NumPy CMC with zero-order-hold integer delays, while MAP inverts with the
    differentiable fractional-delay simulator. stim_region=None gives the
    autonomous recording (must reproduce the Cell-A ~0 recovery); an integer
    delivers a localized layer-4 impulse into that region.
    """
    p = sample.params.numpy()
    nodes = [
        CMCNode(tau_e=float(r[0]), tau_i=float(r[1]), H_e=float(r[2]), H_i=float(r[3]))
        for r in p
    ]
    net = WholeBrainNetwork(
        nodes=nodes,
        sc=sample.sc.numpy().astype("float64"),
        delay_steps=sample.delay_steps.numpy(),
        g_ff=sample.g_ff.numpy().astype("float64"),
        g_fb=sample.g_fb.numpy().astype("float64"),
    )
    init = net.zero_state()
    if stim_region is not None:
        init[stim_region, _IDX_EG] += amp
    traj = net.simulate(n_steps, dt, initial_state=init)
    fm = EEGForwardModel(sample.lead_field.numpy().astype("float64"), noise_std=noise_std)
    import numpy as _np

    eeg = fm.observe(traj, rng=_np.random.default_rng(seed))
    return torch.from_numpy(eeg.astype("float32"))


def _expand(raw_ff: torch.Tensor, raw_fb: torch.Tensor, sc: torch.Tensor, mode: str):
    """Map raw params to complete coupling matrices under the chosen parameterization."""
    R = sc.shape[0]
    if mode == "edgewise_per_target":
        g_ff = F.softplus(raw_ff).unsqueeze(1) * sc  # [R,1]*[R,R] broadcast over src
        g_fb = F.softplus(raw_fb).unsqueeze(1) * sc
    else:  # edgewise
        g_ff = F.softplus(raw_ff).reshape(R, R) * sc
        g_fb = F.softplus(raw_fb).reshape(R, R) * sc
    return g_ff, g_fb


def _init_raw(R: int, mode: str):
    if mode == "edgewise_per_target":
        return torch.zeros(R, requires_grad=True), torch.zeros(R, requires_grad=True)
    return torch.zeros(R * R, requires_grad=True), torch.zeros(R * R, requires_grad=True)


def _structural_base(model, sc: torch.Tensor) -> torch.Tensor:
    op = getattr(model, "connectome_op", None)
    return op(sc) if op is not None else sc


def _fit_design(
    target_obs: torch.Tensor,
    x0_list,
    sample,
    model,
    n_steps: int,
    observable: str,
    fs: float,
    band,
    mode: str,
    iters: int,
    lr: float,
):
    """MAP-fit raw FF/FB params to a target stacked observable; return pred matrices."""
    sc = sample.sc.float()
    R = int(sc.shape[0])
    params = sample.params.float()
    distances = sample.distances if model.use_delays else None
    simulator, forward_model = model.simulator, model.forward_model

    def stacked_obs(raw_ff, raw_fb):
        g_ff, g_fb = _expand(raw_ff, raw_fb, sc, mode)
        outs = []
        for x0 in x0_list:
            eeg = _run_eeg_forward(
                g_ff, g_fb, x0, params, simulator, forward_model, n_steps, distances
            )
            outs.append(_eeg_to_observable(eeg, observable, band=band, fs=fs))
        return torch.cat(outs)

    raw_ff, raw_fb = _init_raw(R, mode)
    opt = torch.optim.Adam([raw_ff, raw_fb], lr=lr)
    first = last = float("nan")
    for it in range(iters):
        opt.zero_grad()
        pred = stacked_obs(raw_ff, raw_fb)
        loss = F.mse_loss(pred, target_obs)
        loss.backward()
        opt.step()
        if it == 0:
            first = float(loss.detach())
        last = float(loss.detach())
    with torch.no_grad():
        g_ff, g_fb = _expand(raw_ff.detach(), raw_fb.detach(), sc, mode)
    return g_ff, g_fb, first, last


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--param-mode", default="edgewise_per_target",
        choices=["edgewise", "edgewise_per_target"],
    )
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--n-steps", type=int, default=160)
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
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, args.n_samples, rng)
    pivot = samples[0]
    model = InverseModel.from_config(
        cfg, lead_field=pivot.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

    # sample-mean baseline truth
    mean_ff = torch.stack([s.g_ff.float() for s in samples]).mean(0)
    mean_fb = torch.stack([s.g_fb.float() for s in samples]).mean(0)

    print(
        f"evoked recovery: mode={args.param_mode}, n={args.n_samples}, iters={args.iters}, "
        f"n_steps={args.n_steps}, stim_amp={args.stim_amp}, band={args.band}"
    )
    rows = []
    t0 = time.time()
    for idx, sample in enumerate(samples):
        s_t0 = time.time()
        sc = sample.sc.float()
        R = int(sc.shape[0])
        model.set_lead_field(sample.lead_field)
        if model.use_delays:
            model.set_distances(sample.distances)
        params = sample.params.float()
        distances = sample.distances if model.use_delays else None

        x0_nat = torch.zeros(R, 12)  # matches the NumPy generator's zero_state
        n_stim = args.stim_regions or R
        stim_list = list(range(min(n_stim, R)))
        x0_evoked = []
        for j in stim_list:
            x0_j = x0_nat.clone()
            x0_j[j, _IDX_EG] = x0_j[j, _IDX_EG] + args.stim_amp
            x0_evoked.append(x0_j)

        # Honest targets: NumPy generator, nearest-int delays, independent sensor
        # noise per condition. MAP below inverts with the differentiable
        # fractional-delay simulator -> no inverse crime, comparable to Cell A.
        def tgt_obs(stim_region, seed):
            eeg = _numpy_target_eeg(
                sample, stim_region, args.stim_amp, args.n_steps, sim_cfg.dt,
                sim_cfg.noise_std, seed,
            )
            return _eeg_to_observable(eeg, args.observable, band=band, fs=fs).detach()

        tgt_auto = tgt_obs(None, args.seed + 1000 + idx)
        tgt_evoked = torch.cat(
            [tgt_obs(j, args.seed + 2000 + idx * 100 + j) for j in stim_list]
        )

        gff_auto, gfb_auto, fa0, fa1 = _fit_design(
            tgt_auto, [x0_nat], sample, model, args.n_steps, args.observable, fs, band,
            args.param_mode, args.iters, args.lr,
        )
        gff_evo, gfb_evo, fe0, fe1 = _fit_design(
            tgt_evoked, x0_evoked, sample, model, args.n_steps, args.observable, fs, band,
            args.param_mode, args.iters, args.lr,
        )

        sc_np = sc.numpy()
        sbase = _structural_base(model, sc).detach().numpy()
        rec = {
            "sample": idx,
            "autonomous": {
                "g_ff": residual_gain_metrics(sample.g_ff.numpy(), gff_auto.numpy(), sc_np),
                "g_fb": residual_gain_metrics(sample.g_fb.numpy(), gfb_auto.numpy(), sc_np),
            },
            "evoked": {
                "g_ff": residual_gain_metrics(sample.g_ff.numpy(), gff_evo.numpy(), sc_np),
                "g_fb": residual_gain_metrics(sample.g_fb.numpy(), gfb_evo.numpy(), sc_np),
            },
            "structural_base": {
                "g_ff": residual_gain_metrics(sample.g_ff.numpy(), sbase, sc_np),
                "g_fb": residual_gain_metrics(sample.g_fb.numpy(), sbase, sc_np),
            },
            "sample_mean": {
                "g_ff": residual_gain_metrics(sample.g_ff.numpy(), mean_ff.numpy(), sc_np),
                "g_fb": residual_gain_metrics(sample.g_fb.numpy(), mean_fb.numpy(), sc_np),
            },
        }
        rows.append(rec)
        print(
            f"  sample {idx + 1}/{len(samples)}  "
            f"resid FF auto={rec['autonomous']['g_ff']['corr_residual']:+.3f} "
            f"evoked={rec['evoked']['g_ff']['corr_residual']:+.3f} | "
            f"FB auto={rec['autonomous']['g_fb']['corr_residual']:+.3f} "
            f"evoked={rec['evoked']['g_fb']['corr_residual']:+.3f}  ({time.time() - s_t0:.1f}s)"
        )

    def m(design, direction):
        return float(np.nanmean([r[design][direction]["corr_residual"] for r in rows]))

    summary = {
        "config": str(args.config),
        "param_mode": args.param_mode,
        "n_samples": args.n_samples,
        "iters": args.iters,
        "n_steps": args.n_steps,
        "stim_amp": args.stim_amp,
        "band": args.band,
        "means": {
            f"{design}_{d}": m(design, d)
            for design in ["autonomous", "evoked", "structural_base", "sample_mean"]
            for d in ["g_ff", "g_fb"]
        },
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "per_sample": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float))
    mm = summary["means"]
    print(
        f"\nMEAN residual corr:\n"
        f"  FF  autonomous={mm['autonomous_g_ff']:+.4f}  evoked={mm['evoked_g_ff']:+.4f}  "
        f"struct={mm['structural_base_g_ff']:+.4f}  sample-mean={mm['sample_mean_g_ff']:+.4f}\n"
        f"  FB  autonomous={mm['autonomous_g_fb']:+.4f}  evoked={mm['evoked_g_fb']:+.4f}  "
        f"struct={mm['structural_base_g_fb']:+.4f}  sample-mean={mm['sample_mean_g_fb']:+.4f}"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
