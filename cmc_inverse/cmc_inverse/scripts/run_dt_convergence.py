"""Numerical-convergence check for the forward-Euler step size dt.

Reviewer concern (Track A): dt = 1 ms may be too coarse for accurate
integration of the delayed CMC forward model. This script holds a single
anatomy and its per-region CMC parameters fixed, then re-runs the exact
NumPy ground-truth simulator at several dt values with total duration held
fixed and observation noise turned off, so the only thing that changes is the
integration/delay-discretisation error.

It reports, against the finest-dt reference:
  * relative L2 error of the noise-free scalp EEG (downsampled to the common
    1 ms grid), and
  * relative L2 error of the broadband-CSD observation vector on the common
    frequency bins.

Usage:
    python -m cmc_inverse.scripts.run_dt_convergence \
        --config cmc_inverse/configs/delayed_synthetic_v2_per_target.yaml \
        --seed 0 --duration-ms 500 \
        --dts 1.0 0.5 0.25 0.1 \
        --band 1 45
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.eeg.observation import EEGForwardModel
from cmc_inverse.training.simulate import _sample_params, sample_anatomy
from cmc_inverse.utils.config import load_config, make_simulation_config
from cmc_inverse.wholebrain.simulator import WholeBrainNetwork, build_delay_steps


def _broadband_csd(eeg: np.ndarray, dt_ms: float, f_lo: float, f_hi: float):
    """Single-segment broadband CSD upper-triangle (incl. diagonal) as a
    real-valued vector, returned with its frequency axis in Hz.

    eeg: (T+1, C) noise-free scalp EEG.
    """
    x = eeg - eeg.mean(axis=0, keepdims=True)
    n = x.shape[0]
    fs = 1000.0 / dt_ms  # dt is in ms -> fs in Hz
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Normalise by N so amplitudes are comparable across dt (different sample
    # counts at fixed duration). Without this the raw rfft magnitude scales with
    # N and dt comparisons are dominated by the N-scaling, not integration error.
    X = np.fft.rfft(x, axis=0) / n  # (F, C)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    Xb = X[band]  # (Fb, C)
    fb = freqs[band]
    C = x.shape[1]
    iu = np.triu_indices(C)  # diagonal + upper triangle
    # CSD[f, c1, c2] = X[f, c1] * conj(X[f, c2])
    csd = Xb[:, iu[0]] * np.conj(Xb[:, iu[1]])  # (Fb, n_pairs)
    vec = np.concatenate([csd.real.ravel(), csd.imag.ravel()])
    return fb, vec


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.linalg.norm(a - b) / denom)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration-ms", type=float, default=500.0)
    p.add_argument("--dts", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1])
    p.add_argument("--band", type=float, nargs=2, default=[1.0, 45.0],
                   help="broadband CSD comparison band in Hz (low high)")
    p.add_argument("--output", type=str,
                   default="reports/dt_convergence/dt_convergence.json")
    args = p.parse_args(argv)

    cfg_raw = load_config(args.config)
    scfg = make_simulation_config(cfg_raw)

    # Fix one anatomy and one set of per-region CMC params across all dt.
    rng = np.random.default_rng(args.seed)
    anatomy = sample_anatomy(scfg, rng)
    R = scfg.n_regions
    params_list = [_sample_params(scfg, rng) for _ in range(R)]
    nodes = [
        CMCNode(tau_e=float(q[0]), tau_i=float(q[1]), H_e=float(q[2]), H_i=float(q[3]))
        for q in params_list
    ]

    # Per-target gain truth, drawn once and shared across dt.
    a_ff = rng.uniform(*scfg.g_ff_range, size=(R,))
    a_fb = rng.uniform(*scfg.g_fb_range, size=(R,))
    g_ff_full = anatomy.sc * a_ff[:, None]
    g_fb_full = anatomy.sc * a_fb[:, None]

    L = anatomy.lead_field  # (C, R)
    alpha_s, alpha_d = 1.0, 0.0  # main-analysis source mixing

    results = {}
    eeg_by_dt = {}
    csd_by_dt = {}
    fb_by_dt = {}

    dts = sorted(args.dts, reverse=True)  # coarse -> fine
    for dt in dts:
        n_steps = int(round(args.duration_ms / dt))
        delay_steps = build_delay_steps(anatomy.distances, scfg.v_cond, dt)
        net = WholeBrainNetwork(
            nodes=nodes, sc=anatomy.sc, delay_steps=delay_steps,
            g_ff=g_ff_full, g_fb=g_fb_full,
        )
        traj = net.simulate(n_steps, dt)  # (n_steps+1, R, 12)
        # Noise-free source -> scalp EEG (alpha_d = 0).
        v_es = traj[:, :, 0]  # (T+1, R)
        v_ed = traj[:, :, 4]
        y = alpha_s * v_es + alpha_d * v_ed  # (T+1, R)
        eeg = y @ L.T  # (T+1, C)
        eeg_by_dt[dt] = eeg
        fb, vec = _broadband_csd(eeg, dt, args.band[0], args.band[1])
        csd_by_dt[dt] = vec
        fb_by_dt[dt] = fb

    dt_ref = dts[-1]  # finest
    eeg_ref = eeg_by_dt[dt_ref]
    # Common time grid = coarsest grid (1 ms). Downsample finer solutions.
    print(f"Reference dt = {dt_ref} ms  (duration {args.duration_ms} ms)")
    print(f"{'dt(ms)':>8} {'EEG relL2':>12} {'CSD relL2':>12} {'max|EEG|':>12}")
    for dt in dts:
        # EEG trajectory error on the coarse common grid.
        stride_c = int(round(dt / dt_ref)) if dt >= dt_ref else 1
        # align both to the coarsest dt in the set
        dt_coarse = dts[0]
        s_this = int(round(dt_coarse / dt))
        s_ref = int(round(dt_coarse / dt_ref))
        e_this = eeg_by_dt[dt][::s_this]
        e_ref = eeg_ref[::s_ref]
        m = min(e_this.shape[0], e_ref.shape[0])
        eeg_err = _rel_l2(e_this[:m], e_ref[:m])
        # CSD error on common frequency bins.
        fb_this, fb_ref = fb_by_dt[dt], fb_by_dt[dt_ref]
        kmin = min(fb_this.shape[0], fb_ref.shape[0])
        # both bands start at f_lo with identical df (=1/T), so bins align by index
        npairs_this = csd_by_dt[dt].shape[0] // 2
        npairs_ref = csd_by_dt[dt_ref].shape[0] // 2
        # rebuild truncated vectors to the common bin count
        def _trunc(vec, nbins_full, kbins):
            half = vec.shape[0] // 2
            per_bin = half // nbins_full
            re = vec[:half].reshape(nbins_full, per_bin)[:kbins].ravel()
            im = vec[half:].reshape(nbins_full, per_bin)[:kbins].ravel()
            return np.concatenate([re, im])
        v_this = _trunc(csd_by_dt[dt], fb_this.shape[0], kmin)
        v_ref = _trunc(csd_by_dt[dt_ref], fb_ref.shape[0], kmin)
        csd_err = _rel_l2(v_this, v_ref)
        results[f"{dt}"] = {"eeg_relL2_vs_ref": eeg_err, "csd_relL2_vs_ref": csd_err,
                            "max_abs_eeg": float(np.abs(eeg_by_dt[dt]).max())}
        print(f"{dt:>8.3f} {eeg_err:>12.3e} {csd_err:>12.3e} "
              f"{float(np.abs(eeg_by_dt[dt]).max()):>12.4e}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": args.config, "seed": args.seed,
        "duration_ms": args.duration_ms, "dts": dts,
        "band_hz": args.band, "reference_dt": dt_ref,
        "alpha_s": alpha_s, "alpha_d": alpha_d,
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
