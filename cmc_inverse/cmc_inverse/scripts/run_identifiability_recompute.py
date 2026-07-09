"""One-pipeline recompute of the load-bearing identifiability numbers.

Produces, on a single consistent pipeline and a common set of anatomies:
  (1) the resting broadband-CSD FIM effective-rank CURVE (thresholds 1e-2/1e-3/1e-4)
      on the full 2R^2 edgewise FF/FB vector -- replaces the single "rank=8";
  (2) the row- vs column-basis alignment of the leading eigenvectors -- the
      per-target structure (replaces the relayed 80.6% figure);
  (3) the source-column collinearity (rank-1 energy per target) -- the direct
      test of the excitation-observation factorization (Eq. 3 in the draft).

All three are FIM-side (no MAP), so this is fast. The recovery numbers
(+0.003 edgewise / +0.19 matched) come from the run_evoked_recovery /
run_map_baseline outputs already in reports/.

Usage:
    python -m cmc_inverse.scripts.run_identifiability_recompute \
        --config cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml \
        --output reports/recompute/identifiability.json \
        --n-anatomies 8 --n-steps 160
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmc_inverse.evaluation.fisher_information import _eeg_to_observable, _run_eeg_forward
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config


def _jacobian_fwd(fn, x):
    cols = []
    for i in range(x.numel()):
        v = torch.zeros_like(x); v[i] = 1.0
        _, jv = torch.autograd.functional.jvp(fn, x, v, strict=False)
        cols.append(jv.reshape(-1).detach())
    return torch.stack(cols, dim=1)  # [obs, P]


def _raw_from_truth(g, sc):
    sc_eps = sc.clamp(min=1e-6)
    return torch.log(torch.expm1((g / sc_eps).clamp(min=1e-6)))


def _eff_rank(eig, frac):
    m = eig.max().clamp(min=1e-30)
    return int((eig > frac * m).sum())


def _row_col_alignment(eigvecs_block, support):
    """Mean row- and column-basis energy fraction of R x R eigenvector blocks."""
    R = support.shape[0]
    idx = np.where(support.flatten() > 0)[0]
    if idx.size < 2:
        return float("nan"), float("nan")
    Brow = np.stack(
        [(np.zeros((R, R)) + (np.arange(R)[:, None] == i) * support).flatten()[idx] for i in range(R)],
        axis=1,
    )
    Bcol = np.stack(
        [(np.zeros((R, R)) + (np.arange(R)[None, :] == j) * support).flatten()[idx] for j in range(R)],
        axis=1,
    )

    def efrac(B, v):
        coef, *_ = np.linalg.lstsq(B, v, rcond=None)
        proj = B @ coef
        return float((proj @ proj) / (v @ v + 1e-20))

    rf, cf = [], []
    for V in eigvecs_block:
        v = V.flatten()[idx]
        if v @ v < 1e-18:
            continue
        rf.append(efrac(Brow, v)); cf.append(efrac(Bcol, v))
    return float(np.mean(rf)), float(np.mean(cf))


def _collinearity(J_block, support):
    """Per-target rank-1 energy of source-columns (J_block: [obs, R, R])."""
    R = support.shape[0]
    fr = []
    for i in range(R):
        js = np.where(support[i] > 0)[0]
        if len(js) < 2:
            continue
        M = J_block[:, i, js]
        sv = np.linalg.svd(M, compute_uv=False)
        fr.append(float(sv[0] ** 2 / (sv ** 2).sum()))
    return fr


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-anatomies", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--band", default="1,45")
    args = p.parse_args(argv)
    lo, hi = (float(x) for x in args.band.split(","))
    band = (lo, hi)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, args.n_anatomies, rng)
    model = InverseModel.from_config(cfg, lead_field=samples[0].lead_field,
                                     n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt)
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

    ranks = {"1e-2": [], "1e-3": [], "1e-4": []}
    row_ff, col_ff, row_fb, col_fb = [], [], [], []
    coll_ff, coll_fb = [], []
    for s in samples:
        R = int(s.sc.shape[0]); sc = s.sc.float()
        model.set_lead_field(s.lead_field)
        if model.use_delays:
            model.set_distances(s.distances)
        params = s.params.float(); x0 = s.trajectory[0].float()
        dist = s.distances if model.use_delays else None
        base = torch.cat([_raw_from_truth(s.g_ff.float(), sc).reshape(-1),
                          _raw_from_truth(s.g_fb.float(), sc).reshape(-1)]).detach()

        def obs(theta):
            g_ff = F.softplus(theta[: R * R]).reshape(R, R) * sc
            g_fb = F.softplus(theta[R * R:]).reshape(R, R) * sc
            eeg = _run_eeg_forward(g_ff, g_fb, x0, params, model.simulator,
                                   model.forward_model, args.n_steps, dist)
            return _eeg_to_observable(eeg, "csd", band=band, fs=fs)

        theta0 = base.clone().requires_grad_(True)
        J = _jacobian_fwd(obs, theta0)                  # [obs, 2R^2]
        fim = (J.T @ J).numpy()
        eig = np.linalg.eigvalsh(fim)[::-1].copy()
        eig = np.clip(eig, 0, None)
        for k, f in [("1e-2", 1e-2), ("1e-3", 1e-3), ("1e-4", 1e-4)]:
            ranks[k].append(_eff_rank(torch.tensor(eig), f))

        # leading eigenvectors -> FF / FB blocks
        w, V = np.linalg.eigh(fim)
        order = np.argsort(w)[::-1]
        top = V[:, order[:R]].T                          # [R, 2R^2]
        ff_blocks = [v[: R * R].reshape(R, R) for v in top]
        fb_blocks = [v[R * R:].reshape(R, R) for v in top]
        supp = (s.sc.numpy() > 0).astype(float)
        rf, cf = _row_col_alignment(ff_blocks, supp); row_ff.append(rf); col_ff.append(cf)
        rfb, cfb = _row_col_alignment(fb_blocks, supp); row_fb.append(rfb); col_fb.append(cfb)

        Jff = J[:, : R * R].numpy().reshape(J.shape[0], R, R)
        Jfb = J[:, R * R:].numpy().reshape(J.shape[0], R, R)
        coll_ff += _collinearity(Jff, supp); coll_fb += _collinearity(Jfb, supp)

    out = {
        "config": str(args.config), "n_anatomies": args.n_anatomies, "n_steps": args.n_steps,
        "n_params": 2 * int(samples[0].sc.shape[0]) ** 2,
        "effective_rank_median": {k: float(np.median(v)) for k, v in ranks.items()},
        "effective_rank_iqr": {k: [float(np.percentile(v, 25)), float(np.percentile(v, 75))] for k, v in ranks.items()},
        "row_alignment_ff_median": float(np.median(row_ff)),
        "col_alignment_ff_median": float(np.median(col_ff)),
        "row_alignment_fb_median": float(np.median(row_fb)),
        "col_alignment_fb_median": float(np.median(col_fb)),
        "source_collinearity_ff_mean": float(np.mean(coll_ff)),
        "source_collinearity_fb_mean": float(np.mean(coll_fb)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
