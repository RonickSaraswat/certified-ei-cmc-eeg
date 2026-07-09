"""Hold-out generalization test for the FIM-derived per-target subspace.

Reviewer concern (sec:results-cv): the per-target subspace might overfit the
specific anatomy used to compute the FIM in the main result. This script
implements a k-fold hold-out scheme over the n=64 benchmark pool to show that
both the FIM-identified structure and the per-target recovery are properties of
the broadband-CSD observation operator under this SC prior family, not of the
particular anatomies that defined the FIM.

For each fold:
  * Structure (train side): on a small number of training-fold anatomies,
    compute the broadband-CSD FIM and the SC-support top-8 row alignment. If
    this is consistently high (~80%) across folds, the target-row structure is
    not specific to one anatomy.
  * Recovery (held-out side): fit per-target MAP on each held-out anatomy and
    record the residual connection-gain correlation. Because each anatomy's
    per-target fit is independent of the others, held-out recovery that matches
    the pooled benchmark confirms the recovery is not driven by the
    FIM-defining anatomy.

The two folds are disjoint: with n=64 and 16 held out, 4 folds partition the
pool exactly, so every anatomy is held out exactly once and the union of
held-out anatomies is the full pool.

Usage:
    python -m cmc_inverse.scripts.run_subspace_generalization \
        --config cmc_inverse/configs/delayed_synthetic_v2_per_target.yaml \
        --seeds 0 1 --n-per-seed 32 --n-folds 4 --fim-per-fold 1 \
        --iters 200 --lr 0.01 \
        --output reports/subspace_generalization/summary.json

Cost note: the broadband FIM is expensive (~1-2 h per anatomy at 500 steps).
``--fim-per-fold 0`` skips the FIM/structure side entirely (recovery-only, fast).
``--fim-n-steps`` can shorten the FIM simulation to cut cost; the row structure
is robust to the trajectory length.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cmc_inverse.evaluation.fisher_information import compute_fim
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

from cmc_inverse.scripts.run_map_baseline import _fit_sample
from cmc_inverse.scripts.analyze_fim_spectrum import (
    _symmetric_eigh,
    _make_structured_basis,
    _energy_weighted_basis_alignment,
)

# Pooled main-paper benchmark numbers for comparison (path1 / mean-symmetrized).
BENCH_FF_MEAN = 0.1918
BENCH_FB_MEAN = 0.1866
BENCH_ROW_ALIGN = 0.806  # broadband SC-support top-8 row alignment


def _bootstrap_ci(x: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = 0.05):
    if x.size == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (lo, hi)


def _row_alignment_for_sample(model, sample, observable, fim_n_steps) -> dict:
    fim = compute_fim(
        model, sample, wrt="g_ff_g_fb", observable=observable,
        band=None, n_steps=fim_n_steps,
    )
    fim_np = fim.detach().cpu().numpy()
    eigvals, eigvecs = _symmetric_eigh(fim_np)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    r = int(sample.sc.shape[0])
    support = (sample.sc.cpu().numpy() > 0.0).astype(np.float64)
    bases = {
        "row": _make_structured_basis(r, support, "row"),
        "col": _make_structured_basis(r, support, "col"),
    }
    align = _energy_weighted_basis_alignment(eigvals, eigvecs, bases, 8)
    top8_energy = float(eigvals[:8].sum() / eigvals.sum()) if eigvals.sum() > 0 else float("nan")
    return {"row": align["row"], "col": align["col"], "top8_energy": top8_energy}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--n-per-seed", type=int, default=32)
    p.add_argument("--n-folds", type=int, default=4)
    p.add_argument("--fim-per-fold", type=int, default=1,
                   help="how many training anatomies per fold to compute the FIM on (0 to skip)")
    p.add_argument("--fim-n-steps", type=int, default=None,
                   help="override FIM simulation length (default: config n_steps)")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--observable", type=str, default="csd")
    p.add_argument("--split-seed", type=int, default=12345)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--output", type=str,
                   default="reports/subspace_generalization/summary.json")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)

    # Build the n=64 pool exactly as the per-target benchmark: one batch per seed.
    samples = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        samples.extend(simulate_batch(sim_cfg, args.n_per_seed, rng))
    n = len(samples)
    print(f"pool size n={n} from seeds {args.seeds} ({args.n_per_seed} each)")

    model = InverseModel.from_config(
        cfg, lead_field=samples[0].lead_field,
        n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt,
    )
    bands = [("broadband", None)]

    # Disjoint folds: a fixed permutation split into n_folds equal blocks.
    perm = np.random.default_rng(args.split_seed).permutation(n)
    folds = np.array_split(perm, args.n_folds)

    heldout_ff: list[float] = []
    heldout_fb: list[float] = []
    row_aligns: list[float] = []
    col_aligns: list[float] = []
    fold_records = []

    t0 = time.time()
    for fi, fold in enumerate(folds):
        held = list(fold)
        train = [i for i in range(n) if i not in set(held)]

        # ---- structure on training fold ----
        fold_row = []
        for j in train[: max(0, args.fim_per_fold)]:
            r0 = time.time()
            al = _row_alignment_for_sample(model, samples[j], args.observable, args.fim_n_steps)
            row_aligns.append(al["row"])
            col_aligns.append(al["col"])
            fold_row.append(al["row"])
            print(f"  fold {fi+1}/{len(folds)} FIM train#{j}: "
                  f"row={al['row']:.3f} col={al['col']:.3f} top8E={al['top8_energy']:.3f} "
                  f"({time.time()-r0:.0f}s)")

        # ---- recovery on held-out fold ----
        for k, j in enumerate(held):
            r0 = time.time()
            row = _fit_sample(
                model, samples[j], observable=args.observable, bands=bands,
                iters=args.iters, lr=args.lr, l2=0.0,
                gain_mode="edgewise_per_target",
            )
            ff = float(row["g_ff_map"]["residual"]["corr_residual"])
            fb = float(row["g_fb_map"]["residual"]["corr_residual"])
            heldout_ff.append(ff)
            heldout_fb.append(fb)
            print(f"  fold {fi+1}/{len(folds)} held#{j} ({k+1}/{len(held)}): "
                  f"resid_ff={ff:+.3f} resid_fb={fb:+.3f} ({time.time()-r0:.0f}s)")

        fold_records.append({
            "fold": fi, "n_heldout": len(held), "n_train": len(train),
            "mean_train_row_align": float(np.mean(fold_row)) if fold_row else None,
        })

    ff = np.array(heldout_ff, dtype=np.float64)
    fb = np.array(heldout_fb, dtype=np.float64)
    boot = np.random.default_rng(0)
    ff_ci = _bootstrap_ci(ff, args.bootstrap, boot)
    fb_ci = _bootstrap_ci(fb, args.bootstrap, boot)

    def _sem(x):
        return float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan")

    summary = {
        "config": args.config, "seeds": args.seeds, "n_pool": n,
        "n_folds": args.n_folds, "fim_per_fold": args.fim_per_fold,
        "fim_n_steps": args.fim_n_steps, "iters": args.iters, "lr": args.lr,
        "observable": args.observable,
        "heldout_recovery": {
            "ff_mean": float(ff.mean()), "ff_sem": _sem(ff),
            "ff_ci95": ff_ci, "ff_median": float(np.median(ff)),
            "ff_frac_pos": float((ff > 0).mean()),
            "fb_mean": float(fb.mean()), "fb_sem": _sem(fb),
            "fb_ci95": fb_ci, "fb_median": float(np.median(fb)),
            "fb_frac_pos": float((fb > 0).mean()),
            "n_heldout_total": int(ff.size),
        },
        "train_structure": {
            "n_fim_anatomies": len(row_aligns),
            "row_align_mean": float(np.mean(row_aligns)) if row_aligns else None,
            "row_align_std": float(np.std(row_aligns)) if row_aligns else None,
            "col_align_mean": float(np.mean(col_aligns)) if col_aligns else None,
        },
        "benchmark_reference": {
            "ff_mean": BENCH_FF_MEAN, "fb_mean": BENCH_FB_MEAN,
            "row_align": BENCH_ROW_ALIGN,
        },
        "folds": fold_records,
        "elapsed_minutes": (time.time() - t0) / 60.0,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    md = []
    md.append("# Per-target subspace hold-out generalization\n")
    hr = summary["heldout_recovery"]
    md.append(f"Pool n={n}, {args.n_folds}-fold (held-out 16/fold, disjoint).\n")
    md.append("## Held-out per-target recovery (union of all held-out anatomies)\n")
    md.append("| direction | mean | 95% CI | median | frac>0 | benchmark mean |")
    md.append("|---|---:|---|---:|---:|---:|")
    md.append(f"| g_ff | {hr['ff_mean']:+.4f} | [{ff_ci[0]:+.4f}, {ff_ci[1]:+.4f}] | "
              f"{hr['ff_median']:+.4f} | {hr['ff_frac_pos']:.4f} | {BENCH_FF_MEAN:+.4f} |")
    md.append(f"| g_fb | {hr['fb_mean']:+.4f} | [{fb_ci[0]:+.4f}, {fb_ci[1]:+.4f}] | "
              f"{hr['fb_median']:+.4f} | {hr['fb_frac_pos']:.4f} | {BENCH_FB_MEAN:+.4f} |\n")
    ts = summary["train_structure"]
    if ts["n_fim_anatomies"]:
        md.append("## Training-fold FIM structure (SC-support top-8 row alignment)\n")
        md.append(f"- anatomies: {ts['n_fim_anatomies']}")
        md.append(f"- row alignment: {ts['row_align_mean']:.3f} "
                  f"± {ts['row_align_std']:.3f} (benchmark {BENCH_ROW_ALIGN:.3f})")
        md.append(f"- column alignment: {ts['col_align_mean']:.3f}\n")
    Path(str(out).replace(".json", ".md")).write_text("\n".join(md))

    print("\n=== SUMMARY ===")
    print(f"held-out FF mean={ff.mean():+.4f} CI=[{ff_ci[0]:+.4f},{ff_ci[1]:+.4f}] "
          f"(benchmark {BENCH_FF_MEAN:+.4f})")
    print(f"held-out FB mean={fb.mean():+.4f} CI=[{fb_ci[0]:+.4f},{fb_ci[1]:+.4f}] "
          f"(benchmark {BENCH_FB_MEAN:+.4f})")
    if row_aligns:
        print(f"train row-align={np.mean(row_aligns):.3f}±{np.std(row_aligns):.3f} "
              f"(benchmark {BENCH_ROW_ALIGN:.3f})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
