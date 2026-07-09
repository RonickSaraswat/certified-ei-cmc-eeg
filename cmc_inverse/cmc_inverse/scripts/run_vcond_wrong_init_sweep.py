"""Wrong-initialization sweep for the learnable conduction velocity v_cond.

Runs the reduced-inverse training script four (or N) times from different
v_cond initializations against a fixed ground truth, then aggregates final
v_cond values, training trajectories, and final losses into a single summary.

This converts the existing single-run consistency result (v_cond init = truth)
into a recovery result (init far from truth, does the optimizer pull it back).

Usage:
    python -m cmc_inverse.scripts.run_vcond_wrong_init_sweep \\
        --config cmc_inverse/configs/delayed_synthetic_v1.yaml \\
        --output-dir reports/v_cond_wrong_init \\
        --inits 4 6 12 16 \\
        --epochs 40 \\
        --n-train 1024 \\
        --seed 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

# Resolve the project root once so we can locate sibling scripts and configs
# regardless of where the user invokes us from.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent  # cmc_inverse/cmc_inverse/scripts -> repo
PROJECT_ROOT = REPO_ROOT.parent  # repo -> .


def _train_one(
    config: Path,
    output: Path,
    epochs: int,
    n_train: int | None,
    v_cond_init: float,
    seed: int,
    log_path: Path,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "cmc_inverse.scripts.train_reduced_inverse",
        "--config",
        str(config),
        "--output",
        str(output),
        "--epochs",
        str(epochs),
        "--v-cond-init",
        f"{v_cond_init}",
        "--seed",
        str(seed),
        "--log-every",
        "0",
    ]
    if n_train is not None:
        cmd.extend(["--n-train", str(n_train)])
    with log_path.open("w") as logf:
        return subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))


def _summarise_run(checkpoint: Path) -> dict[str, object]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    history = ckpt.get("history", [])
    final_v_cond = float(state["simulator.v_cond"])
    init_v_cond = float(ckpt["config"]["model"].get("v_cond_init", float("nan")))
    truth = float(ckpt["config"]["simulation"]["v_cond"])
    abs_err = abs(final_v_cond - truth)
    rel_err = abs_err / abs(truth) if truth != 0 else float("nan")

    last = history[-1] if history else {}
    first = history[0] if history else {}
    return {
        "v_cond_init": init_v_cond,
        "v_cond_truth": truth,
        "v_cond_final": final_v_cond,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "final_total_loss": float(last.get("total", float("nan"))),
        "first_total_loss": float(first.get("total", float("nan"))),
        "final_recon": float(last.get("recon", float("nan"))),
        "n_epochs_recorded": len(history),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--inits",
        nargs="+",
        type=float,
        default=[4.0, 6.0, 12.0, 16.0],
        help="v_cond initial values to sweep (truth is read from config.simulation.v_cond)",
    )
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--n-train", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"v_cond wrong-init sweep: {len(args.inits)} runs")
    print(f"  config:    {args.config}")
    print(f"  output:    {args.output_dir}")
    print(f"  inits:     {args.inits}")
    print(f"  epochs:    {args.epochs}")
    print(f"  n_train:   {args.n_train}")
    print(f"  seed:      {args.seed}")

    overall_t0 = time.time()
    summaries: list[dict[str, object]] = []
    for init in args.inits:
        run_dir = args.output_dir / f"init_{int(init) if float(init).is_integer() else init}"
        ckpt = run_dir / "reduced_inverse.pt"
        log_path = run_dir / "train.log"
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n[{init}] training: log={log_path}")
        rc = _train_one(
            args.config,
            ckpt,
            epochs=args.epochs,
            n_train=args.n_train,
            v_cond_init=float(init),
            seed=args.seed,
            log_path=log_path,
        )
        dt = time.time() - t0
        if rc != 0:
            print(f"[{init}] FAILED rc={rc} after {dt/60:.1f}m; see {log_path}")
            return rc
        summary = _summarise_run(ckpt)
        summary["elapsed_minutes"] = dt / 60.0
        summaries.append(summary)
        print(
            f"[{init}] done in {dt/60:.1f}m: "
            f"v_cond {summary['v_cond_init']:.2f} -> {summary['v_cond_final']:.4f} "
            f"(truth {summary['v_cond_truth']:.2f}, rel_err {summary['rel_error']:.4f})"
        )

    overall_dt = time.time() - overall_t0
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(
            {
                "config": str(args.config),
                "elapsed_minutes_total": overall_dt / 60.0,
                "epochs": args.epochs,
                "n_train": args.n_train,
                "seed": args.seed,
                "runs": summaries,
            },
            fh,
            indent=2,
            default=float,
        )
    print(f"\nwrote summary to {summary_path}")
    print(f"total elapsed: {overall_dt/60:.1f}m")

    md_path = args.output_dir / "summary.md"
    with md_path.open("w") as fh:
        fh.write("# v_cond wrong-init recovery sweep\n\n")
        fh.write(f"Config: `{args.config}`\n\n")
        fh.write(
            f"Epochs: {args.epochs}, n_train: {args.n_train}, seed: {args.seed}\n\n"
        )
        fh.write("| init | truth | final | abs err | rel err | first loss | final loss | minutes |\n")
        fh.write("|-----:|------:|------:|--------:|--------:|-----------:|-----------:|--------:|\n")
        for s in summaries:
            fh.write(
                f"| {float(s['v_cond_init']):.2f} | {float(s['v_cond_truth']):.2f} | "
                f"{float(s['v_cond_final']):.4f} | {float(s['abs_error']):.4f} | "
                f"{float(s['rel_error']):.4f} | {float(s['first_total_loss']):.4f} | "
                f"{float(s['final_total_loss']):.4f} | {float(s['elapsed_minutes']):.1f} |\n"
            )
    print(f"wrote markdown to {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
