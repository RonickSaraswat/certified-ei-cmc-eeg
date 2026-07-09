"""Posterior-collapse diagnostic driver.

Trains four configurations end-to-end and compares posterior-mean and
per-sample posterior standard deviations against ground truth, plus
posterior-mean recovery correlations.

The four configs probe two axes:
    axis 1: KL pressure on   (diag_base, diag_ensemble) vs. off (diag_no_kl, diag_no_kl_ensemble)
    axis 2: posterior family diagonal (diag_base, diag_no_kl) vs. ensemble
            (diag_ensemble, diag_no_kl_ensemble)

Outputs:
    reports/collapse_diagnostic/
        diag_base/reduced_inverse.pt        + train.log
        diag_no_kl/reduced_inverse.pt       + train.log
        diag_ensemble/reduced_inverse.pt    + train.log
        diag_no_kl_ensemble/reduced_inverse.pt + train.log
        summary.json
        summary.md

The summary table shows, for each (config, target) pair:
    final_collapse_ratio = mean_std / true_std    (1.0 = healthy, <0.1 = collapse)
    final_post_std_ratio = avg_post_std / true_std

and the v4-style recovery correlation computed on a fresh held-out batch.

Usage:
    python -m cmc_inverse.scripts.run_collapse_diagnostic \\
        --output-dir reports/collapse_diagnostic
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import constrain_params
from cmc_inverse.evaluation.identifiability import PARAM_INDEX
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.inverse.posterior_head import extract_theta_moments
from cmc_inverse.training.simulate import simulate_grouped_batches
from cmc_inverse.utils.config import make_simulation_config

DIAG_CONFIGS = [
    ("diag_base", "cmc_inverse/configs/diag_base.yaml"),
    ("diag_no_kl", "cmc_inverse/configs/diag_no_kl.yaml"),
    ("diag_ensemble", "cmc_inverse/configs/diag_ensemble.yaml"),
    ("diag_no_kl_ensemble", "cmc_inverse/configs/diag_no_kl_ensemble.yaml"),
]


def _train_one(name: str, config_path: str, output_dir: Path, log_every: int) -> Path:
    """Run train_reduced_inverse.py for one diagnostic config; return checkpoint path."""
    sub_dir = output_dir / name
    sub_dir.mkdir(parents=True, exist_ok=True)
    ckpt = sub_dir / "reduced_inverse.pt"
    log_path = sub_dir / "train.log"

    print(f"\n{'='*60}\n[diag] running {name} → {ckpt}\n{'='*60}", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "cmc_inverse.scripts.train_reduced_inverse",
        "--config",
        config_path,
        "--output",
        str(ckpt),
        "--log-every",
        str(log_every),
    ]
    with log_path.open("w") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(f"  [diag] {name} FAILED (returncode {proc.returncode}); see {log_path}")
    return ckpt


def _recovery_correlations(
    ckpt_path: Path,
    target_names: list[str],
) -> dict[str, float]:
    """Evaluate posterior-mean recovery on a fresh test batch using the trained model."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sim_cfg = make_simulation_config(cfg)

    rng = np.random.default_rng(int(cfg["training"]["seed"]) + 999)
    test_n = int(cfg["training"]["n_test"])
    # Recovery is scored under one held-out anatomy. Independent-anatomy
    # samples cannot be evaluated through a single SC/lead-field pivot without
    # confounding recovery with anatomy mismatch.
    test = simulate_grouped_batches(sim_cfg, n_anatomies=1, samples_per_anatomy=test_n, rng=rng)[0]
    pivot = test[0]

    model = InverseModel.from_config(cfg, lead_field=pivot.lead_field)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if model.use_delays:
        model.set_distances(pivot.distances)

    eeg = torch.stack([s.eeg for s in test], dim=0)
    sc = pivot.sc
    true_params = torch.stack([s.params for s in test], dim=0)  # [N, R, N_PARAMS]

    with torch.no_grad():
        out = model(eeg, sc)
        # Polymorphic across diagonal / low_rank / ensemble posterior heads.
        theta_mu_raw, _ = extract_theta_moments(out.posterior)
        theta_mu_phys = constrain_params(theta_mu_raw)  # [N, R, N_PARAMS]

    result: dict[str, float] = {}
    for name in target_names:
        col = PARAM_INDEX[name]
        t = true_params[..., col].flatten().numpy()
        p = theta_mu_phys[..., col].flatten().numpy()
        if t.std() > 1e-9 and p.std() > 1e-9:
            corr = float(np.corrcoef(t, p)[0, 1])
        else:
            corr = float("nan")
        result[f"{name}_recovery_corr"] = corr
        result[f"{name}_true_std"] = float(t.std())
        result[f"{name}_pred_mean_std"] = float(p.std())
    return result


def _final_collapse(ckpt_path: Path, target_names: list[str]) -> dict[str, float]:
    """Read the final-epoch posterior-collapse diagnostic from the checkpoint history."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    history = ckpt.get("history", [])
    if not history:
        return {}
    final = history[-1]
    out: dict[str, float] = {}
    for name in target_names:
        true_std = final.get(f"{name}_true_std", float("nan"))
        mean_std = final.get(f"{name}_mean_std", float("nan"))
        post_std = final.get(f"{name}_avg_post_std", float("nan"))
        denom = max(true_std, 1e-9)
        out[f"{name}_collapse_ratio"] = mean_std / denom
        out[f"{name}_post_std_ratio"] = post_std / denom
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("reports/collapse_diagnostic"))
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of config names to run (e.g. --only diag_base diag_no_kl)",
    )
    args = p.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target_names = ["tau_e", "tau_i", "H_e", "H_i"]

    configs_to_run = DIAG_CONFIGS
    if args.only:
        configs_to_run = [(n, p) for n, p in DIAG_CONFIGS if n in set(args.only)]

    t_start = time.time()
    summary: dict[str, dict[str, float]] = {}
    for name, config_path in configs_to_run:
        ckpt = _train_one(name, config_path, args.output_dir, args.log_every)
        if not ckpt.exists():
            summary[name] = {"error": "training failed — no checkpoint"}
            continue
        collapse = _final_collapse(ckpt, target_names)
        recovery = _recovery_correlations(ckpt, target_names)
        summary[name] = {**collapse, **recovery}

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # Markdown table
    md_lines = ["# Posterior-Collapse Diagnostic Summary", ""]
    md_lines.append(
        "Healthy values:  collapse_ratio ≥ ~0.5,  post_std_ratio ≥ ~0.3,  recovery_corr > 0.3.\n"
    )
    for target in target_names:
        md_lines.append(f"## {target}")
        md_lines.append("")
        md_lines.append("| Config | collapse_ratio | post_std_ratio | recovery_corr |")
        md_lines.append("|---|---:|---:|---:|")
        for name, _ in configs_to_run:
            row = summary.get(name, {})
            if "error" in row:
                md_lines.append(f"| {name} | err | err | err |")
                continue
            cr = row.get(f"{target}_collapse_ratio", float("nan"))
            psr = row.get(f"{target}_post_std_ratio", float("nan"))
            rc = row.get(f"{target}_recovery_corr", float("nan"))
            md_lines.append(f"| {name} | {cr:.3f} | {psr:.3f} | {rc:+.4f} |")
        md_lines.append("")

    md_path = args.output_dir / "summary.md"
    md_path.write_text("\n".join(md_lines))

    elapsed = (time.time() - t_start) / 60
    print(f"\n[diag] wrote {summary_path} and {md_path}  (elapsed {elapsed:.1f} min)")
    print("\n" + "\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
