"""CLI: train the reduced inverse model on a small synthetic dataset (Stage 5 smoke).

Reads a YAML config; prints the resolved model summary and per-epoch loss
breakdown; writes the final model state-dict alongside the resolved config.

Usage:
    python -m cmc_inverse.scripts.train_reduced_inverse \
        --config cmc_inverse/configs/small_synthetic.yaml \
        --epochs 5 \
        --output reports/reduced_inverse.pt

Anatomy mode
------------
By default each mini-batch picks a different sample's structural connectivity
and lead field — so the optimiser sees a range of operators across the run.
The simulator currently produces all samples with the same shape (C, R), so
we update the model's lead-field buffer in place between batches; every
sample within one batch shares its anatomy with the rotation pivot. Set
``training.variable_anatomy: false`` to fall back to the v0.2 single-anatomy
behaviour (samples[0] for the whole run) — useful for fast smoke runs and
identifiability experiments where anatomy must be held fixed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import constrain_params
from cmc_inverse.evaluation.identifiability import PARAM_INDEX
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.inverse.posterior_head import extract_theta_moments
from cmc_inverse.training.losses import InverseLoss, LossWeights
from cmc_inverse.training.simulate import (
    SimulationSample,
    simulate_grouped_batches,
)
from cmc_inverse.utils.config import load_config, make_simulation_config


def _stack_batch(batch: list[SimulationSample]) -> dict[str, torch.Tensor]:
    """Stack a list of same-anatomy samples into batched tensors.

    `sc`, `lead_field`, and `distances` are NOT stacked — every sample in the
    batch is expected to share the anatomy of `batch[0]` (the loader is
    responsible for grouping by anatomy via simulate_grouped_batches). The
    `trajectory` and `eeg` tensors are stacked because they are per-sample.
    """
    if not batch:
        raise ValueError("batch must contain at least one SimulationSample")
    pivot = batch[0]
    for idx, sample in enumerate(batch[1:], start=1):
        if not torch.allclose(sample.sc, pivot.sc):
            raise ValueError(f"batch sample {idx} has a different SC matrix")
        if not torch.allclose(sample.lead_field, pivot.lead_field):
            raise ValueError(f"batch sample {idx} has a different lead field")
        if not torch.allclose(sample.distances, pivot.distances):
            raise ValueError(f"batch sample {idx} has a different distance matrix")
    return {
        "eeg": torch.stack([b.eeg for b in batch], dim=0),
        "trajectory": torch.stack([b.trajectory for b in batch], dim=0),
        "sc": batch[0].sc,
        "lead_field": batch[0].lead_field,
        "distances": batch[0].distances,
    }


def _posterior_collapse_diagnostics(
    model: InverseModel,
    val_samples: list[SimulationSample],
    target_names: list[str],
) -> dict[str, float]:
    """Measure two posterior-collapse symptoms over a fixed validation batch.

    For each target CMC parameter (tau_e, tau_i, H_e, H_i):

    - ``mean_std``: std across examples of the *posterior mean* in constrained
      (physical) space. Small relative to the true std means the encoder is
      ignoring its input — the same posterior for every EEG.
    - ``avg_post_std``: average across examples of the per-sample posterior
      std in constrained space. Small relative to the true std means each
      individual posterior is too tight (classic KL-pull collapse).
    - ``true_std``: ground-truth std of the parameter across the validation
      batch. The reference both metrics should be compared against.

    Returns a flat dict for easy logging and JSON serialisation.
    """
    model.eval()
    eeg = torch.stack([s.eeg for s in val_samples], dim=0)
    sc = val_samples[0].sc
    true_params = torch.stack([s.params for s in val_samples], dim=0)  # [N, R, N_PARAMS]

    with torch.no_grad():
        out = model(eeg, sc)
        # Polymorphic extraction: works for diagonal, low_rank, and ensemble heads.
        theta_mu_raw, theta_std_raw = extract_theta_moments(out.posterior)
        # Constrain mean to physical space; for std use a delta-method
        # approximation: std_physical ≈ std_raw * |d_constrain/d_raw|.
        theta_mu_phys = constrain_params(theta_mu_raw)
        # d/d_raw [low + range * sigmoid(raw)] = range * sigmoid(raw) * (1-sigmoid(raw))
        from cmc_inverse.cmc.node_torch import _PARAM_HIGH, _PARAM_LOW

        rng = (_PARAM_HIGH - _PARAM_LOW).to(theta_mu_raw.device, theta_mu_raw.dtype)
        sig = torch.sigmoid(theta_mu_raw)
        jacobian = rng * sig * (1.0 - sig)  # [N, R, N_PARAMS]
        post_std_phys = jacobian * theta_std_raw

    out_dict: dict[str, float] = {}
    for name in target_names:
        col = PARAM_INDEX[name]
        true_col = true_params[..., col]  # [N, R]
        mu_col = theta_mu_phys[..., col]  # [N, R]
        std_col = post_std_phys[..., col]  # [N, R]
        out_dict[f"{name}_true_std"] = float(true_col.std().item())
        out_dict[f"{name}_mean_std"] = float(mu_col.std().item())
        out_dict[f"{name}_avg_post_std"] = float(std_col.mean().item())

    model.train()
    return out_dict


def main(argv: list[str] | None = None) -> int:
    # Force line-buffered stdout so progress shows in real time when piped
    # through tee or redirected to a file. Without this, Python uses a 4-8 KB
    # block buffer and you see nothing until many epochs have already run.
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except AttributeError:
        pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/reduced_inverse.pt"))
    p.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    p.add_argument("--n-train", type=int, default=None, help="override training.n_train")
    p.add_argument("--seed", type=int, default=None, help="override training.seed")
    p.add_argument(
        "--v-cond-init",
        type=float,
        default=None,
        help="override model.v_cond_init (only effective when model.use_delays=True)",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="print intra-epoch progress every N batches (0 to disable)",
    )
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.v_cond_init is not None:
        cfg.setdefault("model", {})["v_cond_init"] = float(args.v_cond_init)
    sim_cfg = make_simulation_config(cfg)
    train_cfg = cfg["training"]

    seed = int(args.seed if args.seed is not None else train_cfg["seed"])
    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    n_train = int(args.n_train if args.n_train is not None else train_cfg["n_train"])
    lr = float(train_cfg["lr"])
    variable_anatomy = bool(train_cfg.get("variable_anatomy", True))
    kl_weight_base = float(train_cfg.get("kl_weight", LossWeights().kl))
    kl_warmup_epochs = int(train_cfg.get("kl_warmup_epochs", 0))
    spectral_w = float(train_cfg.get("spectral_weight", 0.0))
    spectral_alpha_w = float(train_cfg.get("spectral_alpha_weight", 0.0))
    spectral_beta_w = float(train_cfg.get("spectral_beta_weight", 0.0))
    spectral_complex_w = float(train_cfg.get("spectral_complex_weight", 0.0))
    spectral_complex_alpha_w = float(train_cfg.get("spectral_complex_alpha_weight", 0.0))
    csd_w = float(train_cfg.get("csd_weight", 0.0))
    csd_alpha_w = float(train_cfg.get("csd_alpha_weight", 0.0))
    coherence_w = float(train_cfg.get("coherence_weight", 0.0))
    coherence_alpha_w = float(train_cfg.get("coherence_alpha_weight", 0.0))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if variable_anatomy:
        n_groups = max(n_train // batch_size, 1)
        actual_samples = n_groups * batch_size
        if actual_samples != n_train:
            print(
                f"  [info] n_train={n_train} rounded down to {actual_samples} "
                f"({n_groups} anatomies x {batch_size} samples) for grouped batches"
            )
        print(
            f"simulating {actual_samples} training samples in {n_groups} anatomy groups "
            f"(n_steps={sim_cfg.n_steps}, R={sim_cfg.n_regions})..."
        )
        t0 = time.time()
        groups = simulate_grouped_batches(sim_cfg, n_groups, batch_size, rng)
        print(f"  done in {time.time() - t0:.1f}s")
        samples = [s for group in groups for s in group]
    else:
        print(
            f"simulating {n_train} training samples under one anatomy "
            f"(n_steps={sim_cfg.n_steps}, R={sim_cfg.n_regions})..."
        )
        t0 = time.time()
        # Fixed-anatomy training: one anatomy, n_train samples under it.
        groups = simulate_grouped_batches(sim_cfg, 1, n_train, rng)
        print(f"  done in {time.time() - t0:.1f}s")
        samples = list(groups[0])

    # Build the model from config (consumes every model.* and posterior.* key
    # strictly — unknown keys raise rather than being silently ignored).
    pivot = samples[0]
    model = InverseModel.from_config(cfg, lead_field=pivot.lead_field)
    summary = model.summary()
    print("model summary:")
    print(json.dumps(summary, indent=2))
    anatomy_label = "variable (per-batch rotation)" if variable_anatomy else "fixed (samples[0])"
    print(f"anatomy mode: {anatomy_label}")

    # For fixed anatomy or when delays are active, set distances from samples[0].
    if model.use_delays:
        model.set_distances(pivot.distances)

    # Fixed validation batch for posterior-collapse logging. Use a single
    # anatomy group so the collapse diagnostic measures variance across
    # sample-level draws (params, g_ff, g_fb, noise) under fixed anatomy,
    # not across anatomy — the latter conflates collapse with anatomy mismatch.
    diag_targets = list(
        cfg.get("identifiability", {}).get("targets", ["tau_e", "tau_i", "H_e", "H_i"])
    )
    val_samples = list(groups[0])

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n_batches_per_epoch = len(groups)
    print(
        f"starting training: {epochs} epochs, {n_batches_per_epoch} batches/epoch, "
        f"batch_size={batch_size}, lr={lr}"
    )

    log_every = max(int(args.log_every), 0)
    history: list[dict[str, float]] = []
    training_t0 = time.time()
    for epoch in range(epochs):
        # Linear KL warmup: ramp from 0 → kl_weight_base over kl_warmup_epochs.
        # If kl_warmup_epochs == 0, use full weight from the first epoch.
        if kl_warmup_epochs > 0:
            kl_w = min((epoch + 1) / kl_warmup_epochs, 1.0) * kl_weight_base
        else:
            kl_w = kl_weight_base
        fs = 1000.0 / sim_cfg.dt  # Hz — sampling frequency of simulated EEG
        loss_fn = InverseLoss(
            LossWeights(
                kl=kl_w,
                spectral=spectral_w,
                spectral_alpha=spectral_alpha_w,
                spectral_beta=spectral_beta_w,
                spectral_complex=spectral_complex_w,
                spectral_complex_alpha=spectral_complex_alpha_w,
                csd=csd_w,
                csd_alpha=csd_alpha_w,
                coherence=coherence_w,
                coherence_alpha=coherence_alpha_w,
            ),
            fs=fs,
        )
        group_perm = torch.randperm(len(groups))
        epoch_totals: dict[str, float] = {}
        n_batches = 0
        epoch_t0 = time.time()
        for gi in group_perm:
            batch_t0 = time.time()
            batch = groups[int(gi)]
            stacked = _stack_batch(batch)

            if variable_anatomy:
                # Each batch is one anatomy; rotate the model's anatomy buffers
                # to match. All samples in this batch were generated under
                # exactly this (sc, lead_field, distances) tuple.
                model.set_lead_field(stacked["lead_field"])
                if model.use_delays:
                    model.set_distances(stacked["distances"])

            out = model(stacked["eeg"], stacked["sc"])
            losses = loss_fn(
                out,
                stacked["eeg"],
                stacked["sc"],
                trajectory_gt=stacked["trajectory"],
                dt=sim_cfg.dt,
            )
            opt.zero_grad()
            losses["total"].backward()
            opt.step()

            for k, v in losses.items():
                epoch_totals[k] = epoch_totals.get(k, 0.0) + float(v.detach().item())
            n_batches += 1

            is_log_batch = n_batches % log_every == 0 or n_batches == n_batches_per_epoch
            if log_every and is_log_batch:
                batch_dt = time.time() - batch_t0
                print(
                    f"  epoch {epoch+1:>3d}/{epochs}  "
                    f"batch {n_batches:>3d}/{n_batches_per_epoch}  "
                    f"recon={float(losses['recon'].detach()):.4f}  "
                    f"kl={float(losses['kl'].detach()):.1f}  "
                    f"total={float(losses['total'].detach()):.4f}  "
                    f"({batch_dt:.1f}s/batch)"
                )

        means = {k: v / max(n_batches, 1) for k, v in epoch_totals.items()}

        # Posterior-collapse diagnostic: every epoch, score posterior std
        # against ground truth on the fixed validation batch. Cost is one
        # forward pass per epoch — negligible relative to training.
        # Restore the validation anatomy before scoring so we don't measure
        # collapse through a stale lead-field/distances pivot.
        if variable_anatomy:
            model.set_lead_field(val_samples[0].lead_field)
        if model.use_delays:
            model.set_distances(val_samples[0].distances)
        diag = _posterior_collapse_diagnostics(model, val_samples, diag_targets)
        means.update(diag)
        history.append(means)

        breakdown = " ".join(
            f"{k}={means[k]:.4f}"
            for k in ("recon", "error_energy", "monotone", "dynamics", "sparse", "anatomy", "kl")
            if k in means
        )
        # Compact posterior-collapse line: ratio of posterior-mean std to true std for each target.
        collapse_summary = " ".join(
            f"{t}_collapse={diag[f'{t}_mean_std']/max(diag[f'{t}_true_std'], 1e-9):.3f}"
            for t in diag_targets
        )
        epoch_dt = time.time() - epoch_t0
        elapsed = time.time() - training_t0
        eta_s = elapsed / (epoch + 1) * (epochs - epoch - 1)
        print(
            f"epoch {epoch+1}/{epochs}  kl_w={kl_w:.2e}  "
            f"total={means.get('total', float('nan')):.6f}  {breakdown}  "
            f"{collapse_summary}  "
            f"[{epoch_dt:.1f}s  elapsed={elapsed/60:.1f}m  ETA={eta_s/60:.1f}m]"
        )

        if not math.isfinite(means.get("total", float("nan"))):
            print("loss is not finite — aborting training")
            return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "history": history,
            "config": cfg,
            "summary": summary,
            "anatomy_mode": "variable" if variable_anatomy else "fixed",
        },
        args.output,
    )
    print(f"wrote reduced inverse model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
