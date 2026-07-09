"""CLI: train a small inverse model, evaluate posterior calibration, write a report.

Writes:
  * ``<output>``                — JSON summary metrics (coverage, ECE, SBC p-value, …)
  * ``<output_stem>_arrays.npz`` — side-car NumPy archive holding the raw arrays
    needed for figure generation (posterior samples, true params, ranks,
    posterior-mean predictions, calibration curve, plus one representative
    test example with its per-iteration EEG predictions and inferred
    effective-connectivity matrices).

Usage:
    python -m cmc_inverse.scripts.evaluate_calibration \
        --config cmc_inverse/configs/small_synthetic.yaml \
        --output reports/calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import constrain_params
from cmc_inverse.evaluation.calibration import (
    calibration_curve,
    credible_interval_coverage,
    sbc_rank,
    sbc_uniformity_pvalue,
)
from cmc_inverse.evaluation.identifiability import PARAM_INDEX
from cmc_inverse.inverse.model import InferenceOutput, InverseModel
from cmc_inverse.training.losses import InverseLoss, LossWeights
from cmc_inverse.training.simulate import (
    SimulationSample,
    simulate_batch,
    simulate_grouped_batches,
)
from cmc_inverse.utils.config import load_config, make_simulation_config


def _set_model_anatomy(model: InverseModel, sample: SimulationSample) -> None:
    """Set model anatomy buffers to match one synthetic sample."""
    model.set_lead_field(sample.lead_field)
    if getattr(model, "use_delays", False):
        model.set_distances(sample.distances)


def _stack_batch(batch: list[SimulationSample]) -> dict[str, torch.Tensor]:
    """Stack same-anatomy samples for calibration training."""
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
        "eeg": torch.stack([s.eeg for s in batch], dim=0),
        "trajectory": torch.stack([s.trajectory for s in batch], dim=0),
        "sc": pivot.sc,
        "lead_field": pivot.lead_field,
        "distances": pivot.distances,
    }


def _train(
    model: InverseModel,
    groups: list[list[SimulationSample]],
    epochs: int,
    lr: float,
    dt: float = 1.0,
    kl_weight_base: float = LossWeights().kl,
    kl_warmup_epochs: int = 0,
    spectral_weight: float = 0.0,
    spectral_alpha_weight: float = 0.0,
    spectral_beta_weight: float = 0.0,
    spectral_complex_weight: float = 0.0,
    spectral_complex_alpha_weight: float = 0.0,
    csd_alpha_weight: float = 0.0,
    coherence_alpha_weight: float = 0.0,
) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    final = float("nan")
    log_every = max(epochs // 20, 1)
    fs = 1000.0 / dt
    t0 = time.time()
    for epoch in range(epochs):
        if kl_warmup_epochs > 0:
            kl_w = min((epoch + 1) / kl_warmup_epochs, 1.0) * kl_weight_base
        else:
            kl_w = kl_weight_base
        # Match the spectral weights used by the headline training script so the
        # calibration model trains with the same objective. Note: LossWeights
        # accepts whichever spectral fields exist in the current build; passing
        # zeros when a field is unused keeps the loss inert.
        loss_kwargs = {"kl": kl_w}
        for name, val in [
            ("spectral", spectral_weight),
            ("spectral_alpha", spectral_alpha_weight),
            ("spectral_beta", spectral_beta_weight),
            ("spectral_complex", spectral_complex_weight),
            ("spectral_complex_alpha", spectral_complex_alpha_weight),
            ("csd_alpha", csd_alpha_weight),
            ("coherence_alpha", coherence_alpha_weight),
        ]:
            if (
                hasattr(LossWeights, "__dataclass_fields__")
                and name in LossWeights.__dataclass_fields__
            ):
                loss_kwargs[name] = val
        fn = InverseLoss(LossWeights(**loss_kwargs), fs=fs)
        epoch_total = 0.0
        n_batches = 0
        for batch in groups:
            stacked = _stack_batch(batch)
            _set_model_anatomy(model, batch[0])
            out: InferenceOutput = model(stacked["eeg"], stacked["sc"])
            losses = fn(
                out,
                stacked["eeg"],
                stacked["sc"],
                trajectory_gt=stacked["trajectory"],
                dt=dt,
            )
            opt.zero_grad()
            losses["total"].backward()
            opt.step()
            epoch_total += float(losses["total"].detach().item())
            n_batches += 1
        final = epoch_total / max(n_batches, 1)
        if (epoch + 1) % log_every == 0 or epoch + 1 == epochs:
            elapsed = time.time() - t0
            eta = elapsed / (epoch + 1) * (epochs - epoch - 1)
            print(
                f"  [calib-train] epoch {epoch+1}/{epochs}  "
                f"mean_total={final:.4f}  "
                f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s"
            )
    return final


def _gather_posterior_samples(
    model: InverseModel,
    test: list[SimulationSample],
    n_samples: int,
    target_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (posterior_samples, targets) in shape suitable for SBC/coverage."""
    model.eval()
    sample_stacks: list[np.ndarray] = []
    target_stacks: list[np.ndarray] = []
    n_test = len(test)
    log_every = max(n_test // 10, 1)
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(test):
            _set_model_anatomy(model, s)
            eeg = s.eeg.unsqueeze(0)
            out = model(eeg, s.sc)
            theta_mu_raw = out.posterior.theta_mean  # [1, R, N_PARAMS]
            theta_ls = out.posterior.theta_log_std
            # Sample in unconstrained space, then map through constrain_params
            eps = torch.randn(n_samples, *theta_mu_raw.shape)
            raw = theta_mu_raw.unsqueeze(0) + eps * theta_ls.exp().unsqueeze(0)
            constrained = constrain_params(raw)  # [S, 1, R, N_PARAMS]
            # pick target columns
            cols = [PARAM_INDEX[n] for n in target_names]
            sub = constrained[..., cols].squeeze(1).numpy()  # [S, R, T]
            sample_stacks.append(sub[:, None])  # [S, 1, R, T]
            tgt = s.params[..., cols].numpy()  # [R, T]
            target_stacks.append(tgt[None])  # [1, R, T]
            if (i + 1) % log_every == 0 or i + 1 == n_test:
                elapsed = time.time() - t0
                eta = elapsed / (i + 1) * (n_test - i - 1)
                print(
                    f"  [calib-posterior] test {i+1}/{n_test}  "
                    f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s"
                )
    posterior = np.concatenate(sample_stacks, axis=1)  # [S, n_examples, R, T]
    targets = np.concatenate(target_stacks, axis=0)  # [n_examples, R, T]
    return posterior, targets


def _gather_representative_example(
    model: InverseModel,
    sample: SimulationSample,
) -> dict[str, np.ndarray]:
    """Run one inference pass and return arrays for the per-example figures.

    Returned arrays:
        eeg           [T, C]            observed synthetic EEG
        y_hats        [K_iter, T, C]    predicted EEG at each correction step
        g_ff_true     [R, R]            ground-truth feedforward gains
        g_ff_inferred [R, R]            constrained posterior-mean FF gains
        g_fb_true     [R, R]
        g_fb_inferred [R, R]
    """
    import torch.nn.functional as F  # local — keeps top-level imports lean

    model.eval()
    with torch.no_grad():
        _set_model_anatomy(model, sample)
        eeg = sample.eeg.unsqueeze(0)  # [1, T, C]
        out = model(eeg, sample.sc)
        # Predicted EEG per iteration: list[Tensor [1, T, C]]
        y_hats = torch.stack([y.squeeze(0) for y in out.y_hats], dim=0).cpu().numpy()
        # Inferred connectivity must use the same structural base as the model
        # consumed during training. With use_connectome=True the predictive loop
        # multiplies softplus(g_raw) by connectome_op(sc), not by raw SC, so
        # reporting softplus(g_raw)*sc here would understate what the model learned.
        if getattr(model, "connectome_op", None) is not None:
            base = model.connectome_op(sample.sc).unsqueeze(0)
        else:
            base = sample.sc.unsqueeze(0)
        g_ff_inf = (F.softplus(out.posterior.g_ff_mean) * base).squeeze(0).cpu().numpy()
        g_fb_inf = (F.softplus(out.posterior.g_fb_mean) * base).squeeze(0).cpu().numpy()
    return {
        "eeg": sample.eeg.cpu().numpy(),
        "y_hats": y_hats,
        "g_ff_true": sample.g_ff.cpu().numpy(),
        "g_ff_inferred": g_ff_inf,
        "g_fb_true": sample.g_fb.cpu().numpy(),
        "g_fb_inferred": g_fb_inf,
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except AttributeError:
        pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/calibration.json"))
    p.add_argument("--posterior-samples", type=int, default=200)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    tcfg = cfg["training"]
    targets = list(cfg["identifiability"]["targets"])

    torch.manual_seed(int(tcfg["seed"]))
    rng = np.random.default_rng(int(tcfg["seed"]))
    batch_size = int(tcfg["batch_size"])
    n_train = int(tcfg["n_train"])
    n_test = int(tcfg["n_test"])
    variable_anatomy = bool(tcfg.get("variable_anatomy", True))
    print(f"simulating {n_train} train + {n_test} test samples...")
    t0 = time.time()
    if variable_anatomy:
        n_groups = max(n_train // batch_size, 1)
        train_groups = simulate_grouped_batches(sim_cfg, n_groups, batch_size, rng)
    else:
        train_groups = simulate_grouped_batches(sim_cfg, 1, n_train, rng)
    test = simulate_batch(sim_cfg, n_test, rng)
    print(f"  done in {time.time() - t0:.1f}s")

    pivot = train_groups[0][0]
    L = pivot.lead_field
    model = InverseModel.from_config(cfg, lead_field=L)
    _set_model_anatomy(model, pivot)
    if getattr(model, "use_delays", False):
        print(
            "  [calib] set_distances on model; "
            f"v_cond init = {float(model.simulator.v_cond):.3f} mm/ms"
        )
    final_loss = _train(
        model,
        train_groups,
        epochs=int(tcfg["epochs"]),
        lr=float(tcfg["lr"]),
        dt=sim_cfg.dt,
        kl_weight_base=float(tcfg.get("kl_weight", LossWeights().kl)),
        kl_warmup_epochs=int(tcfg.get("kl_warmup_epochs", 0)),
        spectral_weight=float(tcfg.get("spectral_weight", 0.0)),
        spectral_alpha_weight=float(tcfg.get("spectral_alpha_weight", 0.0)),
        spectral_beta_weight=float(tcfg.get("spectral_beta_weight", 0.0)),
        spectral_complex_weight=float(tcfg.get("spectral_complex_weight", 0.0)),
        spectral_complex_alpha_weight=float(tcfg.get("spectral_complex_alpha_weight", 0.0)),
        csd_alpha_weight=float(tcfg.get("csd_alpha_weight", 0.0)),
        coherence_alpha_weight=float(tcfg.get("coherence_alpha_weight", 0.0)),
    )

    posterior, gt = _gather_posterior_samples(
        model, test, n_samples=args.posterior_samples, target_names=targets
    )

    coverage_90 = credible_interval_coverage(posterior, gt, level=0.9)
    coverage_50 = credible_interval_coverage(posterior, gt, level=0.5)
    curve = calibration_curve(posterior, gt)
    ranks = sbc_rank(posterior, gt)
    sbc_p = sbc_uniformity_pvalue(ranks, n_bins=20)

    report = {
        "config": str(args.config),
        "final_train_loss": final_loss,
        "n_train": n_train,
        "n_test": n_test,
        "anatomy_mode": "variable_per_group" if variable_anatomy else "fixed",
        "posterior_samples": int(args.posterior_samples),
        "targets": targets,
        "coverage_90": coverage_90,
        "coverage_50": coverage_50,
        "ece": curve.ece,
        "sbc_uniformity_pvalue": sbc_p,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(json.dumps(report, indent=2, default=float))

    # ---- Side-car arrays for the plotting CLI (Figs 7, 8, 9, 10, 11, 13) ----
    representative = _gather_representative_example(model, test[0])
    arrays_path = args.output.with_name(args.output.stem + "_arrays.npz")
    np.savez(
        arrays_path,
        posterior_samples=posterior,
        true_params=gt,
        posterior_mean=posterior.mean(axis=0),
        ranks=ranks,
        curve_nominal=np.asarray(curve.levels, dtype=np.float64),
        curve_empirical=np.asarray(curve.empirical, dtype=np.float64),
        target_names=np.asarray(targets, dtype=object),
        eeg=representative["eeg"],
        y_hats=representative["y_hats"],
        g_ff_true=representative["g_ff_true"],
        g_ff_inferred=representative["g_ff_inferred"],
        g_fb_true=representative["g_fb_true"],
        g_fb_inferred=representative["g_fb_inferred"],
    )
    print(f"wrote calibration arrays to {arrays_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
