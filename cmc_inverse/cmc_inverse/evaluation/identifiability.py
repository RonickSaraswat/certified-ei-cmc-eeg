"""Identifiability analysis for CMC parameters via posterior recovery (Stage 4).

For each candidate inference target, run a small inverse model on a synthetic
dataset with known ground truth and report:

  - Coverage of the 90% credible interval (fraction of held-out samples whose
    true value lies inside the posterior CI).
  - Posterior contraction ratio: posterior_std / prior_std. Lower = more
    informative posterior.
  - Class label A / B / C / D, per the rubric in
    cmc_inverse_risk_mitigation_plan.md:633-640:
        A: identifiable and validated     coverage in [0.85, 0.95] AND contraction <= 0.5
        B: identifiable in simulation     coverage in [0.7, 0.95]  AND contraction <= 0.7
        C: weakly identifiable             coverage outside [0.7, 0.99]  OR contraction > 0.9
        D: fixed prior parameter           manually set; never inferred

This is a *simulation-side* check; the spec at risk-mitigation-plan.md:644
requires external validation before assigning class A in real-data settings.

The runner is intentionally cheap — short epochs, small R, small batch — so
it can serve as a pre-training gate during development. For publication-grade
posterior calibration use evaluation/calibration.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch
from torch import Tensor

from cmc_inverse.cmc.node_torch import constrain_params
from cmc_inverse.inverse.model import InferenceOutput, InverseModel
from cmc_inverse.inverse.posterior_head import (
    CMCPosterior,
    EnsembleCMCPosterior,
    LowRankCMCPosterior,
)
from cmc_inverse.training.losses import InverseLoss, LossWeights
from cmc_inverse.training.simulate import (
    SimulationConfig,
    SimulationSample,
    simulate_batch,
)

# Ordered list of inference targets exposed by InverseModel
TargetName = str

# Map from human-readable parameter name to the index inside the [N_PARAMS=13]
# constrained parameter vector. See cmc_inverse/cmc/node_torch.py.
PARAM_INDEX: dict[TargetName, int] = {
    "tau_e": 0,
    "tau_i": 1,
    "H_e": 2,
    "H_i": 3,
    "g_Is_to_Es": 4,
    "g_Eg_to_Es": 5,
    "g_Ed_to_Es": 6,
    "g_Es_to_Is": 7,
    "g_Ig_to_Eg": 8,
    "g_Eg_to_Ig": 9,
    "g_Es_to_Ed": 10,
    "g_Id_to_Ed": 11,
    "g_Ed_to_Id": 12,
}

DEFAULT_TARGETS: tuple[TargetName, ...] = ("tau_e", "tau_i", "H_e", "H_i")


@dataclass
class TargetReport:
    name: TargetName
    coverage: float
    posterior_std: float
    prior_std: float
    contraction: float  # posterior_std / prior_std (smaller = more informative)
    n_samples: int
    parameter_class: str  # one of "A", "B", "C", "D"


@dataclass
class IdentifiabilityReport:
    targets: list[TargetReport] = field(default_factory=list)
    n_train: int = 0
    n_test: int = 0
    n_regions: int = 0
    n_epochs: int = 0
    final_train_loss: float = float("nan")

    def to_dict(self) -> dict[str, object]:
        return {
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_regions": self.n_regions,
            "n_epochs": self.n_epochs,
            "final_train_loss": self.final_train_loss,
            "targets": [
                {
                    "name": t.name,
                    "coverage": t.coverage,
                    "posterior_std": t.posterior_std,
                    "prior_std": t.prior_std,
                    "contraction": t.contraction,
                    "n_samples": t.n_samples,
                    "class": t.parameter_class,
                }
                for t in self.targets
            ],
        }


def _build_anatomy(samples: list[SimulationSample]) -> tuple[Tensor, Tensor]:
    """Use the first sample's SC and lead field as shared anatomy (training shortcut).

    Returns:
        sc:         [R, R] float32
        lead_field: [C, R] float32
    """
    return samples[0].sc, samples[0].lead_field


def _sample_to_batch(samples: Iterable[SimulationSample]) -> tuple[Tensor, Tensor]:
    """Stack a list of samples into ([B, T, C] eeg, [B, R, N_PARAMS] params)."""
    eeg_list = [s.eeg.unsqueeze(0) for s in samples]
    params_list = [s.params.unsqueeze(0) for s in samples]
    return torch.cat(eeg_list, dim=0), torch.cat(params_list, dim=0)


def _train_model(
    model: InverseModel,
    train_samples: list[SimulationSample],
    sc: Tensor,
    n_epochs: int,
    batch_size: int,
    lr: float,
) -> float:
    """Train the inverse model on `train_samples`.

    Returns the final epoch's mean batch loss.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = InverseLoss(LossWeights())
    final_loss = float("nan")

    for _ in range(n_epochs):
        perm = torch.randperm(len(train_samples))
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, len(train_samples), batch_size):
            idx = perm[s : s + batch_size]
            batch = [train_samples[int(i)] for i in idx]
            eeg, _ = _sample_to_batch(batch)
            traj = torch.stack([b.trajectory for b in batch], dim=0)
            out = model(eeg, sc)
            losses = loss_fn(out, eeg, sc, trajectory_gt=traj)
            opt.zero_grad()
            losses["total"].backward()
            opt.step()
            epoch_loss += float(losses["total"].detach().cpu().item())
            n_batches += 1
        final_loss = epoch_loss / max(n_batches, 1)
    return final_loss


def _evaluate_targets(
    model: InverseModel,
    test_samples: list[SimulationSample],
    sc: Tensor,
    targets: list[TargetName],
) -> dict[TargetName, tuple[float, float]]:
    """Return per-target (coverage90, posterior_std) on `test_samples`.

    Coverage is averaged across samples and across regions; std is averaged
    across samples and regions.
    """
    model.eval()
    n_test = len(test_samples)
    cov_acc: dict[TargetName, list[float]] = {t: [] for t in targets}
    std_acc: dict[TargetName, list[float]] = {t: [] for t in targets}

    with torch.no_grad():
        for sample in test_samples:
            eeg = sample.eeg.unsqueeze(0)  # [1, T, C]
            params_true = sample.params.unsqueeze(0)  # [1, R, N_PARAMS]
            out: InferenceOutput = model(eeg, sc)

            posterior = out.posterior
            theta_mu_raw: Tensor
            theta_std_raw: Tensor
            if isinstance(posterior, CMCPosterior):
                theta_mu_raw = posterior.theta_mean  # [1, R, N_PARAMS]
                theta_std_raw = posterior.theta_log_std.exp()
            elif isinstance(posterior, LowRankCMCPosterior):
                theta_mu_raw = posterior.theta_mean
                theta_std_raw = posterior.marginal_std("theta")
            elif isinstance(posterior, EnsembleCMCPosterior):
                # Ensemble marginal: within-member variance averaged + between-member variance.
                means = posterior.stacked_means("theta")  # [K, 1, R, N_PARAMS]
                log_stds = posterior.stacked_log_stds("theta")
                theta_mu_raw = means.mean(dim=0)
                within_var = (2.0 * log_stds).exp().mean(dim=0)
                between_var = means.var(dim=0, unbiased=False)
                theta_std_raw = (within_var + between_var).sqrt()
            else:
                raise TypeError(f"unsupported posterior type: {type(posterior)!r}")

            # Map mean from unconstrained space to constrained space via softplus.
            # std maps approximately by the local Jacobian: d softplus / dx = sigmoid(x).
            jac = torch.sigmoid(theta_mu_raw)  # [1, R, N_PARAMS]
            theta_mu = constrain_params(theta_mu_raw)  # [1, R, N_PARAMS]
            theta_std = theta_std_raw * jac  # propagated std in constrained space

            for t in targets:
                k = PARAM_INDEX[t]
                mu = theta_mu[..., k]  # [1, R]
                std = theta_std[..., k]
                tru = params_true[..., k]
                lo = mu - 1.645 * std
                hi = mu + 1.645 * std
                inside = ((tru >= lo) & (tru <= hi)).float().mean().item()
                cov_acc[t].append(float(inside))
                std_acc[t].append(float(std.mean().item()))

    out_map: dict[TargetName, tuple[float, float]] = {}
    for t in targets:
        out_map[t] = (
            float(np.mean(cov_acc[t])) if cov_acc[t] else 0.0,
            float(np.mean(std_acc[t])) if std_acc[t] else 0.0,
        )
    _ = n_test  # silence unused-variable warnings in mypy-strict
    return out_map


def _classify(coverage: float, contraction: float) -> str:
    """Map (coverage, contraction) to A/B/C per the rubric."""
    if 0.85 <= coverage <= 0.95 and contraction <= 0.5:
        return "A"
    if 0.70 <= coverage <= 0.95 and contraction <= 0.7:
        return "B"
    return "C"


def run_identifiability(
    cfg: SimulationConfig,
    targets: Iterable[TargetName] = DEFAULT_TARGETS,
    n_train: int = 64,
    n_test: int = 32,
    n_epochs: int = 5,
    batch_size: int = 8,
    hidden_dim: int = 32,
    n_iterations: int = 2,
    lr: float = 3e-4,
    seed: int = 0,
) -> IdentifiabilityReport:
    """Run a small recovery experiment and produce A/B/C labels per target.

    Args:
        cfg:         simulation config (defines region count, signal length, etc.)
        targets:     parameter names to evaluate. Default: tau_e, tau_i, H_e, H_i.
        n_train:     number of synthetic samples used to train the inverse model.
        n_test:      number of held-out samples used to compute coverage.
        n_epochs:    optimiser epochs.
        batch_size:  minibatch size.
        hidden_dim:  encoder/graph hidden dim (small for fast tests).
        n_iterations:K — predictive-correction iterations.
        lr:          learning rate.
        seed:        rng seed.

    Returns:
        IdentifiabilityReport
    """
    target_list = list(targets)
    for t in target_list:
        if t not in PARAM_INDEX:
            raise ValueError(f"unknown target {t!r}; expected one of {list(PARAM_INDEX)}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_samples = simulate_batch(cfg, n_train, rng)
    test_samples = simulate_batch(cfg, n_test, rng)

    sc, lead_field = _build_anatomy(train_samples)
    n_channels = lead_field.shape[0]
    n_regions = lead_field.shape[1]

    model = InverseModel(
        n_eeg_channels=n_channels,
        n_regions=n_regions,
        lead_field=lead_field,
        hidden_dim=hidden_dim,
        enc_layers=2,
        graph_layers=1,
        n_iterations=n_iterations,
        n_sim_steps=cfg.n_steps,
        dt=cfg.dt,
    )

    final_loss = _train_model(
        model, train_samples, sc, n_epochs=n_epochs, batch_size=batch_size, lr=lr
    )

    # Prior std: width of the simulator's per-target sampling range
    prior_std: dict[TargetName, float] = {}
    for t in target_list:
        if t == "tau_e":
            lo, hi = cfg.tau_e_range
        elif t == "tau_i":
            lo, hi = cfg.tau_i_range
        elif t == "H_e":
            lo, hi = cfg.H_e_range
        elif t == "H_i":
            lo, hi = cfg.H_i_range
        else:
            # Gain targets — no per-knob range in SimulationConfig; use Jansen-Rit
            # default with 25% nominal spread as a conservative prior std.
            lo, hi = 0.75, 1.25
        prior_std[t] = float((hi - lo) / np.sqrt(12.0))  # std of uniform(lo, hi)

    cov_std = _evaluate_targets(model, test_samples, sc, target_list)

    report = IdentifiabilityReport(
        n_train=n_train,
        n_test=n_test,
        n_regions=n_regions,
        n_epochs=n_epochs,
        final_train_loss=final_loss,
    )
    for t in target_list:
        coverage, post_std = cov_std[t]
        prior = prior_std[t]
        contraction = post_std / max(prior, 1e-12)
        report.targets.append(
            TargetReport(
                name=t,
                coverage=coverage,
                posterior_std=post_std,
                prior_std=prior,
                contraction=contraction,
                n_samples=n_test,
                parameter_class=_classify(coverage, contraction),
            )
        )
    return report
