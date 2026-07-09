"""Atlas-scale identifiability under REAL volume-conduction geometry.

The synthetic benchmark uses a random column-normalised lead field, which is
well-conditioned and flatters identifiability. Real EEG lead fields are smooth
(volume conduction makes neighbouring electrodes see highly correlated source
mixtures), so their *effective* dimensionality is far below the channel count.
At atlas scale the channel count is itself below the region count (LEMON: C=61
< R=68), so the observable cannot even resolve region-level activity, let alone
the laminar FF/FB decomposition.

This script quantifies that. It builds two lead fields at matched (C, R):
  * random            - iid Gaussian, column-normalised (the synthetic default).
  * volume-conduction - radial dipoles on an inner (cortical) sphere, electrodes
                        on a scalp cap, infinite-medium dipole potential. A crude
                        but physically-motivated forward that captures the key
                        property (spatial smoothness -> correlated columns).
                        The publication-grade upgrade is an MNE fsaverage BEM
                        lead field (needs `pip install nibabel` + fsaverage); the
                        qualitative rank collapse is identical.

It reports each lead field's effective rank, condition number, and participation
ratio (a soft effective-dimensionality measure), and -- with --run-fim -- the
FF/FB Fisher-information rank under each lead field on a synthetic anatomy.

NOTE: this is the *honest* real-geometry probe. It does not claim a real
subject-specific lead field; it shows that volume-conduction physics lowers the
identifiable dimensionality below what the random-lead-field synthetic implies.

Usage:
    python -m cmc_inverse.scripts.run_atlas_realgeom_fim \
        --n-channels 61 --n-regions 68 --output reports/atlas_realgeom/leadfield_rank.json
    # add --run-fim --fim-regions 16 for the (slower) FF/FB FIM comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _fib_cap(n: int, radius: float, max_phi: float, jitter: float, rng) -> np.ndarray:
    """n points on a spherical cap (phi in [0, max_phi]) via a Fibonacci spiral."""
    i = np.arange(n) + 0.5
    phi = max_phi * (i / n)  # polar angle restricted to the cap
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = radius * np.c_[
        np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)
    ]
    return pts + jitter * rng.standard_normal(pts.shape)


def volume_conduction_lead_field(n_channels: int, n_regions: int, seed: int = 0) -> np.ndarray:
    """Radial-dipole / scalp-electrode infinite-medium forward, column-normalised."""
    rng = np.random.default_rng(seed)
    elec = _fib_cap(n_channels, radius=1.0, max_phi=0.62 * np.pi, jitter=0.0, rng=rng)
    src = _fib_cap(n_regions, radius=0.72, max_phi=0.95 * np.pi, jitter=0.03, rng=rng)
    nrm = src / np.linalg.norm(src, axis=1, keepdims=True)  # radial orientation
    L = np.zeros((n_channels, n_regions))
    for c in range(n_channels):
        d = elec[c] - src
        dist = np.linalg.norm(d, axis=1)
        L[c] = np.sum(nrm * d, axis=1) / (dist ** 3 + 1e-9)
    return (L / np.linalg.norm(L, axis=0, keepdims=True)).astype(np.float32)


def random_lead_field(n_channels: int, n_regions: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n_channels, n_regions))
    return (L / np.linalg.norm(L, axis=0, keepdims=True)).astype(np.float32)


def lead_field_stats(L: np.ndarray, thr: float = 1e-3) -> dict:
    s = np.linalg.svd(L, compute_uv=False)
    eff_rank = int((s > thr * s[0]).sum())
    cond = float(s[0] / s[s > 1e-12].min())
    participation = float((s.sum() ** 2) / (s ** 2).sum())
    return {
        "shape": list(L.shape),
        "eff_rank_1e-3": eff_rank,
        "condition_number": cond,
        "participation_ratio": participation,
        "singular_values_top10": [float(x) for x in s[:10]],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-channels", type=int, default=61)
    p.add_argument("--n-regions", type=int, default=68)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("reports/atlas_realgeom/leadfield_rank.json"))
    p.add_argument("--run-fim", action="store_true", help="also run the FF/FB FIM (slow)")
    p.add_argument("--fim-regions", type=int, default=16, help="R for the FIM comparison")
    p.add_argument("--fim-channels", type=int, default=16)
    p.add_argument("--fim-steps", type=int, default=120)
    p.add_argument("--config", type=Path, default=Path("cmc_inverse/configs/delayed_synthetic_v2_edgewise.yaml"))
    args = p.parse_args(argv)

    out: dict = {"n_channels": args.n_channels, "n_regions": args.n_regions, "lead_fields": {}}
    print(f"Lead-field dimensionality at C={args.n_channels}, R={args.n_regions}:")
    for name, builder in [("random", random_lead_field), ("volume_conduction", volume_conduction_lead_field)]:
        L = builder(args.n_channels, args.n_regions, args.seed)
        st = lead_field_stats(L)
        out["lead_fields"][name] = st
        print(
            f"  {name:18s} eff_rank={st['eff_rank_1e-3']:3d}  cond={st['condition_number']:.1e}  "
            f"participation_ratio={st['participation_ratio']:.1f}  (regions={args.n_regions})"
        )

    if args.run_fim:
        import torch
        from cmc_inverse.evaluation.fisher_information import compute_fim, identifiability_spectrum
        from cmc_inverse.inverse.model import InverseModel
        from cmc_inverse.training.simulate import SimulationSample, simulate_batch
        from cmc_inverse.utils.config import load_config, make_simulation_config

        Rf, Cf = args.fim_regions, args.fim_channels
        cfg = load_config(args.config)
        sim_cfg = make_simulation_config(cfg)
        sim_cfg.n_regions = Rf
        sim_cfg.n_channels = Cf
        sim_cfg.n_steps = args.fim_steps
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        sample = simulate_batch(sim_cfg, 1, rng)[0]
        model = InverseModel.from_config(cfg, lead_field=sample.lead_field, n_sim_steps=Rf, dt=sim_cfg.dt)
        model.eval()
        out["fim"] = {"R": Rf, "C": Cf, "n_params": 2 * Rf * Rf}
        print(f"\nFF/FB FIM rank at R={Rf}, C={Cf} (2R^2={2 * Rf * Rf} params):")
        for name, builder in [("random", random_lead_field), ("volume_conduction", volume_conduction_lead_field)]:
            L = torch.from_numpy(builder(Cf, Rf, args.seed))
            s2 = SimulationSample(
                eeg=sample.eeg, trajectory=sample.trajectory, sc=sample.sc,
                lead_field=L, delay_steps=sample.delay_steps, distances=sample.distances,
                params=sample.params, g_ff=sample.g_ff, g_fb=sample.g_fb,
            )
            model.set_lead_field(L)
            fim = compute_fim(model, s2, wrt="g_ff_g_fb", observable="csd", band=(1.0, 45.0))
            spec = identifiability_spectrum(fim)
            out["fim"][name] = {"rank": int(spec["rank"]), "condition_number": float(spec["condition_number"])}
            print(f"  {name:18s} FF/FB FIM rank={spec['rank']:3d}  (of {2 * Rf * Rf})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
