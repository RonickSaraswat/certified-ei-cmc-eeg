"""CLI: run one whole-brain simulation and write EEG + ground-truth tensors.

Usage:
    python -m cmc_inverse.scripts.simulate_wholebrain \
        --config cmc_inverse/configs/small_synthetic.yaml \
        --output reports/wholebrain_sample.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cmc_inverse.training.simulate import simulate_one
from cmc_inverse.utils.config import load_config, make_simulation_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/wholebrain_sample.npz"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    rng = np.random.default_rng(args.seed)
    sample = simulate_one(sim_cfg, rng)

    eeg = sample.eeg.numpy()
    if not np.all(np.isfinite(eeg)):
        print("WARNING: EEG contains non-finite values")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        eeg=eeg,
        trajectory=sample.trajectory.numpy(),
        sc=sample.sc.numpy(),
        lead_field=sample.lead_field.numpy(),
        delay_steps=sample.delay_steps.numpy(),
        params=sample.params.numpy(),
    )
    print(f"wrote whole-brain sample with eeg shape={eeg.shape} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
