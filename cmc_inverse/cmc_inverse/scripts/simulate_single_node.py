"""CLI: integrate one CMC node and write its trajectory + final firing rates.

Usage:
    python -m cmc_inverse.scripts.simulate_single_node \
        --config cmc_inverse/configs/small_synthetic.yaml \
        --output reports/single_node_trajectory.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cmc_inverse.cmc.integrate import rk4
from cmc_inverse.cmc.node import CMCNode
from cmc_inverse.utils.config import load_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/single_node_trajectory.npy"))
    p.add_argument("--n-steps", type=int, default=1000, help="integration steps (overrides cfg)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    dt = float(cfg["simulation"]["dt"])

    node = CMCNode()
    state0 = node.zero_state()
    traj = rk4(lambda _t, y: node.derivatives(y), state0, dt=dt, n_steps=args.n_steps)

    if not np.all(np.isfinite(traj)):
        print("WARNING: trajectory contains non-finite values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, traj)
    print(f"wrote single-node trajectory shape={traj.shape} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
