"""CLI: run global sensitivity analysis and emit a YAML report.

Usage:
    python -m cmc_inverse.scripts.run_sensitivity \
        --config cmc_inverse/configs/small_synthetic.yaml \
        --output reports/sensitivity.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

from cmc_inverse.evaluation.sensitivity import classify, run_oat_sensitivity
from cmc_inverse.utils.config import load_config, make_simulation_config


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except AttributeError:
        pass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path, help="YAML config path")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("reports/sensitivity.yaml"),
        help="output YAML report path",
    )
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sim_cfg = make_simulation_config(cfg)
    s = cfg["sensitivity"]
    seed = int(cfg["training"]["seed"])

    n_samples = int(s["n_samples"])
    print(
        f"running OAT sensitivity: n_samples={n_samples}, delta_frac={s['delta_frac']}, "
        f"R={sim_cfg.n_regions}, n_steps={sim_cfg.n_steps}"
    )
    t0 = time.time()
    report = run_oat_sensitivity(
        base_cfg=sim_cfg,
        n_samples=n_samples,
        delta_frac=float(s["delta_frac"]),
        seed=seed,
    )
    print(f"  sensitivity sweep finished in {time.time() - t0:.1f}s ({len(report.records)} records)")
    classify(
        report,
        a_threshold=float(s["a_threshold"]),
        b_threshold=float(s["b_threshold"]),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        yaml.safe_dump(report.to_dict(), fh, sort_keys=False)
    print(f"wrote sensitivity report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
