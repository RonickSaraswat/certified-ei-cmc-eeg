"""Project global FF/FB MAP errors onto identifiable FIM subspaces.

This script compares fitted and ground-truth global single-matrix FF/FB
parameters in the same raw coordinate system used by the FIM:

    raw_vector = [g_ff_raw.reshape(-1), g_fb_raw.reshape(-1)]

It does not analyze local CMC parameters and does not imply generative per-band
couplings. If the selected FIM row was computed from an observable-side band,
the projection answers: which global FF/FB directions affect that band-limited
observable?

Usage:
    python -m cmc_inverse.scripts.run_subspace_projection \
        --fim reports/fim_sweep/fim_sweep.json \
        --map reports/map_baseline/global_ff_fb.json \
        --output reports/subspace_projection/global_ff_fb_alpha_csd.json \
        --band alpha \
        --observable csd \
        --delay-scale 1.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
    y_flat = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_flat.std() <= 1e-12 or y_flat.std() <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x_flat, y_flat)[0, 1])


def _select_fim_row(
    fim_report: dict,
    band: str,
    observable: str,
    delay_scale: float,
) -> dict:
    for row in fim_report.get("results", []):
        if str(row.get("band")) != band:
            continue
        if str(row.get("observable")) != observable:
            continue
        if abs(float(row.get("delay_scale")) - delay_scale) > 1e-9:
            continue
        return row
    raise ValueError(
        "no FIM row matched "
        f"band={band!r}, observable={observable!r}, delay_scale={delay_scale}"
    )


def _eigendecompose_identifiable(
    fim: np.ndarray,
    threshold_frac: float,
    abs_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    fim = np.asarray(fim, dtype=np.float64)
    if fim.ndim != 2 or fim.shape[0] != fim.shape[1]:
        raise ValueError(f"expected square FIM matrix, got shape={fim.shape}")
    fim = 0.5 * (fim + fim.T)
    eigvals, eigvecs = np.linalg.eigh(fim)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    eigvecs = eigvecs[:, order]
    max_eig = float(eigvals[0]) if eigvals.size else 0.0
    threshold = (
        float(abs_threshold) if abs_threshold is not None else threshold_frac * max(max_eig, 1e-30)
    )
    rank = int(np.sum(eigvals > threshold))
    return eigvals, eigvecs, rank, threshold


def _projection_metrics(
    truth: np.ndarray,
    fit: np.ndarray,
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    rank: int,
) -> dict[str, float]:
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    fit = np.asarray(fit, dtype=np.float64).reshape(-1)
    if truth.shape != fit.shape:
        raise ValueError(f"truth and fit vectors differ: {truth.shape} vs {fit.shape}")
    if eigvecs.shape[0] != truth.shape[0]:
        raise ValueError(
            f"FIM dimension {eigvecs.shape[0]} does not match vector length {truth.shape[0]}"
        )

    delta = fit - truth
    coeff_delta = eigvecs.T @ delta
    coeff_truth = eigvecs.T @ truth
    coeff_fit = eigvecs.T @ fit
    total_error = float(np.dot(delta, delta))
    total_error_safe = max(total_error, 1e-30)

    top = slice(0, rank)
    null = slice(rank, None)
    top_delta = eigvecs[:, top] @ coeff_delta[top] if rank > 0 else np.zeros_like(delta)
    null_delta = (
        eigvecs[:, null] @ coeff_delta[null] if rank < eigvecs.shape[1] else np.zeros_like(delta)
    )
    top_truth = eigvecs[:, top] @ coeff_truth[top] if rank > 0 else np.zeros_like(truth)
    top_fit = eigvecs[:, top] @ coeff_fit[top] if rank > 0 else np.zeros_like(fit)
    null_truth = (
        eigvecs[:, null] @ coeff_truth[null] if rank < eigvecs.shape[1] else np.zeros_like(truth)
    )
    null_fit = (
        eigvecs[:, null] @ coeff_fit[null] if rank < eigvecs.shape[1] else np.zeros_like(fit)
    )

    fim_quadratic = float(np.sum(eigvals * coeff_delta**2))
    top_fim_quadratic = float(np.sum(eigvals[top] * coeff_delta[top] ** 2)) if rank > 0 else 0.0
    null_fim_quadratic = (
        float(np.sum(eigvals[null] * coeff_delta[null] ** 2)) if rank < eigvals.shape[0] else 0.0
    )

    return {
        "raw_corr_all": _pearson(truth, fit),
        "top_corr": _pearson(top_truth, top_fit) if rank > 0 else float("nan"),
        "null_corr": _pearson(null_truth, null_fit) if rank < eigvecs.shape[1] else float("nan"),
        "total_error_norm2": total_error,
        "top_error_fraction": float(np.dot(top_delta, top_delta) / total_error_safe),
        "null_error_fraction": float(np.dot(null_delta, null_delta) / total_error_safe),
        "fim_quadratic_error": fim_quadratic,
        "top_fim_quadratic_error": top_fim_quadratic,
        "null_fim_quadratic_error": null_fim_quadratic,
    }


def _finite_mean(rows: list[dict[str, float]], key: str) -> float:
    vals = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fim", required=True, type=Path)
    p.add_argument("--map", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--band", default="broadband")
    p.add_argument("--observable", default="csd")
    p.add_argument("--delay-scale", type=float, default=1.0)
    p.add_argument("--threshold-frac", type=float, default=1e-4)
    p.add_argument(
        "--abs-threshold",
        type=float,
        default=None,
        help=(
            "Use this absolute eigenvalue threshold instead of "
            "--threshold-frac * max_eigenvalue. Prefer this when comparing "
            "subspace ranks across bands with very different FIM scales."
        ),
    )
    args = p.parse_args(argv)

    fim_report = json.loads(args.fim.read_text())
    map_report = json.loads(args.map.read_text())
    fim_row = _select_fim_row(fim_report, args.band, args.observable, args.delay_scale)
    if "mean_fim_matrix" not in fim_row:
        raise ValueError(
            "selected FIM row has no mean_fim_matrix. Re-run run_fim_sweep.py "
            "with --save-fim-matrices."
        )

    fim = np.asarray(fim_row["mean_fim_matrix"], dtype=np.float64)
    eigvals, eigvecs, rank, threshold = _eigendecompose_identifiable(
        fim,
        args.threshold_frac,
        args.abs_threshold,
    )
    threshold_mode = "absolute" if args.abs_threshold is not None else "relative"

    rows: list[dict[str, float]] = []
    for idx, sample in enumerate(map_report.get("samples", [])):
        try:
            truth = np.asarray(sample["truth"]["raw_vector"], dtype=np.float64)
            fit = np.asarray(sample["fit"]["raw_vector"], dtype=np.float64)
        except KeyError as exc:
            raise ValueError(
                "MAP report does not contain raw truth/fit vectors. Re-run "
                "run_map_baseline.py after the raw-vector output update."
            ) from exc
        row = {"sample_index": float(idx)}
        row.update(_projection_metrics(truth, fit, eigvals, eigvecs, rank))
        rows.append(row)

    summary = {
        "fim_path": str(args.fim),
        "map_path": str(args.map),
        "target": "global_single_matrix_g_ff_g_fb_raw",
        "band": args.band,
        "observable": args.observable,
        "delay_scale": args.delay_scale,
        "threshold_frac": args.threshold_frac,
        "abs_threshold": args.abs_threshold,
        "threshold_mode": threshold_mode,
        "eigen_threshold": threshold,
        "rank": rank,
        "n_params": int(fim.shape[0]),
        "identified_fraction": rank / max(int(fim.shape[0]), 1),
        "means": {
            "raw_corr_all": _finite_mean(rows, "raw_corr_all"),
            "top_corr": _finite_mean(rows, "top_corr"),
            "null_corr": _finite_mean(rows, "null_corr"),
            "top_error_fraction": _finite_mean(rows, "top_error_fraction"),
            "null_error_fraction": _finite_mean(rows, "null_error_fraction"),
            "fim_quadratic_error": _finite_mean(rows, "fim_quadratic_error"),
            "top_fim_quadratic_error": _finite_mean(rows, "top_fim_quadratic_error"),
            "null_fim_quadratic_error": _finite_mean(rows, "null_fim_quadratic_error"),
        },
        "samples": rows,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    md_path = args.output.with_suffix(".md")
    md_path.write_text(
        "# Identifiable-Subspace Projection\n\n"
        f"Target: `{summary['target']}`\n\n"
        f"Band: `{args.band}`; observable: `{args.observable}`; "
        f"delay scale: `{args.delay_scale}`\n\n"
        f"Rank: {rank}/{int(fim.shape[0])} at {threshold_mode} "
        f"threshold {threshold:.3e}\n\n"
        "| Metric | Mean |\n"
        "|---|---:|\n"
        f"| raw corr all | {summary['means']['raw_corr_all']:+.4f} |\n"
        f"| identifiable-subspace corr | {summary['means']['top_corr']:+.4f} |\n"
        f"| null-subspace corr | {summary['means']['null_corr']:+.4f} |\n"
        f"| identifiable error fraction | {summary['means']['top_error_fraction']:.4f} |\n"
        f"| null error fraction | {summary['means']['null_error_fraction']:.4f} |\n"
    )
    print(f"wrote {args.output}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
