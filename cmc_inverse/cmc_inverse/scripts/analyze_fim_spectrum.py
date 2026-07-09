"""Eigenspectrum and top-eigenvector analysis of saved edgewise FIM matrices.

Consumes the JSON outputs of run_fim_sweep with --save-fim-matrices and produces:

    <output_dir>/fim_spectrum_analysis.md     summary metrics + decision-grade table
    <output_dir>/fim_spectrum_overlay.png     log-eigenvalue spectra
    <output_dir>/top_eigenvectors_broadband.png   top-K eigenvectors as edge maps
    <output_dir>/top_eigenvectors_multiband.png   same, for summed multi-band FIM

The 128-dim parameter vector is [g_ff_flat | g_fb_flat] with g_*_mat[tgt, src] flattened row-major,
so 'row basis' = per-target-region structure (constant in src for each tgt).

Usage:
    python -m cmc_inverse.scripts.analyze_fim_spectrum \
        --broadband reports/edgewise/fim_spectrum/edgewise_broadband_csd_n1.json \
        --perband  reports/edgewise/fim_spectrum/edgewise_perband_csd_n1.json \
        --output-dir reports/edgewise/fim_spectrum
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cmc_inverse.training.simulate import sample_anatomy
from cmc_inverse.utils.config import load_config, make_simulation_config


def _load_fim_report(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _load_fim_results(path: Path) -> list[dict]:
    return _load_fim_report(path)["results"]


def _symmetric_eigh(fim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecompose a symmetric FIM and return descending eigenpairs."""
    sym = 0.5 * (fim + fim.T)
    vals, vecs = np.linalg.eigh(sym)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def _effective_rank(eigvals: np.ndarray, tol: float) -> int:
    if eigvals.size == 0 or eigvals[0] <= 0:
        return 0
    return int(np.sum(eigvals > tol * eigvals[0]))


def _block_row_col_energies(v: np.ndarray, r: int) -> tuple[float, float, float]:
    """Energy fractions of a 128-dim eigenvector in (row, column, row+column) subspaces.

    Combines the g_ff and g_fb blocks; returns fractions of ||v||^2.
    """
    total = float(np.dot(v, v))
    if total <= 0:
        return 0.0, 0.0, 0.0
    row_e = 0.0
    col_e = 0.0
    rc_e = 0.0
    for offset in (0, r * r):
        block = v[offset : offset + r * r].reshape(r, r)
        row_mean = block.mean(axis=1, keepdims=True)  # constant in src
        col_mean = block.mean(axis=0, keepdims=True)  # constant in tgt
        grand = block.mean()
        # Pure row projection: replace each entry by its row-mean.
        row_e += float(np.sum((row_mean * np.ones_like(block)) ** 2))
        # Pure column projection.
        col_e += float(np.sum((col_mean * np.ones_like(block)) ** 2))
        # Additive row+col: μ + α_i + β_j  (ANOVA fitted values).
        fitted = row_mean + col_mean - grand
        rc_e += float(np.sum(fitted ** 2))
    return row_e / total, col_e / total, rc_e / total


def _energy_weighted_alignment(
    eigvals: np.ndarray, eigvecs: np.ndarray, r: int, k: int
) -> dict[str, float]:
    """Compute eigenvalue-weighted dense row/column alignment over top-k modes."""
    top_vals = eigvals[:k]
    top_mass = float(top_vals.sum())
    if top_mass <= 0:
        return {"row": 0.0, "col": 0.0, "row_plus_col": 0.0}
    row_acc = 0.0
    col_acc = 0.0
    rc_acc = 0.0
    for i in range(k):
        rf, cf, rcf = _block_row_col_energies(eigvecs[:, i], r)
        row_acc += top_vals[i] * rf
        col_acc += top_vals[i] * cf
        rc_acc += top_vals[i] * rcf
    return {
        "row": row_acc / top_mass,
        "col": col_acc / top_mass,
        "row_plus_col": rc_acc / top_mass,
    }


def _orthonormal_columns(mat: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis for the span of the columns in mat."""
    if mat.size == 0:
        return mat
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s > 1e-10
    return u[:, keep]


def _make_structured_basis(r: int, weights: np.ndarray, mode: str) -> np.ndarray:
    """Build row/column/additive bases over both FF and FB blocks.

    Args:
        r: Number of regions.
        weights: [R, R] basis weights. Use binary SC support for raw-space
            support-restricted bases, or SC values for complete-coupling-style
            weighted bases.
        mode: "row", "col", or "row_plus_col".

    Returns:
        Q: [2*R*R, d] orthonormal basis matrix.
    """
    if weights.shape != (r, r):
        raise ValueError(f"weights shape {weights.shape} does not match ({r}, {r})")
    if mode not in {"row", "col", "row_plus_col"}:
        raise ValueError(f"unknown basis mode {mode!r}")

    cols: list[np.ndarray] = []
    for offset in (0, r * r):
        if mode in {"row", "row_plus_col"}:
            for tgt in range(r):
                block = np.zeros((r, r), dtype=np.float64)
                block[tgt, :] = weights[tgt, :]
                if np.any(block):
                    v = np.zeros(2 * r * r, dtype=np.float64)
                    v[offset : offset + r * r] = block.reshape(-1)
                    cols.append(v)
        if mode in {"col", "row_plus_col"}:
            for src in range(r):
                block = np.zeros((r, r), dtype=np.float64)
                block[:, src] = weights[:, src]
                if np.any(block):
                    v = np.zeros(2 * r * r, dtype=np.float64)
                    v[offset : offset + r * r] = block.reshape(-1)
                    cols.append(v)

    if not cols:
        return np.zeros((2 * r * r, 0), dtype=np.float64)
    return _orthonormal_columns(np.stack(cols, axis=1))


def _basis_energy_fraction(v: np.ndarray, q: np.ndarray) -> float:
    total = float(np.dot(v, v))
    if total <= 0.0 or q.shape[1] == 0:
        return 0.0
    proj = q @ (q.T @ v)
    return float(np.dot(proj, proj)) / total


def _energy_weighted_basis_alignment(
    eigvals: np.ndarray, eigvecs: np.ndarray, bases: dict[str, np.ndarray], k: int
) -> dict[str, float]:
    top_vals = eigvals[:k]
    top_mass = float(top_vals.sum())
    if top_mass <= 0.0:
        return {name: 0.0 for name in bases}
    out: dict[str, float] = {}
    for name, q in bases.items():
        acc = 0.0
        for i in range(k):
            acc += float(top_vals[i]) * _basis_energy_fraction(eigvecs[:, i], q)
        out[name] = acc / top_mass
    return out


def _cumulative_energy_fraction(eigvals: np.ndarray, k: int) -> float:
    total = float(eigvals.sum())
    if total <= 0:
        return 0.0
    return float(eigvals[:k].sum()) / total


def _summarize(name: str, fim: np.ndarray, r: int, sc: np.ndarray) -> dict:
    eigvals, eigvecs = _symmetric_eigh(fim)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)  # tiny negatives are numerical noise
    support = (sc > 0.0).astype(np.float64)
    support_bases = {
        "row": _make_structured_basis(r, support, "row"),
        "col": _make_structured_basis(r, support, "col"),
        "row_plus_col": _make_structured_basis(r, support, "row_plus_col"),
    }
    sc_weighted_bases = {
        "row": _make_structured_basis(r, sc, "row"),
        "col": _make_structured_basis(r, sc, "col"),
        "row_plus_col": _make_structured_basis(r, sc, "row_plus_col"),
    }
    summary = {
        "name": name,
        "n_params": int(fim.shape[0]),
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "rank_1e-3": _effective_rank(eigvals, 1e-3),
        "rank_1e-6": _effective_rank(eigvals, 1e-6),
        "rank_1e-10": _effective_rank(eigvals, 1e-10),
        "top8_energy": _cumulative_energy_fraction(eigvals, 8),
        "top16_energy": _cumulative_energy_fraction(eigvals, 16),
        "top32_energy": _cumulative_energy_fraction(eigvals, 32),
        "align_top8": _energy_weighted_alignment(eigvals, eigvecs, r, 8),
        "align_top16": _energy_weighted_alignment(eigvals, eigvecs, r, 16),
        "support_align_top8": _energy_weighted_basis_alignment(
            eigvals, eigvecs, support_bases, 8
        ),
        "support_align_top16": _energy_weighted_basis_alignment(
            eigvals, eigvecs, support_bases, 16
        ),
        "sc_weighted_align_top8": _energy_weighted_basis_alignment(
            eigvals, eigvecs, sc_weighted_bases, 8
        ),
        "sc_weighted_align_top16": _energy_weighted_basis_alignment(
            eigvals, eigvecs, sc_weighted_bases, 16
        ),
    }
    return summary


def _sc_from_fim_report(report_path: Path, r: int) -> np.ndarray:
    """Reconstruct the first FIM sample's SC from the report config and fixed seed.

    run_fim_sweep uses np.random.default_rng(0) before simulate_batch. The first
    sample's anatomy is therefore reproducible by calling sample_anatomy once.
    We only need SC, so this avoids running the full simulator.
    """
    report = _load_fim_report(report_path)
    cfg_path = Path(str(report["config_path"]))
    if not cfg_path.exists():
        alt = report_path.parent / cfg_path
        if alt.exists():
            cfg_path = alt
    cfg = load_config(cfg_path)
    sim_cfg = make_simulation_config(cfg)
    if int(sim_cfg.n_regions) != r:
        raise ValueError(f"config n_regions={sim_cfg.n_regions} does not match FIM R={r}")
    rng = np.random.default_rng(0)
    return sample_anatomy(sim_cfg, rng).sc.astype(np.float64)


def _plot_spectrum_overlay(summaries: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s in summaries:
        ev = s["eigvals"]
        ev = np.where(ev > 0, ev, np.nan)
        ax.semilogy(np.arange(1, ev.size + 1), ev, marker="o", markersize=3, label=s["name"])
    ax.set_xlabel("eigenvalue index (descending)")
    ax.set_ylabel("eigenvalue (log scale)")
    ax.set_title("FIM eigenvalue spectra on [g_ff | g_fb] (128 params)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_top_eigenvectors(summary: dict, r: int, k: int, out_path: Path) -> None:
    eigvecs = summary["eigvecs"]
    eigvals = summary["eigvals"]
    fig, axes = plt.subplots(k, 2, figsize=(5.5, 1.6 * k + 0.4))
    if k == 1:
        axes = axes[None, :]
    for i in range(k):
        v = eigvecs[:, i]
        v_ff = v[: r * r].reshape(r, r)
        v_fb = v[r * r :].reshape(r, r)
        vmax = float(np.max(np.abs(v)))
        vmin = -vmax
        for j, (block, blabel) in enumerate(((v_ff, "g_ff"), (v_fb, "g_fb"))):
            ax = axes[i, j]
            im = ax.imshow(block, cmap="RdBu_r", vmin=vmin, vmax=vmax)
            if i == 0:
                ax.set_title(blabel)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"k={i+1}\nλ={eigvals[i]:.2e}", fontsize=8)
        fig.colorbar(im, ax=axes[i].tolist(), fraction=0.03)
    fig.suptitle(f"Top-{k} FIM eigenvectors — {summary['name']} (rows=tgt, cols=src)", y=1.0)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _format_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _write_markdown(summaries: list[dict], out_path: Path) -> None:
    lines = []
    lines.append("# FIM Spectrum Analysis on Edgewise FF/FB Parameters\n")
    lines.append(
        "Parameter vector is `[g_ff_flat | g_fb_flat]` with `g_*_mat[tgt, src]` flattened "
        "row-major. The **row basis** is per-target-region structure. Dense-row alignment "
        "treats every matrix entry as available; SC-support alignment restricts the basis "
        "to nonzero SC edges, which is the relevant raw-parameter tangent space because "
        "`g_complete = softplus(raw) * SC`.\n"
    )

    lines.append("## Effective rank and energy concentration\n")
    lines.append(
        "| FIM | n_params | rank σ>1e-3·σ₁ | rank σ>1e-6·σ₁ | "
        "rank σ>1e-10·σ₁ | top-8 energy | top-16 energy | top-32 energy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        lines.append(
            f"| {s['name']} | {s['n_params']} | {s['rank_1e-3']} | {s['rank_1e-6']} | "
            f"{s['rank_1e-10']} | {_format_pct(s['top8_energy'])} | "
            f"{_format_pct(s['top16_energy'])} | {_format_pct(s['top32_energy'])} |"
        )
    lines.append("")

    lines.append("## Dense row/column alignment\n")
    lines.append(
        "This table projects onto full dense rows and columns. It is useful as a conservative "
        "diagnostic but underestimates alignment when SC is sparse because absent-edge raw "
        "coordinates are FIM-null.\n"
    )
    lines.append("| FIM | top-k | row energy | column energy | row+column energy |")
    lines.append("|---|---:|---:|---:|---:|")
    for s in summaries:
        for k_label, key in (("8", "align_top8"), ("16", "align_top16")):
            a = s[key]
            lines.append(
                f"| {s['name']} | {k_label} | {_format_pct(a['row'])} | "
                f"{_format_pct(a['col'])} | {_format_pct(a['row_plus_col'])} |"
            )
    lines.append("")

    lines.append("## SC-support-restricted alignment\n")
    lines.append(
        "This is the decision-grade raw-space metric for `g_complete = softplus(raw) * SC`. "
        "Row energy here measures how much of the identifiable eigenspace can be represented "
        "by `raw_g[tgt, src] = a[tgt]` on the nonzero SC support.\n"
    )
    lines.append("| FIM | top-k | row energy | column energy | row+column energy |")
    lines.append("|---|---:|---:|---:|---:|")
    for s in summaries:
        for k_label, key in (("8", "support_align_top8"), ("16", "support_align_top16")):
            a = s[key]
            lines.append(
                f"| {s['name']} | {k_label} | {_format_pct(a['row'])} | "
                f"{_format_pct(a['col'])} | {_format_pct(a['row_plus_col'])} |"
            )
    lines.append("")

    lines.append("## SC-weighted alignment\n")
    lines.append(
        "This projects onto row/column bases weighted by SC magnitude. It corresponds more "
        "closely to complete-coupling-space structure than raw-parameter-space structure.\n"
    )
    lines.append("| FIM | top-k | row energy | column energy | row+column energy |")
    lines.append("|---|---:|---:|---:|---:|")
    for s in summaries:
        for k_label, key in (
            ("8", "sc_weighted_align_top8"),
            ("16", "sc_weighted_align_top16"),
        ):
            a = s[key]
            lines.append(
                f"| {s['name']} | {k_label} | {_format_pct(a['row'])} | "
                f"{_format_pct(a['col'])} | {_format_pct(a['row_plus_col'])} |"
            )
    lines.append("")

    lines.append("## Decision rule\n")
    lines.append(
        "Use the SC-support-restricted table for the next MAP target:\n\n"
        "- If support-restricted row energy in top-8 is high (around 75% or higher) on both FIMs, "
        "parameterize as **per-target-region**:\n"
        "  `g_ff[tgt, src] = SC[tgt, src] * softplus(a_ff[tgt])` "
        "(and similarly for g_fb), 2R = 16 params.\n"
        "- If support-restricted row+column energy is markedly higher than row alone "
        "(around 10pp lift), add a per-source "
        "component: `softplus(a_ff[tgt] + b_ff[src])`, 4R − 2 = 30 params.\n"
        "- If support-restricted row+column saturates well below top-8 energy, the "
        "recoverable subspace is not "
        "additive; fall back to **low-rank** `softplus(U V^T)` at the rank suggested by the "
        "eigenvalue knee.\n"
    )
    out_path.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--broadband", required=True, type=Path)
    p.add_argument("--perband", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--top-k-plot", type=int, default=8)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    broadband_results = _load_fim_results(args.broadband)
    perband_results = _load_fim_results(args.perband)

    if len(broadband_results) != 1:
        raise ValueError(
            f"expected 1 broadband result, got {len(broadband_results)}: "
            f"{[r.get('band') for r in broadband_results]}"
        )
    broadband_fim = np.asarray(broadband_results[0]["mean_fim_matrix"], dtype=np.float64)
    n_params = broadband_fim.shape[0]
    r = int(round((n_params // 2) ** 0.5))
    if 2 * r * r != n_params:
        raise ValueError(
            f"FIM shape {broadband_fim.shape} not consistent with 2*R*R for integer R"
        )
    sc = _sc_from_fim_report(args.broadband, r)

    perband_fims = [
        np.asarray(res["mean_fim_matrix"], dtype=np.float64) for res in perband_results
    ]
    band_names = [res["band"] for res in perband_results]
    multiband_fim = sum(perband_fims)

    summaries = [
        _summarize("broadband CSD", broadband_fim, r, sc),
        _summarize(f"summed multi-band CSD ({'+'.join(band_names)})", multiband_fim, r, sc),
    ]

    _write_markdown(summaries, args.output_dir / "fim_spectrum_analysis.md")
    _plot_spectrum_overlay(summaries, args.output_dir / "fim_spectrum_overlay.png")
    _plot_top_eigenvectors(
        summaries[0], r, args.top_k_plot, args.output_dir / "top_eigenvectors_broadband.png"
    )
    _plot_top_eigenvectors(
        summaries[1], r, args.top_k_plot, args.output_dir / "top_eigenvectors_multiband.png"
    )

    print(f"wrote {args.output_dir / 'fim_spectrum_analysis.md'}")
    print(f"wrote {args.output_dir / 'fim_spectrum_overlay.png'}")
    print(f"wrote {args.output_dir / 'top_eigenvectors_broadband.png'}")
    print(f"wrote {args.output_dir / 'top_eigenvectors_multiband.png'}")


if __name__ == "__main__":
    main()
