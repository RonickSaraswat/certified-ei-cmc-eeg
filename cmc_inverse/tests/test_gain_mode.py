"""Regression tests for the synthetic-truth gain parameterization.

Under the legacy ``scalar_times_sc`` mode the FF/FB truth equals ``scalar * sc``
on every sample, so raw SC correlates perfectly with truth on nonzero edges.
Under ``edgewise`` mode every nonzero SC edge receives its own independent gain
draw, so raw SC correlation drops sharply. These tests pin both behaviors so
future refactors cannot silently re-introduce the structural-geometry confound.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.training.simulate import (
    SimulationConfig,
    sample_anatomy,
    simulate_one_with_anatomy,
)


def _raw_sc_corr_on_support(sc: np.ndarray, truth: np.ndarray) -> float:
    """Pearson correlation between raw SC and truth, restricted to nonzero edges."""
    mask = sc > 0
    a = sc[mask].astype(np.float64)
    b = truth[mask].astype(np.float64)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _build_sample(gain_mode: str, seed: int):
    cfg = SimulationConfig(
        n_regions=8,
        n_channels=16,
        n_steps=64,
        dt=1.0,
        noise_std=0.05,
        v_cond=10.0,
        gain_mode=gain_mode,
    )
    rng = np.random.default_rng(seed)
    anatomy = sample_anatomy(cfg, rng)
    sample = simulate_one_with_anatomy(cfg, rng, anatomy)
    return anatomy.sc, sample.g_ff.numpy(), sample.g_fb.numpy()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scalar_times_sc_raw_sc_baseline_is_perfectly_correlated(seed: int) -> None:
    """Legacy mode: raw SC must perfectly correlate with the truth on support."""
    sc, g_ff, g_fb = _build_sample("scalar_times_sc", seed=seed)
    c_ff = _raw_sc_corr_on_support(sc, g_ff)
    c_fb = _raw_sc_corr_on_support(sc, g_fb)
    assert c_ff == pytest.approx(1.0, abs=1e-6), (
        f"scalar_times_sc should give raw-SC corr 1.0, got g_ff corr {c_ff}"
    )
    assert c_fb == pytest.approx(1.0, abs=1e-6), (
        f"scalar_times_sc should give raw-SC corr 1.0, got g_fb corr {c_fb}"
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_edgewise_raw_sc_baseline_drops(seed: int) -> None:
    """Edgewise mode: raw SC must NOT perfectly correlate with the truth.

    We allow some residual structural correlation because g_ff_mat is built as
    ``sc * edge_gain_ff``, so the SC magnitude pattern still leaks through.
    What we require is that the correlation is materially below 1.0 — i.e.,
    the metric is no longer trivially saturated by the structural baseline.
    """
    sc, g_ff, g_fb = _build_sample("edgewise", seed=seed)
    c_ff = _raw_sc_corr_on_support(sc, g_ff)
    c_fb = _raw_sc_corr_on_support(sc, g_fb)
    # Under independent per-edge multiplicative gains, raw SC correlates with
    # truth only via the structural magnitude that both share. With a uniform
    # gain range of [0.5, 2.0] the surviving correlation should be well below
    # 0.97 (the slack avoids flakiness on small region counts).
    assert c_ff < 0.97, (
        f"edgewise raw-SC corr g_ff {c_ff} too close to 1.0 — metric still confounded"
    )
    assert c_fb < 0.97, (
        f"edgewise raw-SC corr g_fb {c_fb} too close to 1.0 — metric still confounded"
    )


def test_edgewise_truth_has_per_edge_variance() -> None:
    """Edgewise truth: gain values on the support must have real variance."""
    sc, g_ff, g_fb = _build_sample("edgewise", seed=0)
    mask = sc > 0
    # Divide out structural magnitude to recover the per-edge gain residual.
    sc_support = sc[mask].astype(np.float64)
    gain_ff = g_ff[mask].astype(np.float64) / sc_support
    gain_fb = g_fb[mask].astype(np.float64) / sc_support
    # With g_ff_range = (0.5, 2.0), gain std across edges should be around 0.4-0.5.
    assert gain_ff.std() > 0.1, f"edgewise g_ff per-edge gain std {gain_ff.std()} too low"
    assert gain_fb.std() > 0.02, f"edgewise g_fb per-edge gain std {gain_fb.std()} too low"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_edgewise_per_target_constant_within_rows(seed: int) -> None:
    """Per-target mode: residual gain g/sc must be constant across src for each tgt."""
    sc, g_ff, g_fb = _build_sample("edgewise_per_target", seed=seed)
    mask = sc > 0
    for tgt in range(sc.shape[0]):
        row_mask = mask[tgt]
        if row_mask.sum() < 2:
            continue
        gains_ff = g_ff[tgt, row_mask] / sc[tgt, row_mask]
        gains_fb = g_fb[tgt, row_mask] / sc[tgt, row_mask]
        assert gains_ff.std() < 1e-5, (
            f"per-target g_ff at tgt={tgt} varies across src: std {gains_ff.std()}"
        )
        assert gains_fb.std() < 1e-5, (
            f"per-target g_fb at tgt={tgt} varies across src: std {gains_fb.std()}"
        )


def test_edgewise_per_target_varies_across_rows() -> None:
    """Per-target mode: each target row must draw an independent gain."""
    sc, g_ff, g_fb = _build_sample("edgewise_per_target", seed=0)
    per_target_ff = []
    per_target_fb = []
    for tgt in range(sc.shape[0]):
        row_mask = sc[tgt] > 0
        if row_mask.sum() == 0:
            continue
        per_target_ff.append(float(g_ff[tgt, row_mask][0] / sc[tgt, row_mask][0]))
        per_target_fb.append(float(g_fb[tgt, row_mask][0] / sc[tgt, row_mask][0]))
    assert np.std(per_target_ff) > 0.1, (
        f"per-target g_ff gains have low cross-row std {np.std(per_target_ff)}"
    )
    assert np.std(per_target_fb) > 0.02, (
        f"per-target g_fb gains have low cross-row std {np.std(per_target_fb)}"
    )


def test_unknown_gain_mode_raises() -> None:
    cfg = SimulationConfig(
        n_regions=8, n_channels=16, n_steps=32, dt=1.0, noise_std=0.05,
        v_cond=10.0, gain_mode="bogus",
    )
    rng = np.random.default_rng(0)
    anatomy = sample_anatomy(cfg, rng)
    with pytest.raises(ValueError, match="unknown gain_mode"):
        simulate_one_with_anatomy(cfg, rng, anatomy)
