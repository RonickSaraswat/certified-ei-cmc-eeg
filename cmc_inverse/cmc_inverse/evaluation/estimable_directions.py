"""Name estimable CMC-theta Fisher directions in physical parameter coordinates."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from cmc_inverse.cmc.node_torch import N_PARAMS
from cmc_inverse.evaluation.prior_collapse import (
    confounder_scaled_prior_precision,
    laplace_contrast_diagnostic,
    raw_physical_derivative,
)

PARAM_NAMES: tuple[str, ...] = (
    "tau_e",
    "tau_i",
    "H_e",
    "H_i",
    "g0_I_s_to_E_s",
    "g1_E_g_to_E_s",
    "g2_E_d_to_E_s",
    "g3_E_s_to_I_s",
    "g4_I_g_to_E_g",
    "g5_E_g_to_I_g",
    "g6_E_s_to_E_d",
    "g7_I_d_to_E_d",
    "g8_E_d_to_I_d",
)


def parameter_labels(n_regions: int) -> list[str]:
    """Return flattened ``region.param`` labels for local CMC theta coordinates."""

    if n_regions <= 0:
        raise ValueError(f"n_regions must be positive, got {n_regions}")
    return [
        f"region{region}.{param_name}"
        for region in range(int(n_regions))
        for param_name in PARAM_NAMES
    ]


def global_physical_mean_contrast(theta_raw: np.ndarray, *, param_idx: int) -> np.ndarray:
    """Gradient of a global mean physical parameter in raw theta coordinates.

    Args:
        theta_raw: Raw unconstrained local parameters shaped ``[R, 13]``.
        param_idx: Local CMC parameter index in ``[0, 13)``.

    Returns:
        Raw-coordinate contrast vector shaped ``[R * 13]`` for
        ``mean_r theta_phys[r, param_idx]``.
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if not 0 <= int(param_idx) < N_PARAMS:
        raise ValueError(f"param_idx must be in [0, {N_PARAMS}), got {param_idx}")
    n_regions = int(raw.shape[0])
    deriv = raw_physical_derivative(raw).reshape(-1)
    contrast = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
    for region in range(n_regions):
        flat_idx = region * N_PARAMS + int(param_idx)
        contrast[flat_idx] = deriv[flat_idx] / n_regions
    return contrast


def regional_physical_parameter_contrast(
    theta_raw: np.ndarray,
    *,
    region: int,
    param_idx: int,
) -> np.ndarray:
    """Gradient of one region-level physical parameter in raw theta coordinates."""

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if not 0 <= int(region) < raw.shape[0]:
        raise ValueError(f"region must be in [0, {raw.shape[0]}), got {region}")
    if not 0 <= int(param_idx) < N_PARAMS:
        raise ValueError(f"param_idx must be in [0, {N_PARAMS}), got {param_idx}")
    deriv = raw_physical_derivative(raw).reshape(-1)
    contrast = np.zeros(raw.size, dtype=np.float64)
    flat_idx = int(region) * N_PARAMS + int(param_idx)
    contrast[flat_idx] = deriv[flat_idx]
    return contrast


def physical_delta_from_raw_direction(
    theta_raw: np.ndarray,
    raw_direction: np.ndarray,
) -> np.ndarray:
    """Map a raw-theta perturbation direction into physical parameter units."""

    raw = np.asarray(theta_raw, dtype=np.float64)
    direction = np.asarray(raw_direction, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    expected_shape = (raw.size,)
    if direction.shape != expected_shape:
        raise ValueError(f"raw_direction must have shape {expected_shape}, got {direction.shape}")
    return raw_physical_derivative(raw).reshape(-1) * direction


def top_abs_loadings(
    vector: np.ndarray,
    labels: list[str],
    *,
    top_k: int,
) -> list[dict[str, float | str]]:
    """Return the largest absolute vector components with labels."""

    arr = np.asarray(vector, dtype=np.float64)
    if arr.shape != (len(labels),):
        raise ValueError(f"vector shape {arr.shape} does not match {len(labels)} labels")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    order = np.argsort(np.abs(arr))[::-1][: int(top_k)]
    total_abs = float(np.sum(np.abs(arr)))
    denom = max(total_abs, 1e-300)
    return [
        {
            "label": labels[int(idx)],
            "value": float(arr[int(idx)]),
            "abs_value": float(abs(arr[int(idx)])),
            "abs_fraction": float(abs(arr[int(idx)]) / denom),
        }
        for idx in order
    ]


def parameter_energy_by_name(vector: np.ndarray, n_regions: int) -> dict[str, float]:
    """Aggregate squared loading energy by local CMC parameter name."""

    arr = np.asarray(vector, dtype=np.float64)
    expected_shape = (int(n_regions) * N_PARAMS,)
    if arr.shape != expected_shape:
        raise ValueError(f"vector must have shape {expected_shape}, got {arr.shape}")
    reshaped = arr.reshape(int(n_regions), N_PARAMS)
    energy = np.sum(reshaped * reshaped, axis=0)
    total = max(float(np.sum(energy)), 1e-300)
    return {
        PARAM_NAMES[param_idx]: float(energy[param_idx] / total) for param_idx in range(N_PARAMS)
    }


def physical_template_vectors(n_regions: int) -> dict[str, np.ndarray]:
    """Return interpretable templates in flattened physical-parameter space.

    These templates live in physical perturbation coordinates, not raw theta.
    They are used only to label Fisher eigen-directions after those directions
    have been mapped through the local delta-method Jacobian.
    """

    if n_regions <= 0:
        raise ValueError(f"n_regions must be positive, got {n_regions}")

    def template(entries: Mapping[int, float], *, normalize_by_region: bool = True) -> np.ndarray:
        vec = np.zeros(int(n_regions) * N_PARAMS, dtype=np.float64)
        scale = 1.0 / float(n_regions) if normalize_by_region else 1.0
        for region in range(int(n_regions)):
            for param_idx, weight in entries.items():
                vec[region * N_PARAMS + int(param_idx)] = float(weight) * scale
        return vec

    gain_indices = tuple(range(4, N_PARAMS))
    e_to_e_gain = (5, 6, 10)
    e_to_i_gain = (7, 9, 12)
    i_to_e_gain = (4, 8, 11)
    return {
        "global_tau_e": template({0: 1.0}),
        "global_tau_i": template({1: 1.0}),
        "global_tau_e_plus_tau_i": template({0: 1.0, 1: 1.0}),
        "global_tau_e_minus_tau_i": template({0: 1.0, 1: -1.0}),
        "global_H_e": template({2: 1.0}),
        "global_H_i": template({3: 1.0}),
        "global_H_e_plus_H_i": template({2: 1.0, 3: 1.0}),
        "global_H_e_minus_H_i": template({2: 1.0, 3: -1.0}),
        "global_all_gains": template({idx: 1.0 for idx in gain_indices}),
        "global_E_to_E_gains": template({idx: 1.0 for idx in e_to_e_gain}),
        "global_E_to_I_gains": template({idx: 1.0 for idx in e_to_i_gain}),
        "global_I_to_E_gains": template({idx: 1.0 for idx in i_to_e_gain}),
        "global_E_to_I_minus_I_to_E_gains": template(
            {**{idx: 1.0 for idx in e_to_i_gain}, **{idx: -1.0 for idx in i_to_e_gain}}
        ),
        "global_E_s_input_gain": template({4: 1.0, 5: 1.0, 6: 1.0}),
        "global_E_s_to_I_s_gain": template({7: 1.0}),
        "global_E_s_to_E_d_gain": template({10: 1.0}),
    }


def complete_physical_template_vectors(n_regions: int) -> dict[str, np.ndarray]:
    """Return a fixed, comprehensive physical-template basis.

    The basis is deliberately broad rather than curated: it includes the legacy
    biological templates, every global physical mean, every regional physical
    parameter, and every global pairwise sum/difference. Templates are
    coefficient vectors for scalar physical contrasts and also live in the same
    physical-coordinate vector space used for subspace projection.
    """

    if n_regions <= 0:
        raise ValueError(f"n_regions must be positive, got {n_regions}")

    def template(entries: Mapping[int, float], *, region: int | None = None) -> np.ndarray:
        vec = np.zeros(int(n_regions) * N_PARAMS, dtype=np.float64)
        if region is None:
            scale = 1.0 / float(n_regions)
            for region_idx in range(int(n_regions)):
                for param_idx, weight in entries.items():
                    vec[region_idx * N_PARAMS + int(param_idx)] = float(weight) * scale
        else:
            if not 0 <= int(region) < int(n_regions):
                raise ValueError(f"region must be in [0, {n_regions}), got {region}")
            for param_idx, weight in entries.items():
                vec[int(region) * N_PARAMS + int(param_idx)] = float(weight)
        return vec

    templates = dict(physical_template_vectors(n_regions))
    for param_idx, param_name in enumerate(PARAM_NAMES):
        templates[f"global_physical_mean_{param_name}"] = template({param_idx: 1.0})
        for region in range(int(n_regions)):
            templates[f"region{region}_physical_{param_name}"] = template(
                {param_idx: 1.0},
                region=region,
            )

    for left_idx, left_name in enumerate(PARAM_NAMES):
        for right_idx in range(left_idx + 1, N_PARAMS):
            right_name = PARAM_NAMES[right_idx]
            templates[f"global_pair_{left_name}_plus_{right_name}"] = template(
                {left_idx: 1.0, right_idx: 1.0}
            )
            templates[f"global_pair_{left_name}_minus_{right_name}"] = template(
                {left_idx: 1.0, right_idx: -1.0}
            )
    return templates


def raw_contrast_from_physical_template(
    theta_raw: np.ndarray,
    physical_template: np.ndarray,
) -> np.ndarray:
    """Map physical contrast coefficients into raw-theta gradient coordinates."""

    raw = np.asarray(theta_raw, dtype=np.float64)
    tmpl = np.asarray(physical_template, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if tmpl.shape != (raw.size,):
        raise ValueError(f"physical_template must have shape {(raw.size,)}, got {tmpl.shape}")
    if not np.all(np.isfinite(tmpl)) or float(np.linalg.norm(tmpl)) <= 0.0:
        raise ValueError("physical_template must be finite and non-zero")
    return raw_physical_derivative(raw).reshape(-1) * tmpl


def _validate_template_shapes(
    templates: Mapping[str, np.ndarray],
    expected_shape: tuple[int, ...],
) -> dict[str, np.ndarray]:
    if not templates:
        raise ValueError("templates must be non-empty")
    out: dict[str, np.ndarray] = {}
    for name, template_vec in templates.items():
        tmpl = np.asarray(template_vec, dtype=np.float64)
        if tmpl.shape != expected_shape:
            raise ValueError(
                f"template {name!r} has shape {tmpl.shape}, expected {expected_shape}"
            )
        if not np.all(np.isfinite(tmpl)) or float(np.linalg.norm(tmpl)) <= 0.0:
            raise ValueError(f"template {name!r} must be finite and non-zero")
        out[str(name)] = tmpl
    return out


def _sorted_psd_eigendecomposition(fim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fim_np = np.asarray(fim, dtype=np.float64)
    if fim_np.ndim != 2 or fim_np.shape[0] != fim_np.shape[1]:
        raise ValueError(f"fim must be square, got {fim_np.shape}")
    if not np.all(np.isfinite(fim_np)):
        raise ValueError("fim contains non-finite values")
    fim_sym = 0.5 * (fim_np + fim_np.T)
    eigvals, eigvecs = np.linalg.eigh(fim_sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    eigvecs = eigvecs[:, order]
    return eigvals, eigvecs


def _orthonormal_columns(matrix: np.ndarray, *, rcond: float) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got {mat.shape}")
    if mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, singular_values, _ = np.linalg.svd(mat, full_matrices=False)
    max_sv = float(singular_values[0]) if singular_values.size else 0.0
    if max_sv <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    keep = singular_values > (float(rcond) * max_sv)
    return u[:, keep]


def template_projection_rows(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    *,
    templates: Mapping[str, np.ndarray] | None = None,
    threshold_frac: float,
    rcond: float,
) -> list[dict[str, float | int | str]]:
    """Project physical templates onto the FIM-estimable physical subspace."""

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if threshold_frac < 0.0:
        raise ValueError(f"threshold_frac must be non-negative, got {threshold_frac}")
    if rcond < 0.0:
        raise ValueError(f"rcond must be non-negative, got {rcond}")

    eigvals, eigvecs = _sorted_psd_eigendecomposition(fim)
    if eigvecs.shape[0] != raw.size:
        fim_shape = (eigvecs.shape[0], eigvecs.shape[0])
        raise ValueError(f"fim shape {fim_shape} incompatible with theta shape {raw.shape}")
    template_map = _validate_template_shapes(
        complete_physical_template_vectors(raw.shape[0]) if templates is None else templates,
        (raw.size,),
    )
    max_eig = float(eigvals[0]) if eigvals.size else 0.0
    threshold = max_eig * float(threshold_frac)
    selected = eigvals >= threshold if max_eig > 0.0 else np.zeros_like(eigvals, dtype=bool)
    physical_modes = raw_physical_derivative(raw).reshape(-1, 1) * eigvecs[:, selected]
    basis = _orthonormal_columns(physical_modes, rcond=rcond)
    mode_norms = np.linalg.norm(physical_modes, axis=0)

    rows: list[dict[str, float | int | str]] = []
    for name, tmpl in template_map.items():
        norm = float(np.linalg.norm(tmpl))
        if basis.shape[1] > 0:
            projected = basis @ (basis.T @ tmpl)
            projection_fraction = float((projected @ projected) / (norm * norm))
        else:
            projection_fraction = 0.0
        if physical_modes.shape[1] > 0:
            cosines = [
                abs(float(tmpl @ physical_modes[:, idx]) / (norm * float(mode_norms[idx])))
                for idx in range(physical_modes.shape[1])
                if float(mode_norms[idx]) > 0.0
            ]
            max_abs_cosine = max(cosines) if cosines else 0.0
        else:
            max_abs_cosine = 0.0
        projection_fraction = min(max(projection_fraction, 0.0), 1.0)
        rows.append(
            {
                "template": name,
                "template_norm": norm,
                "projection_fraction": projection_fraction,
                "residual_fraction": 1.0 - projection_fraction,
                "max_abs_cosine": float(max_abs_cosine),
                "n_selected_raw_modes": int(np.count_nonzero(selected)),
                "n_physical_subspace_modes": int(basis.shape[1]),
                "threshold_frac": float(threshold_frac),
                "threshold_eigenvalue": float(threshold),
            }
        )
    return sorted(
        rows,
        key=lambda row: (float(row["projection_fraction"]), float(row["max_abs_cosine"])),
        reverse=True,
    )


def template_projection_sweep_rows(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    *,
    templates: Mapping[str, np.ndarray] | None = None,
    threshold_fracs: Sequence[float],
    rcond: float,
) -> list[dict[str, float | int | str]]:
    """Project templates across a pre-specified FIM-rank threshold grid."""

    threshold_values = [float(value) for value in threshold_fracs]
    if not threshold_values:
        raise ValueError("threshold_fracs must be non-empty")
    if any((not np.isfinite(value)) or value < 0.0 for value in threshold_values):
        raise ValueError("threshold_fracs must be finite and non-negative")

    rows: list[dict[str, float | int | str]] = []
    for threshold_frac in threshold_values:
        rows.extend(
            template_projection_rows(
                fim,
                theta_raw,
                templates=templates,
                threshold_frac=threshold_frac,
                rcond=rcond,
            )
        )
    return rows


def template_scale0_contraction_rows(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    prior_precision_diag: np.ndarray,
    *,
    templates: Mapping[str, np.ndarray] | None = None,
    noise_stds: list[float],
    rcond: float,
) -> list[dict[str, float | str]]:
    """Compute target-only ``scale=0`` Laplace contraction per physical template."""

    raw = np.asarray(theta_raw, dtype=np.float64)
    prior_diag = np.asarray(prior_precision_diag, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if prior_diag.shape != (raw.size,):
        raise ValueError(
            f"prior_precision_diag must have shape {(raw.size,)}, got {prior_diag.shape}"
        )
    if any((not np.isfinite(noise_std)) or noise_std <= 0.0 for noise_std in noise_stds):
        raise ValueError("noise_stds must be finite and positive")
    fim_sym = 0.5 * (np.asarray(fim, dtype=np.float64) + np.asarray(fim, dtype=np.float64).T)
    if fim_sym.shape != (raw.size, raw.size):
        raise ValueError(f"fim shape {fim_sym.shape} incompatible with theta shape {raw.shape}")
    template_map = _validate_template_shapes(
        complete_physical_template_vectors(raw.shape[0]) if templates is None else templates,
        (raw.size,),
    )

    rows: list[dict[str, float | str]] = []
    for name, tmpl in template_map.items():
        contrast = raw_contrast_from_physical_template(raw, tmpl)
        prior_matrix = confounder_scaled_prior_precision(
            prior_diag,
            contrast,
            scale=0.0,
        )
        contrast_norm = float(np.linalg.norm(contrast))
        for noise_std in noise_stds:
            fim_scaled = fim_sym / (float(noise_std) * float(noise_std))
            diag = laplace_contrast_diagnostic(
                fim_scaled,
                prior_matrix,
                contrast,
                rcond=rcond,
            )
            rows.append(
                {
                    "template": name,
                    "contrast": name,
                    "contrast_kind": "complete_physical_template_scale0",
                    "noise_std": float(noise_std),
                    "confounder_prior_scale": 0.0,
                    "direct_info": float(contrast @ (fim_scaled @ contrast)),
                    "normalized_direct_info": float(
                        (contrast @ (fim_scaled @ contrast))
                        / max(contrast_norm * contrast_norm, 1e-300)
                    ),
                    "pinv_trap_variance": float(diag.pinv_trap_variance),
                    "posterior_variance": float(diag.posterior_variance),
                    "prior_variance": float(diag.prior_variance),
                    "contraction_ratio": float(diag.contraction_ratio),
                    "prior_sd_delta": float(np.sqrt(max(diag.prior_variance, 0.0))),
                    "posterior_sd_delta": float(np.sqrt(max(diag.posterior_variance, 0.0))),
                }
            )
    return rows


def eigenmode_aligned_template_scale0_contraction_rows(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    prior_precision_diag: np.ndarray,
    *,
    noise_stds: list[float],
    n_modes: int,
    rcond: float,
) -> list[dict[str, float | int | str]]:
    """Construct named physical templates aligned to leading raw FIM eigenmodes.

    This is a deliberately artificial positive-control basis. Each returned
    template lives in physical parameter coordinates, but its delta-method raw
    contrast is aligned with one leading Fisher eigenvector. It therefore tests
    whether the target-only machinery can contract a named template when that
    template is intentionally placed inside the data-supported subspace.
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    prior_diag = np.asarray(prior_precision_diag, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if prior_diag.shape != (raw.size,):
        raise ValueError(
            f"prior_precision_diag must have shape {(raw.size,)}, got {prior_diag.shape}"
        )
    if n_modes <= 0:
        raise ValueError(f"n_modes must be positive, got {n_modes}")
    if rcond < 0.0:
        raise ValueError(f"rcond must be non-negative, got {rcond}")
    if any((not np.isfinite(noise_std)) or noise_std <= 0.0 for noise_std in noise_stds):
        raise ValueError("noise_stds must be finite and positive")

    fim_sym = 0.5 * (np.asarray(fim, dtype=np.float64) + np.asarray(fim, dtype=np.float64).T)
    if fim_sym.shape != (raw.size, raw.size):
        raise ValueError(f"fim shape {fim_sym.shape} incompatible with theta shape {raw.shape}")

    eigvals, eigvecs = _sorted_psd_eigendecomposition(fim_sym)
    deriv = raw_physical_derivative(raw).reshape(-1)
    if deriv.shape != (raw.size,):
        raise ValueError(f"raw physical derivative has wrong shape {deriv.shape}")
    if not np.all(np.isfinite(deriv)) or np.any(np.abs(deriv) <= 1e-300):
        raise ValueError("raw physical derivative must be finite and non-zero")

    rows: list[dict[str, float | int | str]] = []
    for mode_idx in range(min(int(n_modes), eigvals.size)):
        raw_direction = eigvecs[:, mode_idx].astype(np.float64, copy=False)
        physical_template = raw_direction / deriv
        template_norm = float(np.linalg.norm(physical_template))
        if not np.isfinite(template_norm) or template_norm <= 0.0:
            raise ValueError("constructed eigenmode-aligned template is invalid")
        physical_template = physical_template / template_norm
        contrast = raw_contrast_from_physical_template(raw, physical_template)
        contrast_norm = float(np.linalg.norm(contrast))
        raw_direction_norm = float(np.linalg.norm(raw_direction))
        alignment_abs_cosine = abs(
            float(contrast @ raw_direction)
            / max(contrast_norm * raw_direction_norm, 1e-300)
        )
        prior_matrix = confounder_scaled_prior_precision(
            prior_diag,
            contrast,
            scale=0.0,
        )
        template_name = f"eigenmode_aligned_template_{mode_idx}"
        for noise_std in noise_stds:
            fim_scaled = fim_sym / (float(noise_std) * float(noise_std))
            diag = laplace_contrast_diagnostic(
                fim_scaled,
                prior_matrix,
                contrast,
                rcond=rcond,
            )
            rows.append(
                {
                    "template": template_name,
                    "contrast": template_name,
                    "contrast_kind": "eigenmode_aligned_physical_template_scale0",
                    "aligned_mode_rank": mode_idx + 1,
                    "noise_std": float(noise_std),
                    "eigenvalue_unscaled": float(eigvals[mode_idx]),
                    "raw_alignment_abs_cosine": float(alignment_abs_cosine),
                    "confounder_prior_scale": 0.0,
                    "direct_info": float(contrast @ (fim_scaled @ contrast)),
                    "normalized_direct_info": float(
                        (contrast @ (fim_scaled @ contrast))
                        / max(contrast_norm * contrast_norm, 1e-300)
                    ),
                    "pinv_trap_variance": float(diag.pinv_trap_variance),
                    "posterior_variance": float(diag.posterior_variance),
                    "prior_variance": float(diag.prior_variance),
                    "contraction_ratio": float(diag.contraction_ratio),
                    "prior_sd_delta": float(np.sqrt(max(diag.prior_variance, 0.0))),
                    "posterior_sd_delta": float(np.sqrt(max(diag.posterior_variance, 0.0))),
                }
            )
    return rows


def structural_curvature_rows(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    *,
    templates: Mapping[str, np.ndarray] | None = None,
    noise_stds: list[float],
    relative_tol: float = 1e-10,
    absolute_tol: float = 1e-12,
    structural_ratio_tol: float = 1e-8,
    practical_ratio_tol: float = 1e-4,
    range_residual_tol: float = 1e-8,
    rcond: float = 1e-8,
) -> list[dict[str, float | str | bool]]:
    """Report direct sensitivity and marginal-after-nuisance identifiability.

    Direct curvature ``c^T F c`` answers whether a contrast is locally
    sensitive when all nuisance parameters are fixed. The structural classifier
    instead uses the marginal precision of the unit contrast after nuisance
    directions are left free. A contrast with large direct curvature but a
    non-negligible component outside the numerical range of ``F`` is therefore
    treated as structurally confounded rather than data-curved.
    """

    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if relative_tol < 0.0 or absolute_tol < 0.0:
        raise ValueError("relative_tol and absolute_tol must be non-negative")
    if structural_ratio_tol < 0.0 or practical_ratio_tol < 0.0:
        raise ValueError("structural_ratio_tol and practical_ratio_tol must be non-negative")
    if practical_ratio_tol < structural_ratio_tol:
        raise ValueError("practical_ratio_tol must be >= structural_ratio_tol")
    if range_residual_tol < 0.0 or rcond < 0.0:
        raise ValueError("range_residual_tol and rcond must be non-negative")
    if any((not np.isfinite(noise_std)) or noise_std <= 0.0 for noise_std in noise_stds):
        raise ValueError("noise_stds must be finite and positive")
    eigvals, eigvecs = _sorted_psd_eigendecomposition(fim)
    max_eig = float(eigvals[0]) if eigvals.size else 0.0
    fim_sym = 0.5 * (np.asarray(fim, dtype=np.float64) + np.asarray(fim, dtype=np.float64).T)
    if fim_sym.shape != (raw.size, raw.size):
        raise ValueError(f"fim shape {fim_sym.shape} incompatible with theta shape {raw.shape}")
    template_map = _validate_template_shapes(
        complete_physical_template_vectors(raw.shape[0]) if templates is None else templates,
        (raw.size,),
    )
    direct_curvature_tol = max(float(absolute_tol), float(relative_tol) * max(max_eig, 0.0))
    rank_threshold = float(rcond) * max(max_eig, 0.0)
    keep = eigvals > rank_threshold if max_eig > 0.0 else np.zeros_like(eigvals, dtype=bool)
    range_basis = eigvecs[:, keep]
    kept_eigvals = eigvals[keep]

    rows: list[dict[str, float | str | bool]] = []
    for name, tmpl in template_map.items():
        contrast = raw_contrast_from_physical_template(raw, tmpl)
        contrast_norm = float(np.linalg.norm(contrast))
        contrast_norm_sq = max(contrast_norm * contrast_norm, 1e-300)
        unit_contrast = contrast / max(contrast_norm, 1e-300)
        direct_curvature = max(float(contrast @ (fim_sym @ contrast)), 0.0)
        normalized = direct_curvature / contrast_norm_sq
        relative_curvature = normalized / max(max_eig, 1e-300)
        if range_basis.shape[1] > 0:
            range_coefficients = range_basis.T @ unit_contrast
            range_projection = range_basis @ range_coefficients
            range_residual = unit_contrast - range_projection
            range_residual_fraction = min(
                max(float(range_residual @ range_residual), 0.0),
                1.0,
            )
            pinv_trap_variance_unit = float(
                np.sum((range_coefficients * range_coefficients) / kept_eigvals)
            )
        else:
            range_residual_fraction = 1.0
            pinv_trap_variance_unit = 0.0

        is_direct_null = normalized <= direct_curvature_tol
        is_in_fim_range = range_residual_fraction <= float(range_residual_tol)
        if is_direct_null or not is_in_fim_range or pinv_trap_variance_unit <= 0.0:
            marginal_precision = 0.0
        else:
            marginal_precision = 1.0 / pinv_trap_variance_unit
        conditional_over_direct = (
            marginal_precision / normalized if normalized > direct_curvature_tol else 0.0
        )

        if is_direct_null or (not is_in_fim_range):
            classification = "structural_null"
        elif conditional_over_direct <= float(structural_ratio_tol):
            classification = "structural_null"
        elif conditional_over_direct <= float(practical_ratio_tol):
            classification = "practical_weak_curvature"
        else:
            classification = "data_curved"
        is_structural_null = classification == "structural_null"
        for noise_std in noise_stds:
            noise_variance = float(noise_std) * float(noise_std)
            rows.append(
                {
                    "template": name,
                    "contrast": name,
                    "noise_std": float(noise_std),
                    "contrast_kind": "complete_physical_template_structural_curvature",
                    "direct_curvature_unscaled": direct_curvature,
                    "normalized_curvature_unscaled": normalized,
                    "relative_curvature_unscaled": relative_curvature,
                    "scaled_normalized_curvature": normalized / noise_variance,
                    "pinv_trap_variance_unit_unscaled": pinv_trap_variance_unit,
                    "marginal_precision_unscaled": marginal_precision,
                    "scaled_marginal_precision": marginal_precision / noise_variance,
                    "conditional_over_direct": conditional_over_direct,
                    "range_residual_fraction": range_residual_fraction,
                    "range_residual_tolerance": float(range_residual_tol),
                    "max_fim_eigenvalue_unscaled": max_eig,
                    "fim_rank_threshold": rank_threshold,
                    "direct_curvature_tolerance": direct_curvature_tol,
                    "structural_ratio_tolerance": float(structural_ratio_tol),
                    "practical_ratio_tolerance": float(practical_ratio_tol),
                    "is_direct_null_candidate": bool(is_direct_null),
                    "is_in_fim_range": bool(is_in_fim_range),
                    "is_structural_null_candidate": bool(is_structural_null),
                    "classification": classification,
                }
            )
    return rows


def project_direction_onto_templates(
    physical_direction: np.ndarray,
    templates: Mapping[str, np.ndarray],
) -> list[dict[str, float | str]]:
    """Compute cosine alignment of a physical direction with templates."""

    direction = np.asarray(physical_direction, dtype=np.float64)
    direction_norm = float(np.linalg.norm(direction))
    if direction.ndim != 1 or direction_norm <= 0.0:
        raise ValueError("physical_direction must be a non-zero 1-D vector")

    rows: list[dict[str, float | str]] = []
    for name, template_vec in templates.items():
        tmpl = np.asarray(template_vec, dtype=np.float64)
        if tmpl.shape != direction.shape:
            raise ValueError(
                f"template {name!r} has shape {tmpl.shape}, expected {direction.shape}"
            )
        tmpl_norm = float(np.linalg.norm(tmpl))
        if tmpl_norm <= 0.0:
            raise ValueError(f"template {name!r} must be non-zero")
        cosine = float(direction @ tmpl / (direction_norm * tmpl_norm))
        rows.append(
            {
                "template": name,
                "cosine": cosine,
                "abs_cosine": abs(cosine),
            }
        )
    return sorted(rows, key=lambda row: float(row["abs_cosine"]), reverse=True)


def eigenmode_target_only_diagnostics(
    fim: np.ndarray,
    prior_precision_diag: np.ndarray,
    *,
    noise_stds: list[float],
    n_modes: int,
    rcond: float,
) -> list[dict[str, float | int]]:
    """Run target-only prior-collapse diagnostics on leading FIM eigenvectors."""

    fim_np = np.asarray(fim, dtype=np.float64)
    prior_diag = np.asarray(prior_precision_diag, dtype=np.float64)
    if fim_np.ndim != 2 or fim_np.shape[0] != fim_np.shape[1]:
        raise ValueError(f"fim must be square, got {fim_np.shape}")
    if prior_diag.shape != (fim_np.shape[0],):
        raise ValueError(
            f"prior_precision_diag must have shape {(fim_np.shape[0],)}, got {prior_diag.shape}"
        )
    if n_modes <= 0:
        raise ValueError(f"n_modes must be positive, got {n_modes}")
    if any((not np.isfinite(noise_std)) or noise_std <= 0.0 for noise_std in noise_stds):
        raise ValueError("noise_stds must be finite and positive")

    fim_sym = 0.5 * (fim_np + fim_np.T)
    eigvals, eigvecs = np.linalg.eigh(fim_sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    eigvecs = eigvecs[:, order]
    rows: list[dict[str, float | int]] = []
    for mode_idx in range(min(int(n_modes), eigvals.size)):
        contrast = eigvecs[:, mode_idx].astype(np.float64, copy=False)
        prior_matrix = confounder_scaled_prior_precision(
            prior_diag,
            contrast,
            scale=0.0,
        )
        for noise_std in noise_stds:
            fim_scaled = fim_sym / (float(noise_std) * float(noise_std))
            diag = laplace_contrast_diagnostic(
                fim_scaled,
                prior_matrix,
                contrast,
                rcond=rcond,
            )
            rows.append(
                {
                    "mode_rank": mode_idx + 1,
                    "noise_std": float(noise_std),
                    "eigenvalue_unscaled": float(eigvals[mode_idx]),
                    "direct_info": float(contrast @ (fim_scaled @ contrast)),
                    "pinv_trap_variance": float(diag.pinv_trap_variance),
                    "posterior_variance": float(diag.posterior_variance),
                    "prior_variance": float(diag.prior_variance),
                    "contraction_ratio": float(diag.contraction_ratio),
                }
            )
    return rows


def summarize_eigen_directions(
    fim: np.ndarray,
    theta_raw: np.ndarray,
    *,
    n_directions: int,
    top_k: int,
    threshold_frac: float,
) -> list[dict[str, Any]]:
    """Summarize leading FIM eigenvectors in raw and physical coordinates."""

    fim_np = np.asarray(fim, dtype=np.float64)
    raw = np.asarray(theta_raw, dtype=np.float64)
    if fim_np.ndim != 2 or fim_np.shape[0] != fim_np.shape[1]:
        raise ValueError(f"fim must be square, got {fim_np.shape}")
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if fim_np.shape != (raw.size, raw.size):
        raise ValueError(f"fim shape {fim_np.shape} incompatible with theta shape {raw.shape}")
    if n_directions <= 0:
        raise ValueError(f"n_directions must be positive, got {n_directions}")
    if threshold_frac < 0.0:
        raise ValueError(f"threshold_frac must be non-negative, got {threshold_frac}")

    fim_sym = 0.5 * (fim_np + fim_np.T)
    eigvals, eigvecs = np.linalg.eigh(fim_sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    eigvecs = eigvecs[:, order]
    max_eig = float(eigvals[0]) if eigvals.size else 0.0
    threshold = max_eig * float(threshold_frac)
    labels = parameter_labels(raw.shape[0])
    templates = physical_template_vectors(raw.shape[0])

    out: list[dict[str, Any]] = []
    for idx in range(min(int(n_directions), eigvals.size)):
        raw_direction = eigvecs[:, idx].astype(np.float64, copy=False)
        physical_direction = physical_delta_from_raw_direction(raw, raw_direction)
        out.append(
            {
                "rank": idx + 1,
                "eigenvalue": float(eigvals[idx]),
                "relative_eigenvalue": float(eigvals[idx] / max(max_eig, 1e-300)),
                "above_threshold": bool(eigvals[idx] >= threshold),
                "top_raw_loadings": top_abs_loadings(
                    raw_direction,
                    labels,
                    top_k=top_k,
                ),
                "top_physical_loadings": top_abs_loadings(
                    physical_direction,
                    labels,
                    top_k=top_k,
                ),
                "top_template_alignments": project_direction_onto_templates(
                    physical_direction,
                    templates,
                )[:top_k],
                "parameter_energy_raw": parameter_energy_by_name(
                    raw_direction,
                    raw.shape[0],
                ),
                "parameter_energy_physical": parameter_energy_by_name(
                    physical_direction,
                    raw.shape[0],
                ),
            }
        )
    return out


def noise_contraction_monotonicity(
    summary_rows: Iterable[Mapping[str, Any]],
    *,
    tolerance: float = 1e-8,
) -> list[dict[str, Any]]:
    """Check whether contraction ratios move toward 1 as noise increases."""

    grouped: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(str(row["contrast"]), float(row["confounder_prior_scale"]))].append(row)

    checks: list[dict[str, Any]] = []
    for (contrast, prior_scale), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda row: float(row["noise_std"]))
        ratios = [float(row["contraction_ratio_median"]) for row in ordered]
        noises = [float(row["noise_std"]) for row in ordered]
        diffs = np.diff(np.asarray(ratios, dtype=np.float64))
        is_non_decreasing = bool(np.all(diffs >= -float(tolerance)))
        checks.append(
            {
                "contrast": contrast,
                "confounder_prior_scale": prior_scale,
                "noise_stds": noises,
                "contraction_ratios": ratios,
                "is_non_decreasing": is_non_decreasing,
                "min_step": float(np.min(diffs)) if diffs.size else 0.0,
            }
        )
    return checks
