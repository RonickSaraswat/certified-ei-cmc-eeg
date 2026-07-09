"""Name raw-theta FIM eigen-directions and test non-balance positive controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import _PARAM_LOW, _PARAM_RANGE, N_PARAMS
from cmc_inverse.eeg.leadfield_ops import (
    apply_common_average_reference,
    noise_std_from_snr,
    scale_to_frobenius_value,
)
from cmc_inverse.evaluation.estimable_directions import (
    PARAM_NAMES,
    complete_physical_template_vectors,
    eigenmode_aligned_template_scale0_contraction_rows,
    eigenmode_target_only_diagnostics,
    global_physical_mean_contrast,
    noise_contraction_monotonicity,
    regional_physical_parameter_contrast,
    structural_curvature_rows,
    summarize_eigen_directions,
    template_projection_sweep_rows,
    template_scale0_contraction_rows,
)
from cmc_inverse.evaluation.fisher_information import (
    compute_fim,
    identifiability_spectrum,
    theta_observable_at_raw,
)
from cmc_inverse.evaluation.prior_collapse import (
    confounder_scaled_prior_precision,
    laplace_contrast_diagnostic,
    local_theta_prior_precision_diag,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import SimulationSample, simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

NAMED_LOCAL_PARAM_INDICES = tuple(range(N_PARAMS))
LEAD_FIELD_PROVIDERS = ("sample", "fsaverage-bem")
LEAD_FIELD_REFERENCES = ("none", "common-average")
LEAD_FIELD_SCALES = ("none", "match-random-median-frobenius")


def parse_float_list(text: str, *, positive: bool = False) -> list[float]:
    """Parse a comma-separated float list with explicit positivity validation."""

    vals = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not vals:
        raise ValueError("at least one value is required")
    if positive:
        bad = [v for v in vals if not np.isfinite(v) or v <= 0.0]
        if bad:
            raise ValueError(f"values must be finite and positive, got {bad}")
    else:
        bad = [v for v in vals if not np.isfinite(v)]
        if bad:
            raise ValueError(f"values must be finite, got {bad}")
    return vals


def _parse_band(text: str) -> tuple[float, float] | None:
    if text == "broadband":
        return None
    lo, hi = (float(x) for x in text.split(","))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"band must be 'broadband' or 'lo,hi', got {text!r}")
    return lo, hi


def _theta_raw_from_sample(sample: SimulationSample) -> np.ndarray:
    params = sample.params.float()
    low = _PARAM_LOW.to(params.device)
    rng = _PARAM_RANGE.to(params.device)
    u = ((params - low) / rng).clamp(1e-4, 1 - 1e-4)
    theta = torch.log(u / (1.0 - u))
    return theta.detach().cpu().numpy().astype(np.float64, copy=False)


def _lead_field_numpy(lead_field: torch.Tensor) -> np.ndarray:
    arr = lead_field.detach().cpu().numpy().astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"lead field must be 2-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lead field contains non-finite values")
    return arr


def _flat_observable_std(observable_vector: torch.Tensor) -> float:
    """Return centered RMS for the already-flattened likelihood observable."""

    obs = observable_vector.detach().float().reshape(-1)
    centered = obs - obs.mean()
    value = torch.sqrt(torch.mean(centered * centered))
    out = float(value.detach().cpu())
    if (not bool(torch.isfinite(value))) or out <= 0.0:
        raise ValueError("observable signal standard deviation must be positive")
    return out


def _apply_lead_field_reference(
    lead_field: np.ndarray,
    *,
    reference: str,
) -> np.ndarray:
    if reference == "none":
        return np.asarray(lead_field, dtype=np.float64)
    if reference == "common-average":
        return apply_common_average_reference(lead_field)
    raise ValueError(f"unknown lead-field reference {reference!r}")


def _tensor_lead_field(
    lead_field: np.ndarray,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.as_tensor(np.asarray(lead_field, dtype=np.float64), dtype=dtype)


def _noise_axis_rows(
    rows: list[dict[str, Any]],
    *,
    snr_by_noise_std: dict[float, float] | None,
    signal_std: float | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row_in in rows:
        row = dict(row_in)
        if signal_std is not None:
            row["observable_signal_std"] = float(signal_std)
        if snr_by_noise_std is not None:
            row["snr"] = float(snr_by_noise_std[float(row["noise_std"])])
        out.append(row)
    return out


def _row_noise_axis(row: dict[str, Any]) -> tuple[str, float]:
    if "snr" in row:
        return ("snr", float(row["snr"]))
    return ("noise_std", float(row["noise_std"]))


def _add_noise_axis_summary_fields(
    out: dict[str, Any],
    *,
    axis_name: str,
    axis_value: float,
    group: list[dict[str, Any]],
) -> None:
    if axis_name == "snr":
        out["snr"] = float(axis_value)
        out["noise_std_median"] = float(np.median([r["noise_std"] for r in group]))
        if "observable_signal_std" in group[0]:
            out["observable_signal_std_median"] = float(
                np.median([r["observable_signal_std"] for r in group])
            )
    elif axis_name == "noise_std":
        out["noise_std"] = float(axis_value)
    else:
        raise ValueError(f"unknown noise axis {axis_name!r}")


def _is_highest_information_row(
    row: dict[str, Any],
    *,
    snrs: list[float] | None,
    noise_stds: list[float],
) -> bool:
    if snrs is not None:
        return "snr" in row and float(row["snr"]) == max(snrs)
    return float(row["noise_std"]) == min(noise_stds)


def _rank_summary(fim: np.ndarray, threshold_fracs: list[float]) -> dict[str, Any]:
    fim_t = torch.as_tensor(fim, dtype=torch.float64)
    out: dict[str, Any] = {}
    for threshold_frac in threshold_fracs:
        info = identifiability_spectrum(fim_t, threshold_frac=threshold_frac)
        key = f"{threshold_frac:g}"
        out[key] = {
            "rank": int(info["rank"]),
            "n_params": int(info["n_params"]),
            "identified_frac": float(info["identified_frac"]),
            "condition_number": float(info["condition_number"]),
            "total_info": float(info["total_info"]),
        }
    return out


def _named_non_balance_contrasts(theta_raw: np.ndarray) -> dict[str, np.ndarray]:
    contrasts: dict[str, np.ndarray] = {}
    for param_idx in NAMED_LOCAL_PARAM_INDICES:
        param_name = PARAM_NAMES[param_idx]
        contrasts[f"global_physical_mean_{param_name}"] = global_physical_mean_contrast(
            theta_raw,
            param_idx=param_idx,
        )
    for param_idx in NAMED_LOCAL_PARAM_INDICES:
        param_name = PARAM_NAMES[param_idx]
        for region in range(theta_raw.shape[0]):
            contrasts[f"region{region}_physical_{param_name}"] = (
                regional_physical_parameter_contrast(
                    theta_raw,
                    region=region,
                    param_idx=param_idx,
                )
            )
    return contrasts


def _diagnostic_rows_for_contrasts(
    *,
    sample_index: int,
    fim_unscaled: np.ndarray,
    prior_precision_diag: np.ndarray,
    contrasts: dict[str, np.ndarray],
    noise_stds: list[float],
    rcond: float,
    snr_by_noise_std: dict[float, float] | None = None,
    signal_std: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for noise_std in noise_stds:
        fim_scaled = fim_unscaled / (noise_std * noise_std)
        for contrast_name, contrast in contrasts.items():
            prior_matrix = confounder_scaled_prior_precision(
                prior_precision_diag,
                contrast,
                scale=0.0,
            )
            diag = laplace_contrast_diagnostic(
                fim_scaled,
                prior_matrix,
                contrast,
                rcond=rcond,
            )
            row = {
                "sample_index": int(sample_index),
                "noise_std": float(noise_std),
                "confounder_prior_scale": 0.0,
                "contrast": contrast_name,
                "contrast_kind": "non_balance_named",
                "direct_info": float(contrast @ (fim_scaled @ contrast)),
                "pinv_trap_variance": float(diag.pinv_trap_variance),
                "posterior_variance": float(diag.posterior_variance),
                "prior_variance": float(diag.prior_variance),
                "contraction_ratio": float(diag.contraction_ratio),
                "prior_sd_delta": float(np.sqrt(max(diag.prior_variance, 0.0))),
                "posterior_sd_delta": float(np.sqrt(max(diag.posterior_variance, 0.0))),
            }
            if signal_std is not None:
                row["observable_signal_std"] = float(signal_std)
            if snr_by_noise_std is not None:
                row["snr"] = float(snr_by_noise_std[float(noise_std)])
            rows.append(row)
    return rows


def _summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for row in rows:
        axis_name, axis_value = _row_noise_axis(row)
        key = (axis_name, axis_value, str(row["contrast"]))
        grouped.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for (axis_name, axis_value, contrast), group in sorted(grouped.items()):
        row_out = {
            "confounder_prior_scale": 0.0,
            "contrast": contrast,
            "contrast_kind": str(group[0]["contrast_kind"]),
            "n": len(group),
            "direct_info_median": float(np.median([r["direct_info"] for r in group])),
            "pinv_trap_variance_median": float(
                np.median([r["pinv_trap_variance"] for r in group])
            ),
            "posterior_variance_median": float(
                np.median([r["posterior_variance"] for r in group])
            ),
            "prior_variance_median": float(np.median([r["prior_variance"] for r in group])),
            "contraction_ratio_median": float(np.median([r["contraction_ratio"] for r in group])),
            "prior_sd_delta_median": float(np.median([r["prior_sd_delta"] for r in group])),
            "posterior_sd_delta_median": float(
                np.median([r["posterior_sd_delta"] for r in group])
            ),
        }
        _add_noise_axis_summary_fields(
            row_out,
            axis_name=axis_name,
            axis_value=axis_value,
            group=group,
        )
        out.append(row_out)
    return out


def _summarize_eigenmode_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, int], list[dict[str, Any]]] = {}
    for row in rows:
        axis_name, axis_value = _row_noise_axis(row)
        key = (axis_name, axis_value, int(row["mode_rank"]))
        grouped.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for (axis_name, axis_value, mode_rank), group in sorted(grouped.items()):
        row_out = {
            "mode_rank": mode_rank,
            "n": len(group),
            "eigenvalue_unscaled_median": float(
                np.median([r["eigenvalue_unscaled"] for r in group])
            ),
            "posterior_variance_median": float(
                np.median([r["posterior_variance"] for r in group])
            ),
            "prior_variance_median": float(np.median([r["prior_variance"] for r in group])),
            "contraction_ratio_median": float(np.median([r["contraction_ratio"] for r in group])),
        }
        _add_noise_axis_summary_fields(
            row_out,
            axis_name=axis_name,
            axis_value=axis_value,
            group=group,
        )
        out.append(row_out)
    return out


def _eigenmode_contraction_counts(
    summary_rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = (0.95, 0.5, 0.1),
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for axis_name, axis_value in sorted({_row_noise_axis(row) for row in summary_rows}):
        rows = [row for row in summary_rows if _row_noise_axis(row) == (axis_name, axis_value)]
        for threshold in thresholds:
            count = sum(float(row["contraction_ratio_median"]) < float(threshold) for row in rows)
            row_out: dict[str, Any] = {
                "contraction_threshold": float(threshold),
                "n_modes_tested": len(rows),
                "n_modes_below_threshold": int(count),
            }
            if axis_name == "snr":
                row_out["snr"] = float(axis_value)
                if "noise_std_median" in rows[0]:
                    row_out["noise_std_median"] = float(
                        np.median([row["noise_std_median"] for row in rows])
                    )
            else:
                row_out["noise_std"] = float(axis_value)
            out.append(row_out)
    return out


def _summarize_structural_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["template"]), []).append(row)

    out: list[dict[str, Any]] = []
    for template, group in sorted(grouped.items()):
        classifications = {str(row["classification"]) for row in group}
        out.append(
            {
                "template": template,
                "contrast": template,
                "contrast_kind": str(group[0]["contrast_kind"]),
                "n": len(group),
                "classification": (
                    classifications.pop() if len(classifications) == 1 else "mixed_across_samples"
                ),
                "n_structural_null_candidate": int(
                    sum(bool(row["is_structural_null_candidate"]) for row in group)
                ),
                "normalized_curvature_unscaled_median": float(
                    np.median([r["normalized_curvature_unscaled"] for r in group])
                ),
                "relative_curvature_unscaled_median": float(
                    np.median([r["relative_curvature_unscaled"] for r in group])
                ),
                "max_scaled_normalized_curvature": float(
                    np.max([r["scaled_normalized_curvature"] for r in group])
                ),
                "marginal_precision_unscaled_median": float(
                    np.median([r["marginal_precision_unscaled"] for r in group])
                ),
                "conditional_over_direct_median": float(
                    np.median([r["conditional_over_direct"] for r in group])
                ),
                "range_residual_fraction_median": float(
                    np.median([r["range_residual_fraction"] for r in group])
                ),
            }
        )
    return out


def _load_b0_monotonicity(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    data = json.loads(path.read_text())
    checks = noise_contraction_monotonicity(data["summary"], tolerance=1e-6)
    violations = [row for row in checks if not row["is_non_decreasing"]]
    return {
        "source": str(path),
        "n_checks": len(checks),
        "n_violations": len(violations),
        "violations": violations,
    }


def run_analysis(
    *,
    config: Path,
    n_anatomies: int,
    n_steps: int,
    seed: int,
    observable: str,
    band_text: str,
    noise_stds: list[float],
    snrs: list[float] | None,
    threshold_fracs: list[float],
    n_directions: int,
    top_k: int,
    rcond: float,
    b0_report: Path | None,
    lead_field_provider: str,
    lead_field_reference: str,
    lead_field_scale: str,
    bem_metadata_output: Path | None,
) -> dict[str, Any]:
    cfg = load_config(config)
    sim_cfg = make_simulation_config(cfg)
    sim_cfg = replace(sim_cfg, n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = simulate_batch(sim_cfg, n_anatomies, rng)

    if lead_field_provider not in LEAD_FIELD_PROVIDERS:
        raise ValueError(f"lead_field_provider must be one of {LEAD_FIELD_PROVIDERS}")
    if lead_field_reference not in LEAD_FIELD_REFERENCES:
        raise ValueError(f"lead_field_reference must be one of {LEAD_FIELD_REFERENCES}")
    if lead_field_scale not in LEAD_FIELD_SCALES:
        raise ValueError(f"lead_field_scale must be one of {LEAD_FIELD_SCALES}")
    if lead_field_provider == "sample" and lead_field_scale != "none":
        raise ValueError("lead-field scaling is only defined for fsaverage-bem")

    sample_lead_fields = [
        _apply_lead_field_reference(
            _lead_field_numpy(sample.lead_field),
            reference=lead_field_reference,
        )
        for sample in samples
    ]
    sample_norms = [float(np.linalg.norm(lead_field)) for lead_field in sample_lead_fields]
    random_reference_frobenius_norm = float(np.median(sample_norms))

    n_regions = int(samples[0].sc.shape[0])
    bem_lead_field: np.ndarray | None = None
    bem_metadata: dict[str, Any] | None = None
    if lead_field_provider == "fsaverage-bem":
        from cmc_inverse.eeg.bem_leadfield import BemLeadFieldSpec, build_fsaverage_bem_lead_field

        default_spec = BemLeadFieldSpec()
        if n_regions > len(default_spec.label_names):
            raise ValueError(
                f"fsaverage-bem default label set has {len(default_spec.label_names)} regions, "
                f"but this simulation has {n_regions}"
            )
        spec = replace(default_spec, label_names=default_spec.label_names[:n_regions])
        bem_lead_field_raw, bem_metadata = build_fsaverage_bem_lead_field(spec)
        bem_metadata["unreferenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field_raw))
        bem_lead_field = _apply_lead_field_reference(
            bem_lead_field_raw,
            reference=lead_field_reference,
        )
        bem_metadata["common_average_reference"] = lead_field_reference == "common-average"
        bem_metadata["referenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
        if lead_field_scale == "match-random-median-frobenius":
            bem_metadata["scale_target"] = "random_median_frobenius"
            bem_metadata["random_reference_frobenius_norm"] = random_reference_frobenius_norm
            bem_lead_field = scale_to_frobenius_value(
                bem_lead_field,
                target_norm=random_reference_frobenius_norm,
            )
        else:
            bem_metadata["scale_target"] = "none"
        bem_metadata["final_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
        bem_metadata["final_column_norms"] = np.linalg.norm(bem_lead_field, axis=0).tolist()
        if bem_lead_field.shape[1] != n_regions:
            raise ValueError(
                f"BEM lead field has {bem_lead_field.shape[1]} regions, expected {n_regions}"
            )
        expected_n_channels = int(sample_lead_fields[0].shape[0])
        if bem_lead_field.shape[0] != expected_n_channels:
            raise ValueError(
                "BEM/random comparison changed the number of EEG channels: "
                f"BEM has {bem_lead_field.shape[0]} channels, but the simulation "
                f"config generated {expected_n_channels}. Use a config with "
                "simulation.n_channels matching the BEM montage, e.g. "
                "cmc_inverse/configs/bem_ladder_synthetic.yaml."
            )
        if bem_metadata_output is not None:
            bem_metadata_output.parent.mkdir(parents=True, exist_ok=True)
            bem_metadata_output.write_text(json.dumps(bem_metadata, indent=2, allow_nan=False))
    elif bem_metadata_output is not None:
        raise ValueError("--bem-metadata-output requires --lead-field-provider fsaverage-bem")

    initial_lead_field = bem_lead_field if bem_lead_field is not None else sample_lead_fields[0]
    model = InverseModel.from_config(
        cfg,
        lead_field=_tensor_lead_field(initial_lead_field, dtype=samples[0].lead_field.dtype),
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    model.eval()
    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    band = _parse_band(band_text)

    direction_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    eigenmode_rows: list[dict[str, Any]] = []
    projection_table_rows: list[dict[str, Any]] = []
    template_contraction_rows: list[dict[str, Any]] = []
    eigenmode_aligned_template_rows: list[dict[str, Any]] = []
    structural_rows: list[dict[str, Any]] = []
    sample_summaries: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        if bem_lead_field is not None:
            lead_field_np = bem_lead_field
        else:
            lead_field_np = sample_lead_fields[sample_index]
        model.set_lead_field(_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype))
        if model.use_delays:
            model.set_distances(sample.distances)
        theta_raw = _theta_raw_from_sample(sample)
        with torch.no_grad():
            clean_observable = theta_observable_at_raw(
                model=model,
                sample=sample,
                theta_raw=torch.as_tensor(
                    theta_raw.reshape(-1),
                    dtype=sample.params.dtype,
                    device=sample.params.device,
                ),
                observable=observable,  # type: ignore[arg-type]
                n_steps=n_steps,
                band=band,
                fs=fs,
            )
        signal_std = _flat_observable_std(clean_observable)
        if snrs is None:
            sample_noise_stds = [float(value) for value in noise_stds]
            snr_by_noise_std = None
        else:
            sample_noise_stds = [
                noise_std_from_snr(signal_std=signal_std, snr=snr) for snr in snrs
            ]
            snr_by_noise_std = {
                float(noise_std): float(snr)
                for noise_std, snr in zip(sample_noise_stds, snrs, strict=True)
            }
        fim_unscaled = (
            compute_fim(
                model,
                sample,
                wrt="theta",
                observable=observable,  # type: ignore[arg-type]
                n_steps=n_steps,
                band=band,
                fs=fs,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        n_regions = int(sample.sc.shape[0])
        prior_precision = local_theta_prior_precision_diag(n_regions)
        complete_templates = complete_physical_template_vectors(n_regions)
        ranks = _rank_summary(fim_unscaled, threshold_fracs)
        directions = summarize_eigen_directions(
            fim_unscaled,
            theta_raw,
            n_directions=n_directions,
            top_k=top_k,
            threshold_frac=min(threshold_fracs),
        )
        for direction in directions:
            row = dict(direction)
            row["sample_index"] = int(sample_index)
            direction_rows.append(row)
        eigenmode_rows.extend(
            {
                **row,
                "sample_index": int(sample_index),
                "contrast_kind": "fim_eigenmode_target_only",
            }
            for row in _noise_axis_rows(
                eigenmode_target_only_diagnostics(
                    fim_unscaled,
                    prior_precision,
                    noise_stds=sample_noise_stds,
                    n_modes=n_directions,
                    rcond=rcond,
                ),
                snr_by_noise_std=snr_by_noise_std,
                signal_std=signal_std,
            )
        )
        projection_table_rows.extend(
            {
                **row,
                "sample_index": int(sample_index),
                "contrast_kind": "complete_physical_template_projection",
            }
            for row in template_projection_sweep_rows(
                fim_unscaled,
                theta_raw,
                templates=complete_templates,
                threshold_fracs=threshold_fracs,
                rcond=rcond,
            )
        )
        template_contraction_rows.extend(
            {
                **row,
                "sample_index": int(sample_index),
            }
            for row in _noise_axis_rows(
                template_scale0_contraction_rows(
                    fim_unscaled,
                    theta_raw,
                    prior_precision,
                    templates=complete_templates,
                    noise_stds=sample_noise_stds,
                    rcond=rcond,
                ),
                snr_by_noise_std=snr_by_noise_std,
                signal_std=signal_std,
            )
        )
        eigenmode_aligned_template_rows.extend(
            {
                **row,
                "sample_index": int(sample_index),
            }
            for row in _noise_axis_rows(
                eigenmode_aligned_template_scale0_contraction_rows(
                    fim_unscaled,
                    theta_raw,
                    prior_precision,
                    noise_stds=sample_noise_stds,
                    n_modes=n_directions,
                    rcond=rcond,
                ),
                snr_by_noise_std=snr_by_noise_std,
                signal_std=signal_std,
            )
        )
        structural_rows.extend(
            {
                **row,
                "sample_index": int(sample_index),
            }
            for row in _noise_axis_rows(
                structural_curvature_rows(
                    fim_unscaled,
                    theta_raw,
                    templates=complete_templates,
                    noise_stds=sample_noise_stds,
                    rcond=rcond,
                ),
                snr_by_noise_std=snr_by_noise_std,
                signal_std=signal_std,
            )
        )
        contrast_rows.extend(
            _diagnostic_rows_for_contrasts(
                sample_index=sample_index,
                fim_unscaled=fim_unscaled,
                prior_precision_diag=prior_precision,
                contrasts=_named_non_balance_contrasts(theta_raw),
                noise_stds=sample_noise_stds,
                rcond=rcond,
                snr_by_noise_std=snr_by_noise_std,
                signal_std=signal_std,
            )
        )
        sample_summaries.append(
            {
                "sample_index": int(sample_index),
                "n_regions": n_regions,
                "n_params": int(fim_unscaled.shape[0]),
                "lead_field_provider": lead_field_provider,
                "lead_field_reference": lead_field_reference,
                "lead_field_frobenius_norm": float(np.linalg.norm(lead_field_np)),
                "observable_signal_std": float(signal_std),
                "noise_axis": "snr" if snrs is not None else "noise_std",
                "noise_stds": [float(value) for value in sample_noise_stds],
                "snrs": [float(value) for value in snrs] if snrs is not None else None,
                "rank_summary": ranks,
            }
        )

    contrast_summary = _summarize_rows(contrast_rows)
    eigenmode_summary = _summarize_eigenmode_rows(eigenmode_rows)
    template_contraction_summary = _summarize_rows(template_contraction_rows)
    eigenmode_aligned_template_summary = _summarize_rows(eigenmode_aligned_template_rows)
    structural_summary = _summarize_structural_rows(structural_rows)
    positive_control_candidates = sorted(
        [
            row
            for row in contrast_summary
            if _is_highest_information_row(row, snrs=snrs, noise_stds=noise_stds)
            and row["contraction_ratio_median"] < 0.95
        ],
        key=lambda row: float(row["contraction_ratio_median"]),
    )
    template_positive_control_candidates = sorted(
        [
            row
            for row in template_contraction_summary
            if _is_highest_information_row(row, snrs=snrs, noise_stds=noise_stds)
            and row["contraction_ratio_median"] < 0.95
        ],
        key=lambda row: float(row["contraction_ratio_median"]),
    )
    return {
        "config": str(config),
        "n_anatomies": int(n_anatomies),
        "n_steps": int(n_steps),
        "seed": int(seed),
        "observable": observable,
        "band": band_text,
        "noise_axis": "snr" if snrs is not None else "noise_std",
        "noise_model": (
            "additive Gaussian noise on the flattened observable vector; "
            "SNR mode sets noise_std = observable_signal_std / SNR per anatomy."
        ),
        "noise_stds": [float(v) for v in noise_stds] if snrs is None else None,
        "snrs": [float(v) for v in snrs] if snrs is not None else None,
        "threshold_fracs": [float(v) for v in threshold_fracs],
        "lead_field_provider": lead_field_provider,
        "lead_field_reference": lead_field_reference,
        "lead_field_scale": lead_field_scale,
        "random_reference_frobenius_norm": random_reference_frobenius_norm,
        "random_reference_frobenius_norms": sample_norms,
        "bem_metadata": bem_metadata,
        "parameterization": (
            "FIM eigenvectors are computed in raw local-theta coordinates. "
            "physical loadings are delta-method perturbations dtheta_phys/dtheta_raw * v."
        ),
        "sample_summaries": sample_summaries,
        "eigen_direction_rows": direction_rows,
        "eigenmode_target_only_rows": eigenmode_rows,
        "eigenmode_target_only_summary": eigenmode_summary,
        "eigenmode_target_only_counts": _eigenmode_contraction_counts(eigenmode_summary),
        "complete_template_projection_rows": projection_table_rows,
        "complete_template_scale0_contraction_rows": template_contraction_rows,
        "complete_template_scale0_contraction_summary": template_contraction_summary,
        "eigenmode_aligned_template_scale0_contraction_rows": (
            eigenmode_aligned_template_rows
        ),
        "eigenmode_aligned_template_scale0_contraction_summary": (
            eigenmode_aligned_template_summary
        ),
        "complete_template_structural_curvature_rows": structural_rows,
        "complete_template_structural_curvature_summary": structural_summary,
        "non_balance_contrast_rows": contrast_rows,
        "non_balance_contrast_summary": contrast_summary,
        "positive_control_candidates_target_only": positive_control_candidates[:20],
        "complete_template_positive_control_candidates_target_only": (
            template_positive_control_candidates[:20]
        ),
        "b0_noise_monotonicity": _load_b0_monotonicity(b0_report),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-anatomies", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--noise-stds", default="0.025,0.05,0.1")
    parser.add_argument(
        "--snrs",
        default=None,
        help=(
            "Comma-separated observable-space SNR values. When set, per-anatomy "
            "noise_std is signal_std/SNR and summaries group by SNR."
        ),
    )
    parser.add_argument("--threshold-fracs", default="0.01,0.001,0.0001")
    parser.add_argument("--n-directions", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument("--b0-report", type=Path, default=None)
    parser.add_argument(
        "--lead-field-provider",
        default="sample",
        choices=LEAD_FIELD_PROVIDERS,
        help="Use simulated sample lead fields or one shared fsaverage BEM lead field.",
    )
    parser.add_argument(
        "--lead-field-reference",
        default="none",
        choices=LEAD_FIELD_REFERENCES,
        help="Channel reference projection applied before FIM evaluation.",
    )
    parser.add_argument(
        "--lead-field-scale",
        default="none",
        choices=LEAD_FIELD_SCALES,
        help="Optional one-scalar BEM Frobenius scaling for readable norm audits.",
    )
    parser.add_argument(
        "--bem-metadata-output",
        type=Path,
        default=None,
        help="Optional JSON path for the selected BEM channels, parcels, and scaling audit.",
    )
    args = parser.parse_args(argv)

    if args.n_anatomies <= 0:
        raise ValueError("--n-anatomies must be positive")
    if args.n_steps <= 0:
        raise ValueError("--n-steps must be positive")
    if args.n_directions <= 0:
        raise ValueError("--n-directions must be positive")
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    snrs = parse_float_list(args.snrs, positive=True) if args.snrs is not None else None
    if args.lead_field_provider != "sample" and snrs is None:
        raise ValueError(
            "--snrs is required for non-sample lead-field providers; "
            "cross-operator comparisons must not use absolute sigma"
        )

    out = run_analysis(
        config=args.config,
        n_anatomies=args.n_anatomies,
        n_steps=args.n_steps,
        seed=args.seed,
        observable=args.observable,
        band_text=args.band,
        noise_stds=parse_float_list(args.noise_stds, positive=True),
        snrs=snrs,
        threshold_fracs=parse_float_list(args.threshold_fracs, positive=True),
        n_directions=args.n_directions,
        top_k=args.top_k,
        rcond=args.rcond,
        b0_report=args.b0_report,
        lead_field_provider=args.lead_field_provider,
        lead_field_reference=args.lead_field_reference,
        lead_field_scale=args.lead_field_scale,
        bem_metadata_output=args.bem_metadata_output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
