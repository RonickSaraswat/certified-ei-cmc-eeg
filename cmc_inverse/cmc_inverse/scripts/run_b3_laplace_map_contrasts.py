"""B3: Laplace-around-MAP contrast diagnostics for CMC-EEG.

Optimize a raw-theta MAP for each synthetic observation, build a Gauss-Newton
Laplace posterior at that MAP, and report contrast-level prior-vs-posterior
summaries for named biological contrasts and a same-SNR Fisher-eigenmode
positive control, under matched and tight-DCM-realistic prior regimes.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

# Aliases so the colloquial "tight_dcm" maps to the canonical regime name.
_REGIME_ALIASES = {"tight_dcm": "tight_dcm_realistic"}

_NAMED_CONTRASTS = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)
_RAW_THETA_PARAM_NAMES = (
    "tau_e",
    "tau_i",
    "H_e",
    "H_i",
    "g0",
    "g1",
    "g2",
    "g3",
    "g4",
    "g5",
    "g6",
    "g7",
    "g8",
)
_TIGHT_PRIOR_MANIFEST_REQUIRED_FIELDS = (
    "source_id",
    "citation",
    "prior_family",
    "tight_prior_scale",
    "parameter_space",
    "date_checked",
)
_TIGHT_PRIOR_PLACEHOLDER_FRAGMENTS = (
    "placeholder",
    "replace_me",
    "replace-with",
    "replace_with",
    "requires_source",
    "needs_mapping",
    "exclude_or_sensitivity_only",
    "tbd",
    "todo",
)
_ANCHOR_SCOPE_VALUES = ("dcm_spm_cmc", "sensitivity", "nuisance")
_PARAMS_NOT_DIRECTLY_SPM_CMC_ANCHORED = ("H_e", "H_i")


@dataclass(frozen=True)
class TightPriorManifest:
    source: str
    data: dict[str, object]


def _parse_float_list(value: str) -> list[float]:
    out = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not out or any(v <= 0.0 for v in out):
        raise argparse.ArgumentTypeError("expected comma-separated positive floats")
    return out


def _parse_band(value: str) -> tuple[float, float] | None:
    if value == "broadband":
        return None
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 2 or parts[0] < 0.0 or parts[1] <= parts[0]:
        raise argparse.ArgumentTypeError("band must be broadband or low,high")
    return (parts[0], parts[1])


def _parse_str_list(value: str) -> list[str]:
    out = [part.strip() for part in value.split(",") if part.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected comma-separated non-empty strings")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--snrs", type=_parse_float_list, required=True)
    parser.add_argument(
        "--observable",
        choices=["time", "magnitude", "complex", "csd"],
        default="csd",
    )
    parser.add_argument("--band", type=_parse_band, default=(1.0, 45.0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--gradient-tol", type=float, default=1e-4)
    parser.add_argument("--line-search-shrink", type=float, default=0.5)
    parser.add_argument("--noise-floor-min-fraction", type=float, default=0.05)
    parser.add_argument(
        "--target-noise-mode",
        choices=["clean", "noisy"],
        default="noisy",
        help=(
            "Whether to fit a clean truth-observable target or an observable-space "
            "Gaussian-noisy target with std=signal_std/SNR. Use clean only as an "
            "optimizer sanity check; use noisy for the B3 science run."
        ),
    )
    parser.add_argument("--target-noise-seed", type=int, default=0)
    parser.add_argument(
        "--prior-regimes",
        type=_parse_str_list,
        default=["matched_simulator", "tight_dcm_realistic"],
    )
    parser.add_argument("--tight-prior-scale", type=float, default=0.1)
    parser.add_argument(
        "--tight-prior-source",
        default=None,
        help=(
            "Optional debug/back-compat provenance label for tight_dcm_realistic "
            "priors. This is not sufficient for field-facing false-confidence "
            "claims; use --tight-prior-manifest for anchored runs."
        ),
    )
    parser.add_argument(
        "--tight-prior-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest for field-facing tight_dcm_realistic priors. "
            "Required before strict false-confidence claims; records source_id, "
            "citation, prior_family, and tight_prior_scale."
        ),
    )
    parser.add_argument(
        "--validate-tight-prior-manifest-only",
        action="store_true",
        help=(
            "Validate and copy --tight-prior-manifest, then exit before simulation. "
            "Use this as a cheap preflight before launching production B3."
        ),
    )
    parser.add_argument(
        "--lead-field-provider",
        choices=["sample", "fsaverage-bem"],
        default="sample",
    )
    parser.add_argument(
        "--lead-field-reference",
        choices=["none", "common-average"],
        default="none",
    )
    parser.add_argument(
        "--lead-field-scale",
        choices=["none", "match-random-median-frobenius"],
        default="none",
    )
    parser.add_argument(
        "--bem-metadata-output",
        type=Path,
        default=None,
        help="Optional JSON path for BEM lead-field construction metadata.",
    )
    return parser.parse_args(argv)


def _json_default(value: object) -> object:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _git_status() -> str:
    try:
        return subprocess.check_output(
            ["git", "status", "--short"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception as exc:
        return f"git status unavailable: {exc}\n"


def write_environment_logs(output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "environment.log").write_text(
        "\n".join(
            [
                f"python={sys.version}",
                f"platform={platform.platform()}",
                f"executable={sys.executable}",
            ]
        )
        + "\n"
    )
    (output_dir / "git_status_short.log").write_text(_git_status())
    manifest = {
        "script": "cmc_inverse.scripts.run_b3_laplace_map_contrasts",
        "started_unix": time.time(),
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default)
    )


def write_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, item: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, sort_keys=True, default=_json_default) + "\n")
        handle.flush()


def _require_manifest_string(
    data: dict[str, object],
    *,
    key: str,
    path: Path,
) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: {key} must be a non-empty string")
    out = value.strip()
    lowered = out.lower()
    if any(fragment in lowered for fragment in _TIGHT_PRIOR_PLACEHOLDER_FRAGMENTS):
        raise ValueError(f"{path}: {key} must not be a placeholder")
    return out


def _require_manifest_date(
    data: dict[str, object],
    *,
    key: str,
    path: Path,
) -> str:
    value = _require_manifest_string(data, key=key, path=path)
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{path}: {key} must be an ISO YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{path}: {key} must be an ISO YYYY-MM-DD date")
    return value


def tight_prior_std_override_from_manifest(
    data: dict[str, object],
) -> np.ndarray | None:
    """Return absolute raw-theta prior SDs for diagonal manifest families."""

    prior_family = str(data.get("prior_family", "")).strip()
    if prior_family != "raw_theta_gaussian_diag":
        return None
    widths = data.get("raw_theta_std_by_param")
    if not isinstance(widths, dict):
        raise ValueError(
            "raw_theta_gaussian_diag manifests require raw_theta_std_by_param"
        )
    keys = set(widths)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            "raw_theta_std_by_param must contain exactly "
            f"{list(_RAW_THETA_PARAM_NAMES)}; missing={missing}, extra={extra}"
        )
    out = []
    normalized: dict[str, float] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        try:
            value = float(widths[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"raw_theta_std_by_param[{name!r}] must be numeric"
            ) from exc
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"raw_theta_std_by_param[{name!r}] must be finite and positive"
            )
        out.append(value)
        normalized[name] = value
    data["raw_theta_std_by_param"] = normalized
    _tight_prior_std_sources_from_manifest(data)
    _tight_prior_anchor_scope_from_manifest(data)
    return np.asarray(out, dtype=np.float64)


def _tight_prior_std_sources_from_manifest(
    data: dict[str, object],
) -> dict[str, str] | None:
    """Validate per-parameter provenance strings for diagonal prior widths."""

    prior_family = str(data.get("prior_family", "")).strip()
    if prior_family != "raw_theta_gaussian_diag":
        return None
    sources = data.get("raw_theta_std_source_by_param")
    if not isinstance(sources, dict):
        raise ValueError(
            "raw_theta_gaussian_diag manifests require "
            "raw_theta_std_source_by_param"
        )
    keys = set(sources)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            "raw_theta_std_source_by_param must contain exactly "
            f"{list(_RAW_THETA_PARAM_NAMES)}; missing={missing}, extra={extra}"
        )
    normalized: dict[str, str] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        value = sources[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"raw_theta_std_source_by_param[{name!r}] must be a non-empty string"
            )
        out = value.strip()
        lowered = out.lower()
        if any(fragment in lowered for fragment in _TIGHT_PRIOR_PLACEHOLDER_FRAGMENTS):
            raise ValueError(
                f"raw_theta_std_source_by_param[{name!r}] must not be a placeholder"
            )
        normalized[name] = out
    data["raw_theta_std_source_by_param"] = normalized
    return normalized


def _tight_prior_anchor_scope_from_manifest(
    data: dict[str, object],
) -> dict[str, str] | None:
    """Validate whether each diagonal width is DCM-anchored or sensitivity-only."""

    prior_family = str(data.get("prior_family", "")).strip()
    if prior_family != "raw_theta_gaussian_diag":
        return None
    scopes = data.get("anchor_scope_by_param")
    if not isinstance(scopes, dict):
        raise ValueError(
            "raw_theta_gaussian_diag manifests require anchor_scope_by_param"
        )
    keys = set(scopes)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            "anchor_scope_by_param must contain exactly "
            f"{list(_RAW_THETA_PARAM_NAMES)}; missing={missing}, extra={extra}"
        )
    normalized: dict[str, str] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        value = scopes[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"anchor_scope_by_param[{name!r}] must be a non-empty string"
            )
        scope = value.strip()
        if scope not in _ANCHOR_SCOPE_VALUES:
            raise ValueError(
                f"anchor_scope_by_param[{name!r}] must be one of "
                f"{list(_ANCHOR_SCOPE_VALUES)}, got {scope!r}"
            )
        if (
            name in _PARAMS_NOT_DIRECTLY_SPM_CMC_ANCHORED
            and scope == "dcm_spm_cmc"
        ):
            raise ValueError(
                f"anchor_scope_by_param[{name!r}] cannot be 'dcm_spm_cmc'; "
                "current SPM CMC source audit does not directly anchor H widths"
            )
        normalized[name] = scope
    data["anchor_scope_by_param"] = normalized
    return normalized


def load_tight_prior_manifest(
    path: Path,
    *,
    expected_tight_prior_scale: float,
) -> TightPriorManifest:
    """Load and validate a field-facing tight-prior provenance manifest."""

    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: tight-prior manifest must be a JSON object")
    missing = [
        field
        for field in _TIGHT_PRIOR_MANIFEST_REQUIRED_FIELDS
        if field not in data
    ]
    if missing:
        raise ValueError(f"{path}: missing required manifest fields {missing}")

    source_id = _require_manifest_string(data, key="source_id", path=path)
    _require_manifest_string(data, key="citation", path=path)
    _require_manifest_string(data, key="prior_family", path=path)
    parameter_space = _require_manifest_string(data, key="parameter_space", path=path)
    date_checked = _require_manifest_date(data, key="date_checked", path=path)
    if parameter_space != "raw_theta":
        raise ValueError(
            f"{path}: parameter_space must be 'raw_theta', got {parameter_space!r}"
        )
    try:
        manifest_scale = float(data["tight_prior_scale"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: tight_prior_scale must be numeric") from exc
    if not np.isfinite(manifest_scale) or manifest_scale <= 0.0:
        raise ValueError(f"{path}: tight_prior_scale must be finite and positive")
    if not np.isclose(
        manifest_scale,
        float(expected_tight_prior_scale),
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            f"{path}: tight_prior_scale {manifest_scale:g} does not match "
            f"--tight-prior-scale {float(expected_tight_prior_scale):g}"
        )

    normalized = dict(data)
    normalized["source_id"] = source_id
    normalized["citation"] = str(normalized["citation"]).strip()
    normalized["prior_family"] = str(normalized["prior_family"]).strip()
    normalized["tight_prior_scale"] = manifest_scale
    normalized["parameter_space"] = parameter_space
    normalized["date_checked"] = date_checked
    tight_prior_std_override_from_manifest(normalized)
    return TightPriorManifest(
        source=f"manifest:{source_id}",
        data=normalized,
    )


def resolve_tight_prior_source(args: argparse.Namespace) -> str | None:
    """Resolve the tight-prior source string and persist manifest evidence."""

    if args.validate_tight_prior_manifest_only and args.tight_prior_manifest is None:
        raise ValueError(
            "--validate-tight-prior-manifest-only requires --tight-prior-manifest"
        )
    if args.tight_prior_source is not None and args.tight_prior_manifest is not None:
        raise ValueError("--tight-prior-source and --tight-prior-manifest must not be combined")
    if args.tight_prior_manifest is None:
        return args.tight_prior_source

    manifest = load_tight_prior_manifest(
        args.tight_prior_manifest,
        expected_tight_prior_scale=float(args.tight_prior_scale),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tight_prior_manifest.json").write_text(
        json.dumps(manifest.data, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest.source


def write_tight_prior_manifest_validation(
    *,
    output_dir: Path,
    prior_source: str,
    mode: str,
) -> None:
    manifest_path = output_dir / "tight_prior_manifest.json"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest_data = json.load(handle)
    anchor_scope = manifest_data.get("anchor_scope_by_param")
    anchor_scope_map = (
        {str(key): str(value) for key, value in anchor_scope.items()}
        if isinstance(anchor_scope, dict)
        else {}
    )
    validation = {
        "status": "valid",
        "mode": mode,
        "prior_source": prior_source,
        "source_id": manifest_data["source_id"],
        "citation": manifest_data["citation"],
        "prior_family": manifest_data["prior_family"],
        "tight_prior_scale": float(manifest_data["tight_prior_scale"]),
        "parameter_space": manifest_data["parameter_space"],
        "date_checked": manifest_data["date_checked"],
        "has_raw_theta_std_by_param": (
            "raw_theta_std_by_param" in manifest_data
        ),
        "has_anchor_scope_by_param": (
            "anchor_scope_by_param" in manifest_data
        ),
        "anchor_scope_by_param": anchor_scope_map,
        "anchor_scope_counts": dict(Counter(anchor_scope_map.values())),
        "manifest_path": str(manifest_path),
        "validated_unix": time.time(),
    }
    (output_dir / "tight_prior_manifest_validation.json").write_text(
        json.dumps(validation, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _lead_field_numpy(lead_field: "torch.Tensor") -> "np.ndarray":
    arr = lead_field.detach().cpu().numpy().astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"lead field must be 2-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lead field contains non-finite values")
    return arr


def _apply_lead_field_reference(
    lead_field: "np.ndarray",
    *,
    reference: str,
) -> "np.ndarray":
    from cmc_inverse.eeg.leadfield_ops import apply_common_average_reference

    if reference == "none":
        return np.asarray(lead_field, dtype=np.float64)
    if reference == "common-average":
        return apply_common_average_reference(lead_field)
    raise ValueError(f"unknown lead-field reference {reference!r}")


def resolve_b3_lead_fields(
    *,
    args: argparse.Namespace,
    samples: list,
    n_regions: int,
) -> tuple[list["torch.Tensor"], dict[str, object] | None]:
    """Resolve the lead-field operator used by B3.

    The output list has one lead field per sample. For `fsaverage-bem` the same
    deterministic BEM operator is reused for all samples; for `sample`, each
    sample keeps its own generated operator after optional referencing.
    """

    import numpy as np
    import torch
    from cmc_inverse.eeg.leadfield_ops import scale_to_frobenius_value

    if args.lead_field_provider == "sample" and args.lead_field_scale != "none":
        raise ValueError("lead-field scaling is only defined for fsaverage-bem")
    if args.lead_field_provider == "sample" and args.bem_metadata_output is not None:
        raise ValueError("--bem-metadata-output requires --lead-field-provider fsaverage-bem")

    sample_lead_fields = [
        _apply_lead_field_reference(
            _lead_field_numpy(sample.lead_field),
            reference=str(args.lead_field_reference),
        )
        for sample in samples
    ]
    sample_norms = [float(np.linalg.norm(lead_field)) for lead_field in sample_lead_fields]
    random_reference_frobenius_norm = float(np.median(sample_norms))

    if args.lead_field_provider == "sample":
        return (
            [
                torch.as_tensor(lead_field, dtype=sample.lead_field.dtype)
                for lead_field, sample in zip(sample_lead_fields, samples, strict=True)
            ],
            {
                "lead_field_provider": "sample",
                "lead_field_reference": str(args.lead_field_reference),
                "lead_field_scale": "none",
                "random_reference_frobenius_norm": random_reference_frobenius_norm,
                "n_samples": int(len(samples)),
                "n_channels": int(sample_lead_fields[0].shape[0]),
                "n_regions": int(sample_lead_fields[0].shape[1]),
            },
        )

    from cmc_inverse.eeg.bem_leadfield import (
        BemLeadFieldSpec,
        build_fsaverage_bem_lead_field,
    )

    default_spec = BemLeadFieldSpec()
    if n_regions > len(default_spec.label_names):
        raise ValueError(
            f"fsaverage-bem default label set has {len(default_spec.label_names)} "
            f"regions, but this simulation has {n_regions}"
        )
    spec = replace(default_spec, label_names=default_spec.label_names[:n_regions])
    bem_lead_field_raw, bem_metadata = build_fsaverage_bem_lead_field(spec)
    bem_metadata["unreferenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field_raw))
    bem_lead_field = _apply_lead_field_reference(
        bem_lead_field_raw,
        reference=str(args.lead_field_reference),
    )
    bem_metadata["lead_field_provider"] = "fsaverage-bem"
    bem_metadata["lead_field_reference"] = str(args.lead_field_reference)
    bem_metadata["common_average_reference"] = args.lead_field_reference == "common-average"
    bem_metadata["referenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    if args.lead_field_scale == "match-random-median-frobenius":
        bem_metadata["scale_target"] = "random_median_frobenius"
        bem_metadata["random_reference_frobenius_norm"] = random_reference_frobenius_norm
        bem_lead_field = scale_to_frobenius_value(
            bem_lead_field,
            target_norm=random_reference_frobenius_norm,
        )
    else:
        bem_metadata["scale_target"] = "none"
    bem_metadata["lead_field_scale"] = str(args.lead_field_scale)
    bem_metadata["final_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    bem_metadata["final_column_norms"] = np.linalg.norm(bem_lead_field, axis=0).tolist()
    bem_metadata["n_channels"] = int(bem_lead_field.shape[0])
    bem_metadata["n_regions"] = int(bem_lead_field.shape[1])

    if bem_lead_field.shape[1] != n_regions:
        raise ValueError(
            f"BEM lead field has {bem_lead_field.shape[1]} regions, expected {n_regions}"
        )
    expected_n_channels = int(sample_lead_fields[0].shape[0])
    if bem_lead_field.shape[0] != expected_n_channels:
        raise ValueError(
            "BEM B3 changed the number of EEG channels: "
            f"BEM has {bem_lead_field.shape[0]} channels, but the simulation "
            f"config generated {expected_n_channels}. Use "
            "cmc_inverse/configs/bem_ladder_synthetic.yaml or another config "
            "with simulation.n_channels=64."
        )
    if args.bem_metadata_output is not None:
        args.bem_metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.bem_metadata_output.write_text(json.dumps(bem_metadata, indent=2, allow_nan=False))
    tensor_lead_field = torch.as_tensor(bem_lead_field, dtype=samples[0].lead_field.dtype)
    return [tensor_lead_field.clone() for _ in samples], bem_metadata


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    write_environment_logs(args.output_dir, args)
    tight_prior_source = resolve_tight_prior_source(args)
    if args.validate_tight_prior_manifest_only:
        assert tight_prior_source is not None
        write_tight_prior_manifest_validation(
            output_dir=args.output_dir,
            prior_source=tight_prior_source,
            mode="validate_only",
        )
        print(f"validated tight-prior manifest: {tight_prior_source}", flush=True)
        return 0
    if args.tight_prior_manifest is not None:
        assert tight_prior_source is not None
        write_tight_prior_manifest_validation(
            output_dir=args.output_dir,
            prior_source=tight_prior_source,
            mode="production",
        )
        with (args.output_dir / "tight_prior_manifest.json").open(
            encoding="utf-8"
        ) as handle:
            tight_prior_std_override = tight_prior_std_override_from_manifest(
                json.load(handle)
            )
    else:
        tight_prior_std_override = None
    progress_path = args.output_dir / "progress.jsonl"
    progress_path.write_text("")

    import numpy as np
    import torch

    from cmc_inverse.evaluation.estimable_directions import (
        complete_physical_template_vectors,
        raw_contrast_from_physical_template,
    )
    from cmc_inverse.evaluation.fisher_information import (
        compute_theta_fim_at_raw,
        theta_observable_at_raw,
        theta_raw_from_physical,
    )
    from cmc_inverse.evaluation.laplace_map import (
        PriorRegime,
        TorchGaussNewtonConfig,
        _inverse_spd,
        build_local_theta_prior,
        contrast_gaussian_summary,
        fit_torch_gauss_newton_map,
        make_contrast_row,
    )
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    cfg = load_config(str(args.config))
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.n_steps = min(int(sim_cfg.n_steps), int(args.n_steps))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, n_samples=int(args.n_samples), rng=rng)
    n_regions0 = int(samples[0].sc.shape[0])
    resolved_lead_fields, lead_field_metadata = resolve_b3_lead_fields(
        args=args,
        samples=samples,
        n_regions=n_regions0,
    )

    regimes = [PriorRegime(_REGIME_ALIASES.get(r, r)) for r in args.prior_regimes]

    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    total_jobs = int(len(samples) * len(args.snrs) * len(regimes))
    job_index = 0
    for s_idx, sample in enumerate(samples):
        sample = replace(sample, lead_field=resolved_lead_fields[int(s_idx)])
        n_regions = int(sample.sc.shape[0])
        model = InverseModel.from_config(
            cfg,
            lead_field=sample.lead_field,
            n_sim_steps=int(args.n_steps),
            dt=sim_cfg.dt,
        )
        fs = 1000.0 / float(model.simulator.dt)
        theta_true_raw = theta_raw_from_physical(sample.params.float()).reshape(-1)
        theta_true_np = theta_true_raw.detach().cpu().numpy().astype(np.float64)
        clean_target = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=theta_true_raw,
            observable=args.observable,
            n_steps=int(args.n_steps),
            band=args.band,
            fs=fs,
        ).detach()
        centered_clean_target = clean_target - clean_target.mean()
        signal_std = float(
            torch.sqrt(torch.mean(centered_clean_target * centered_clean_target))
            .detach()
            .cpu()
        )
        if not np.isfinite(signal_std) or signal_std <= 0.0:
            raise ValueError("clean observable signal standard deviation must be positive")
        templates = complete_physical_template_vectors(n_regions)

        def _predict(raw: "torch.Tensor") -> "torch.Tensor":
            return theta_observable_at_raw(
                model=model,
                sample=sample,
                theta_raw=raw,
                observable=args.observable,
                n_steps=int(args.n_steps),
                band=args.band,
                fs=fs,
            )

        for snr in args.snrs:
            noise_std = float(signal_std) / float(snr)
            if args.target_noise_mode == "noisy":
                noise_seed = (
                    int(args.target_noise_seed)
                    + 100_003 * int(s_idx)
                    + int(round(float(snr) * 1000.0))
                )
                generator = torch.Generator(device=clean_target.device)
                generator.manual_seed(noise_seed)
                target = clean_target + noise_std * torch.randn(
                    clean_target.shape,
                    generator=generator,
                    dtype=clean_target.dtype,
                    device=clean_target.device,
                )
                floor_fraction = float(args.noise_floor_min_fraction)
            else:
                noise_seed = None
                target = clean_target
                floor_fraction = 0.0
            for regime in regimes:
                prior = build_local_theta_prior(
                    n_regions=n_regions,
                    regime=regime,
                    tight_scale=float(args.tight_prior_scale),
                    tight_source=tight_prior_source,
                    tight_std_override=tight_prior_std_override,
                )
                prior_mean_t = torch.tensor(prior.mean, dtype=torch.float32)
                prior_std_t = torch.tensor(prior.std, dtype=torch.float32)
                job_index += 1
                job_t0 = time.time()
                job_base = {
                    "job_index": int(job_index),
                    "total_jobs": int(total_jobs),
                    "sample_index": int(s_idx),
                    "snr": float(snr),
                    "prior_regime": str(regime),
                    "target_noise_mode": str(args.target_noise_mode),
                    "target_noise_seed": (
                        None if noise_seed is None else int(noise_seed)
                    ),
                }
                append_jsonl(
                    progress_path,
                    {
                        **job_base,
                        "event": "job_start",
                        "elapsed_seconds": 0.0,
                        "timestamp_unix": float(job_t0),
                    },
                )
                print(
                    (
                        f"[b3] start {job_index}/{total_jobs} "
                        f"sample={s_idx} snr={float(snr):g} prior={regime}"
                    ),
                    flush=True,
                )

                def _map_progress(item: dict[str, object]) -> None:
                    append_jsonl(
                        progress_path,
                        {
                            **job_base,
                            **item,
                            "elapsed_seconds": float(time.time() - job_t0),
                            "timestamp_unix": float(time.time()),
                        },
                    )

                result = fit_torch_gauss_newton_map(
                    predict=_predict,
                    y=target,
                    noise_std=noise_std,
                    prior_mean=prior_mean_t,
                    prior_std=prior_std_t,
                    initial_theta=prior_mean_t.clone(),
                    config=TorchGaussNewtonConfig(
                        max_iter=int(args.max_iters),
                        gradient_tol=float(args.gradient_tol),
                        line_search_shrink=float(args.line_search_shrink),
                        noise_floor_min_fraction=floor_fraction,
                    ),
                    progress_callback=_map_progress,
                )
                converged = bool(result.converged)
                theta_map_np = np.asarray(result.theta_map, dtype=np.float64)
                diagnostic = {
                    "sample_index": int(s_idx),
                    "snr": float(snr),
                    "prior_regime": str(regime),
                    "prior_source": prior.source,
                    "prior_scale": float(prior.scale),
                    "objective_initial": float(result.objective_initial),
                    "objective_final": float(result.objective_final),
                    "gradient_norm": float(result.gradient_norm),
                    "gradient_tol": float(args.gradient_tol),
                    "prediction_mse": float(result.prediction_mse),
                    "noise_variance": float(result.noise_variance),
                    "target_noise_mode": str(args.target_noise_mode),
                    "target_noise_seed": (
                        None if noise_seed is None else int(noise_seed)
                    ),
                    "overfit_noise_floor_flag": bool(
                        result.overfit_noise_floor_flag
                    ),
                    "n_iter": int(result.n_iter),
                    "max_iters": int(args.max_iters),
                    "converged": converged,
                    "max_abs_raw_theta": float(np.max(np.abs(theta_map_np))),
                }
                diagnostics.append(diagnostic)
                append_jsonl(
                    progress_path,
                    {
                        **job_base,
                        "event": "map_fit_done",
                        "elapsed_seconds": float(time.time() - job_t0),
                        "gradient_norm": float(result.gradient_norm),
                        "converged": converged,
                        "n_iter": int(result.n_iter),
                        "objective_final": float(result.objective_final),
                        "prediction_mse": float(result.prediction_mse),
                        "overfit_noise_floor_flag": bool(
                            result.overfit_noise_floor_flag
                        ),
                        "timestamp_unix": float(time.time()),
                    },
                )
                print(
                    (
                        f"[b3] map-done {job_index}/{total_jobs} "
                        f"grad={float(result.gradient_norm):.3g} "
                        f"iters={int(result.n_iter)}"
                    ),
                    flush=True,
                )
                theta_map_t = torch.tensor(theta_map_np, dtype=torch.float32)
                fim_map = (
                    compute_theta_fim_at_raw(
                        model=model,
                        sample=sample,
                        theta_raw=theta_map_t,
                        observable=args.observable,
                        n_steps=int(args.n_steps),
                        band=args.band,
                        fs=fs,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                fim_map = fim_map / float(noise_std**2)
                post_precision = fim_map + prior.precision
                post_precision = 0.5 * (post_precision + post_precision.T)
                post_cov = _inverse_spd(post_precision)
                prior_cov = _inverse_spd(prior.precision)

                theta_map_grid = theta_map_np.reshape(n_regions, -1)
                contrasts: list[tuple[str, str, str, np.ndarray, str]] = []
                for name in _NAMED_CONTRASTS:
                    c = raw_contrast_from_physical_template(
                        theta_map_grid, templates[name]
                    )
                    contrasts.append(
                        (
                            name,
                            "named_balance",
                            "named_blind",
                            c,
                            "raw_theta_delta_physical",
                        )
                    )
                eigvals, eigvecs = np.linalg.eigh(0.5 * (fim_map + fim_map.T))
                lead = eigvecs[:, -1].astype(np.float64)
                sign_idx = int(np.argmax(np.abs(lead)))
                if lead[sign_idx] < 0.0:
                    lead = -lead
                contrasts.append(
                    (
                        "eigenmode_0",
                        "fisher_eigenmode",
                        "eigenmode_positive_control",
                        lead,
                        "raw_theta_eigenmode",
                    )
                )

                for cname, ckind, ctype, c, coord in contrasts:
                    summ = contrast_gaussian_summary(
                        contrast=c,
                        prior_mean=prior.mean,
                        prior_covariance=prior_cov,
                        posterior_mean=theta_map_np,
                        posterior_covariance=post_cov,
                        truth=theta_true_np,
                    )
                    contraction = float(summ.contraction_ratio)
                    if not converged:
                        verdict = "map_not_converged"
                    elif ctype == "eigenmode_positive_control":
                        verdict = "data_supported" if contraction < 0.5 else "control_failed"
                    elif regime == PriorRegime.TIGHT_DCM_REALISTIC:
                        verdict = (
                            "prior_dominated_tight_narrow_but_empty"
                            if contraction > 0.9
                            else "data_supported"
                        )
                    else:
                        verdict = (
                            "calibrated_uninformative"
                            if contraction > 0.9
                            else "data_supported"
                        )
                    rows.append(
                        make_contrast_row(
                            method="b3_laplace_map",
                            operator=str(args.lead_field_provider),
                            lead_field_reference=str(args.lead_field_reference),
                            lead_field_scale=str(args.lead_field_scale),
                            snr=float(snr),
                            sample_index=int(s_idx),
                            contrast=cname,
                            contrast_kind=ckind,
                            control_type=ctype,
                            coordinate_system=coord,
                            prior_regime=str(regime),
                            prior_source=prior.source,
                            prior_scale=float(prior.scale),
                            certificate_contraction_ratio=contraction,
                            posterior_contraction_ratio=contraction,
                            prior_sd=float(summ.prior_sd),
                            posterior_sd=float(summ.posterior_sd),
                            truth_z_score=float(summ.truth_z_score),
                            posterior_shape_flag="gaussian_laplace",
                            verdict=verdict,
                            map_converged=converged,
                            map_gradient_norm=float(result.gradient_norm),
                        )
                    )
                append_jsonl(
                    progress_path,
                    {
                        **job_base,
                        "event": "job_done",
                        "elapsed_seconds": float(time.time() - job_t0),
                        "n_rows_total": int(len(rows)),
                        "gradient_norm": float(result.gradient_norm),
                        "converged": converged,
                        "overfit_noise_floor_flag": bool(
                            result.overfit_noise_floor_flag
                        ),
                        "timestamp_unix": float(time.time()),
                    },
                )
                print(
                    (
                        f"[b3] done {job_index}/{total_jobs} "
                        f"elapsed={float(time.time() - job_t0):.1f}s "
                        f"rows={len(rows)}"
                    ),
                    flush=True,
                )

    write_rows_csv(args.output_dir / "b3_laplace_map_contrast_rows.csv", rows)
    (args.output_dir / "map_diagnostics.jsonl").write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in diagnostics) + "\n"
    )
    counts = Counter(
        (str(r["prior_regime"]), float(r["snr"]), str(r["control_type"])) for r in rows
    )
    summary = {
        "n_samples": int(args.n_samples),
        "snrs": [float(s) for s in args.snrs],
        "prior_regimes": [str(r) for r in regimes],
        "lead_field_provider": str(args.lead_field_provider),
        "lead_field_reference": str(args.lead_field_reference),
        "lead_field_scale": str(args.lead_field_scale),
        "lead_field_metadata": lead_field_metadata,
        "n_rows": len(rows),
        "counts_by_regime_snr_controltype": {
            f"{a}|{b}|{c}": n for (a, b, c), n in counts.items()
        },
    }
    (args.output_dir / "b3_laplace_map_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    append_jsonl(
        progress_path,
        {
            "event": "run_complete",
            "n_rows": int(len(rows)),
            "timestamp_unix": float(time.time()),
        },
    )
    print(f"wrote {args.output_dir} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
