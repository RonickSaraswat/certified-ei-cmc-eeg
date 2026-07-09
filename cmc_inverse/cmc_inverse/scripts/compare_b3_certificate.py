"""Compare target-only certificate contractions with B3 Laplace-MAP contractions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

_DEFAULT_CONTRASTS = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)
_CONTRAST_PARAM_NAMES = {
    "global_H_e_minus_H_i": ("H_e", "H_i"),
    "global_tau_e_minus_tau_i": ("tau_e", "tau_i"),
    # Mirrors complete_physical_template_vectors: E->I indices (7, 9, 12)
    # minus I->E indices (4, 8, 11), mapped to local raw-theta names.
    "global_E_to_I_minus_I_to_E_gains": (
        "g3",
        "g5",
        "g8",
        "g0",
        "g4",
        "g7",
    ),
}
_CONTRAST_PARAM_SIGNED_WEIGHTS = {
    "global_H_e_minus_H_i": {"H_e": 1.0, "H_i": -1.0},
    "global_tau_e_minus_tau_i": {"tau_e": 1.0, "tau_i": -1.0},
    # Mirrors complete_physical_template_vectors: E->I indices (7, 9, 12)
    # minus I->E indices (4, 8, 11), mapped to local raw-theta names.
    "global_E_to_I_minus_I_to_E_gains": {
        "g3": 1.0,
        "g5": 1.0,
        "g8": 1.0,
        "g0": -1.0,
        "g4": -1.0,
        "g7": -1.0,
    },
}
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
    "date_checked",
    "prior_family",
    "tight_prior_scale",
    "parameter_space",
)
_PLACEHOLDER_FRAGMENTS = (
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


def _parse_contrasts(value: str) -> list[str]:
    contrasts = [item.strip() for item in value.split(",") if item.strip()]
    if not contrasts:
        raise argparse.ArgumentTypeError("expected at least one contrast")
    return contrasts


def _positive_float_arg(value: str) -> float:
    try:
        out = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive finite float, got {value!r}"
        ) from exc
    if not math.isfinite(out) or out <= 0.0:
        raise argparse.ArgumentTypeError(
            f"expected a positive finite float, got {value!r}"
        )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", required=True, type=Path)
    parser.add_argument("--b3-dir", required=True, type=Path)
    parser.add_argument(
        "--tight-b3-dir",
        type=Path,
        default=None,
        help=(
            "Optional separate B3 output directory containing tight-prior rows. "
            "Use this after a tight-only retry; rows from this directory override "
            "tight-regime rows in --b3-dir."
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--snr", required=True, type=float)
    parser.add_argument(
        "--contrasts",
        type=_parse_contrasts,
        default=list(_DEFAULT_CONTRASTS),
        help="Comma-separated named contrasts to compare.",
    )
    parser.add_argument("--matched-regime", default="matched_simulator")
    parser.add_argument("--tight-regime", default="tight_dcm_realistic")
    parser.add_argument("--blind-threshold", type=float, default=0.95)
    parser.add_argument(
        "--empirical-csd-residual-std",
        type=_positive_float_arg,
        default=None,
        help=(
            "Optional empirical residual standard deviation measured in the same "
            "flattened CSD-observable coordinates as the certificate and B3 "
            "likelihood. This reports the equivalent SNR; it does not change rows."
        ),
    )
    parser.add_argument(
        "--require-shared-sigma",
        action="store_true",
        help=(
            "Fail unless the certificate target-only noise_std and B3 MAP "
            "noise_std match within --shared-sigma-atol/--shared-sigma-rtol."
        ),
    )
    parser.add_argument("--shared-sigma-atol", type=float, default=1e-9)
    parser.add_argument("--shared-sigma-rtol", type=float, default=1e-6)
    parser.add_argument(
        "--require-tight-converged",
        action="store_true",
        help="Fail if any compared tight-prior B3 row is missing or not converged.",
    )
    parser.add_argument(
        "--require-tight-prior-anchored",
        action="store_true",
        help=(
            "Fail if any compared tight-prior B3 row uses a placeholder or missing "
            "prior_source. This is required before field-facing false-confidence claims."
        ),
    )
    parser.add_argument(
        "--require-tight-contrast-dcm-anchored",
        action="store_true",
        help=(
            "Fail if any named contrast row is not fully dcm_spm_cmc-scoped under "
            "the tight-prior manifest. Eigenmode controls are ignored. Use this "
            "for DCM-anchored manuscript tables that must exclude sensitivity rows."
        ),
    )
    return parser.parse_args(argv)


def _as_float(value: object, *, field: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric, got {value!r}") from exc
    if not (out == out and abs(out) < float("inf")):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return out


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"expected boolean-like value, got {value!r}")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows


def _snr_matches(value: object, target: float) -> bool:
    return math.isclose(
        _as_float(value, field="snr"),
        target,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def _median(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot take the median of an empty list")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _append_positive_float(
    values: list[float],
    value: object,
    *,
    field: str,
) -> None:
    number = _as_float(value, field=field)
    if number <= 0.0:
        raise ValueError(f"{field} must be positive, got {number!r}")
    values.append(number)


def _certificate_noise_metadata(
    certificate: dict[str, Any],
    *,
    snr: float,
) -> dict[str, object]:
    noise_stds: list[float] = []
    signal_stds: list[float] = []
    source = ""

    summary_keys = (
        "complete_template_scale0_contraction_summary",
        "eigenmode_target_only_summary",
    )
    for key in summary_keys:
        rows = certificate.get(key, [])
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            if "snr" not in item or not _snr_matches(item["snr"], snr):
                continue
            if "noise_std_median" in item:
                _append_positive_float(
                    noise_stds,
                    item["noise_std_median"],
                    field=f"{key}.noise_std_median",
                )
            if "observable_signal_std_median" in item:
                _append_positive_float(
                    signal_stds,
                    item["observable_signal_std_median"],
                    field=f"{key}.observable_signal_std_median",
                )
    if noise_stds or signal_stds:
        source = "summary_medians"

    if not noise_stds or not signal_stds:
        sample_summaries = certificate.get("sample_summaries", [])
        if isinstance(sample_summaries, list):
            for item in sample_summaries:
                if not isinstance(item, dict):
                    continue
                sample_snrs = item.get("snrs", [])
                sample_noise_stds = item.get("noise_stds", [])
                if not isinstance(sample_snrs, list) or not isinstance(
                    sample_noise_stds,
                    list,
                ):
                    continue
                for idx, sample_snr in enumerate(sample_snrs):
                    if not _snr_matches(sample_snr, snr):
                        continue
                    if idx < len(sample_noise_stds):
                        _append_positive_float(
                            noise_stds,
                            sample_noise_stds[idx],
                            field="sample_summaries.noise_stds",
                        )
                    if "observable_signal_std" in item:
                        _append_positive_float(
                            signal_stds,
                            item["observable_signal_std"],
                            field="sample_summaries.observable_signal_std",
                        )
            if noise_stds or signal_stds:
                source = source or "sample_summaries"

    return {
        "target_only_noise_std": "" if not noise_stds else _median(noise_stds),
        "target_only_observable_signal_std": (
            "" if not signal_stds else _median(signal_stds)
        ),
        "target_only_noise_source": source,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        rows.append(item)
    return rows


def _b3_noise_metadata(
    b3_dir: Path,
    *,
    snr: float,
    matched_regime: str,
) -> dict[str, object]:
    diagnostics = _load_jsonl(b3_dir / "map_diagnostics.jsonl")
    noise_stds: list[float] = []
    for item in diagnostics:
        if "snr" in item and not _snr_matches(item["snr"], snr):
            continue
        prior_regime = item.get("prior_regime")
        if prior_regime is not None and str(prior_regime) != matched_regime:
            continue
        if "noise_std" in item:
            _append_positive_float(noise_stds, item["noise_std"], field="noise_std")
            continue
        if "noise_variance" in item:
            variance = _as_float(item["noise_variance"], field="noise_variance")
            if variance <= 0.0:
                raise ValueError(f"noise_variance must be positive, got {variance!r}")
            noise_stds.append(math.sqrt(variance))

    return {
        "b3_noise_std": "" if not noise_stds else _median(noise_stds),
        "b3_noise_source": "map_diagnostics.jsonl" if noise_stds else "",
    }


def _noise_metadata(args: argparse.Namespace, certificate: dict[str, Any]) -> dict[str, object]:
    metadata = {
        **_certificate_noise_metadata(certificate, snr=args.snr),
        **_b3_noise_metadata(
            args.b3_dir,
            snr=args.snr,
            matched_regime=args.matched_regime,
        ),
    }
    target_noise = metadata["target_only_noise_std"]
    b3_noise = metadata["b3_noise_std"]
    if target_noise == "":
        status = "missing_target_only_noise"
        abs_diff: object = ""
        rel_diff: object = ""
    elif b3_noise == "":
        status = "missing_b3_noise"
        abs_diff = ""
        rel_diff = ""
    else:
        target = float(target_noise)
        b3 = float(b3_noise)
        abs_diff = abs(target - b3)
        rel_diff = abs_diff / max(abs(target), 1e-300)
        status = (
            "matched"
            if math.isclose(
                target,
                b3,
                rel_tol=args.shared_sigma_rtol,
                abs_tol=args.shared_sigma_atol,
            )
            else "mismatched"
        )

    empirical_std = args.empirical_csd_residual_std
    signal_std = metadata["target_only_observable_signal_std"]
    empirical_equivalent_snr: object = ""
    run_noise_to_empirical_noise_ratio: object = ""
    if empirical_std is not None:
        if signal_std == "":
            raise SystemExit(
                "--empirical-csd-residual-std requires certificate "
                "observable_signal_std metadata"
            )
        empirical_equivalent_snr = float(signal_std) / empirical_std
        if target_noise != "":
            run_noise_to_empirical_noise_ratio = float(target_noise) / empirical_std

    return {
        **metadata,
        "shared_sigma_status": status,
        "shared_sigma_abs_diff": abs_diff,
        "shared_sigma_rel_diff": rel_diff,
        "shared_sigma_atol": args.shared_sigma_atol,
        "shared_sigma_rtol": args.shared_sigma_rtol,
        "empirical_csd_residual_std": "" if empirical_std is None else empirical_std,
        "empirical_equivalent_snr": empirical_equivalent_snr,
        "run_noise_to_empirical_noise_ratio": run_noise_to_empirical_noise_ratio,
    }


def _certificate_named_index(
    certificate: dict[str, Any],
    *,
    snr: float,
) -> dict[str, dict[str, Any]]:
    rows = certificate.get("complete_template_scale0_contraction_summary")
    if not isinstance(rows, list):
        raise ValueError("certificate is missing complete_template_scale0_contraction_summary")

    out: dict[str, dict[str, Any]] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        if _as_float(item.get("snr"), field="snr") != snr:
            continue
        if _as_float(item.get("confounder_prior_scale"), field="confounder_prior_scale") != 0.0:
            continue
        contrast = str(item.get("contrast"))
        out[contrast] = item
    return out


def _certificate_eigenmode0(
    certificate: dict[str, Any],
    *,
    snr: float,
) -> dict[str, Any]:
    rows = certificate.get("eigenmode_target_only_summary")
    if not isinstance(rows, list):
        raise ValueError("certificate is missing eigenmode_target_only_summary")

    for item in rows:
        if not isinstance(item, dict):
            continue
        if _as_float(item.get("snr"), field="snr") != snr:
            continue
        # The certificate names eigenmodes 1..N; B3 names the leading mode
        # eigenmode_0. This explicit conversion prevents an off-by-one hidden
        # in report generation.
        if int(item.get("mode_rank")) == 1:
            return item
    raise SystemExit(f"missing certificate row for eigenmode_0 at snr={snr:g}")


def _eigenmode_count_line(
    certificate: dict[str, Any],
    *,
    snr: float,
    threshold: float,
) -> str:
    rows = certificate.get("eigenmode_target_only_counts", [])
    if not isinstance(rows, list):
        return "not available"
    for item in rows:
        if not isinstance(item, dict):
            continue
        if _as_float(item.get("snr"), field="snr") != snr:
            continue
        if _as_float(item.get("contraction_threshold"), field="contraction_threshold") != threshold:
            continue
        below = int(item["n_modes_below_threshold"])
        total = int(item["n_modes_tested"])
        return f"{below}/{total}"
    return "not available"


def _b3_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        contrast = row.get("contrast")
        prior_regime = row.get("prior_regime")
        if contrast is None or prior_regime is None:
            raise ValueError("B3 CSV rows must contain contrast and prior_regime")
        out[(contrast, prior_regime)] = row
    return out


def _merge_optional_tight_rows(
    *,
    base_rows: list[dict[str, str]],
    tight_rows: list[dict[str, str]] | None,
    tight_regime: str,
) -> list[dict[str, str]]:
    if tight_rows is None:
        return list(base_rows)

    merged = [row for row in base_rows if row.get("prior_regime") != tight_regime]
    merged.extend(row for row in tight_rows if row.get("prior_regime") == tight_regime)
    return merged


def _tight_status(row: dict[str, str] | None) -> str:
    if row is None:
        return "missing"
    return "converged" if _as_bool(row["map_converged"]) else "not_converged"


def _row_source(row: dict[str, str] | None) -> str:
    if row is None:
        return ""
    return str(row.get("prior_source", ""))


def _row_scale(row: dict[str, str] | None) -> object:
    if row is None or row.get("prior_scale", "") == "":
        return ""
    return _as_float(row["prior_scale"], field="prior_scale")


def _interpret(
    *,
    contrast: str,
    target_only: float,
    matched_b3: float,
    blind_threshold: float,
) -> str:
    if contrast == "eigenmode_0":
        return "positive_control_supported" if matched_b3 < blind_threshold else "positive_control_failed"

    certificate_blind = target_only >= blind_threshold
    matched_blind = matched_b3 >= blind_threshold
    if certificate_blind and matched_blind:
        return "blind_in_certificate_and_matched_b3"
    if certificate_blind and not matched_blind:
        return "blind_in_certificate_but_supported_in_matched_b3"
    if not certificate_blind and not matched_blind:
        return "supported_in_certificate_and_matched_b3"
    return "supported_in_certificate_but_blind_in_matched_b3"


def _certificate_metadata(certificate: dict[str, Any]) -> dict[str, object]:
    keys = [
        "config",
        "seed",
        "n_anatomies",
        "n_steps",
        "observable",
        "band",
        "lead_field_provider",
        "lead_field_reference",
        "lead_field_scale",
    ]
    return {key: certificate[key] for key in keys if key in certificate}


def _make_rows(
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], str, dict[str, object], dict[str, object]]:
    certificate = _load_json(args.certificate)
    noise_metadata = _noise_metadata(args, certificate)
    b3_rows = _load_csv_rows(args.b3_dir / "b3_laplace_map_contrast_rows.csv")
    tight_rows = (
        _load_csv_rows(args.tight_b3_dir / "b3_laplace_map_contrast_rows.csv")
        if args.tight_b3_dir is not None
        else None
    )
    cert_named = _certificate_named_index(certificate, snr=args.snr)
    cert_eigen = _certificate_eigenmode0(certificate, snr=args.snr)
    b3_by_key = _b3_index(
        _merge_optional_tight_rows(
            base_rows=b3_rows,
            tight_rows=tight_rows,
            tight_regime=args.tight_regime,
        )
    )

    rows: list[dict[str, object]] = []
    for contrast in [*args.contrasts, "eigenmode_0"]:
        if contrast == "eigenmode_0":
            target_only = _as_float(
                cert_eigen["contraction_ratio_median"],
                field="eigenmode contraction_ratio_median",
            )
            target_prior_sd = float(cert_eigen["prior_variance_median"]) ** 0.5
            target_posterior_sd = float(cert_eigen["posterior_variance_median"]) ** 0.5
        else:
            cert_row = cert_named.get(contrast)
            if cert_row is None:
                raise SystemExit(f"missing certificate row for {contrast} at snr={args.snr:g}")
            target_only = _as_float(
                cert_row["contraction_ratio_median"],
                field=f"{contrast} contraction_ratio_median",
            )
            target_prior_sd = _as_float(
                cert_row["prior_sd_delta_median"],
                field=f"{contrast} prior_sd_delta_median",
            )
            target_posterior_sd = _as_float(
                cert_row["posterior_sd_delta_median"],
                field=f"{contrast} posterior_sd_delta_median",
            )

        matched_row = b3_by_key.get((contrast, args.matched_regime))
        if matched_row is None:
            raise SystemExit(
                f"missing B3 row for {contrast} prior_regime={args.matched_regime}"
            )
        matched_contraction = _as_float(
            matched_row["posterior_contraction_ratio"],
            field=f"{contrast} matched B3 posterior_contraction_ratio",
        )
        tight_row = b3_by_key.get((contrast, args.tight_regime))
        tight_contraction = (
            _as_float(
                tight_row["posterior_contraction_ratio"],
                field=f"{contrast} tight B3 posterior_contraction_ratio",
            )
            if tight_row is not None
            else None
        )

        rows.append(
            {
                "contrast": contrast,
                "snr": args.snr,
                "target_only_contraction": target_only,
                "target_only_prior_sd": target_prior_sd,
                "target_only_posterior_sd": target_posterior_sd,
                "matched_b3_contraction": matched_contraction,
                "matched_b3_prior_sd": _as_float(
                    matched_row["prior_sd"],
                    field=f"{contrast} matched B3 prior_sd",
                ),
                "matched_b3_posterior_sd": _as_float(
                    matched_row["posterior_sd"],
                    field=f"{contrast} matched B3 posterior_sd",
                ),
                "matched_b3_converged": _as_bool(matched_row["map_converged"]),
                "matched_b3_verdict": matched_row.get("verdict", ""),
                "matched_b3_prior_source": _row_source(matched_row),
                "matched_b3_prior_scale": _row_scale(matched_row),
                "tight_b3_contraction": "" if tight_contraction is None else tight_contraction,
                "tight_b3_status": _tight_status(tight_row),
                "tight_b3_prior_source": _row_source(tight_row),
                "tight_b3_prior_scale": _row_scale(tight_row),
                "interpretation": _interpret(
                    contrast=contrast,
                    target_only=target_only,
                    matched_b3=matched_contraction,
                    blind_threshold=args.blind_threshold,
                ),
                **noise_metadata,
            }
        )

    return (
        rows,
        _eigenmode_count_line(
            certificate,
            snr=args.snr,
            threshold=args.blind_threshold,
        ),
        _certificate_metadata(certificate),
        noise_metadata,
    )


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_number(value: object) -> str:
    if value == "":
        return ""
    number = float(value)
    if number == 0.0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 1e4:
        return f"{number:.4g}"
    return f"{number:.4f}".rstrip("0").rstrip(".")


def _format_width_number(value: object) -> str:
    number = float(value)
    if number == 0.0:
        return "0"
    return f"{number:.6f}".rstrip("0").rstrip(".")


def _format_optional_width_number(value: object) -> str:
    if value == "":
        return ""
    return _format_width_number(value)


def _format_tight_cell(row: dict[str, object]) -> str:
    status = str(row["tight_b3_status"])
    contraction = row["tight_b3_contraction"]
    if contraction == "":
        return status
    return f"{_format_number(contraction)} ({status})"


def _require_tight_converged(rows: list[dict[str, object]]) -> None:
    for row in rows:
        status = str(row["tight_b3_status"])
        if status != "converged":
            raise SystemExit(
                f"tight B3 row is not converged for {row['contrast']}: status={status}"
            )


def _manifest_string(
    manifest: dict[str, object],
    *,
    field: str,
    path: Path,
) -> str:
    value = manifest.get(field)
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"tight-prior manifest {path} has invalid {field!r}")
    out = value.strip()
    lowered = out.lower()
    if any(fragment in lowered for fragment in _PLACEHOLDER_FRAGMENTS):
        raise SystemExit(
            f"tight-prior manifest {path} contains placeholder {field!r}: {out!r}"
        )
    return out


def _manifest_iso_date(
    manifest: dict[str, object],
    *,
    field: str,
    path: Path,
) -> str:
    value = _manifest_string(manifest, field=field, path=path)
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(
            f"tight-prior manifest {path} field {field!r} must be a real "
            f"ISO date YYYY-MM-DD, got {value!r}"
        ) from exc
    if parsed.isoformat() != value:
        raise SystemExit(
            f"tight-prior manifest {path} field {field!r} must be a real "
            f"ISO date YYYY-MM-DD, got {value!r}"
        )
    return value


def _manifest_raw_theta_std_by_param(
    manifest: dict[str, object],
    *,
    path: Path,
) -> dict[str, float] | None:
    prior_family = _manifest_string(manifest, field="prior_family", path=path)
    if prior_family != "raw_theta_gaussian_diag":
        return None
    widths = manifest.get("raw_theta_std_by_param")
    if not isinstance(widths, dict):
        raise SystemExit(
            f"tight-prior manifest {path} raw_theta_gaussian_diag requires "
            "raw_theta_std_by_param"
        )
    keys = set(widths)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise SystemExit(
            f"tight-prior manifest {path} raw_theta_std_by_param must contain "
            f"exactly {list(_RAW_THETA_PARAM_NAMES)}; "
            f"missing={missing}, extra={extra}"
        )
    out: dict[str, float] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        value = _as_float(
            widths[name],
            field=f"{path} raw_theta_std_by_param[{name}]",
        )
        if value <= 0.0:
            raise SystemExit(
                f"tight-prior manifest {path} raw_theta_std_by_param[{name}] "
                "must be positive"
            )
        out[name] = value
    return out


def _manifest_raw_theta_std_source_by_param(
    manifest: dict[str, object],
    *,
    path: Path,
) -> dict[str, str] | None:
    prior_family = _manifest_string(manifest, field="prior_family", path=path)
    if prior_family != "raw_theta_gaussian_diag":
        return None
    sources = manifest.get("raw_theta_std_source_by_param")
    if not isinstance(sources, dict):
        raise SystemExit(
            f"tight-prior manifest {path} raw_theta_gaussian_diag requires "
            "raw_theta_std_source_by_param"
        )
    keys = set(sources)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise SystemExit(
            f"tight-prior manifest {path} raw_theta_std_source_by_param must "
            f"contain exactly {list(_RAW_THETA_PARAM_NAMES)}; "
            f"missing={missing}, extra={extra}"
        )
    out: dict[str, str] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        value = sources[name]
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                f"tight-prior manifest {path} "
                f"raw_theta_std_source_by_param[{name}] must be a non-empty string"
            )
        source = value.strip()
        lowered = source.lower()
        if any(fragment in lowered for fragment in _PLACEHOLDER_FRAGMENTS):
            raise SystemExit(
                f"tight-prior manifest {path} "
                f"raw_theta_std_source_by_param[{name}] must not be a placeholder"
            )
        out[name] = source
    return out


def _manifest_anchor_scope_by_param(
    manifest: dict[str, object],
    *,
    path: Path,
) -> dict[str, str] | None:
    prior_family = _manifest_string(manifest, field="prior_family", path=path)
    if prior_family != "raw_theta_gaussian_diag":
        return None
    scopes = manifest.get("anchor_scope_by_param")
    if not isinstance(scopes, dict):
        raise SystemExit(
            f"tight-prior manifest {path} raw_theta_gaussian_diag requires "
            "anchor_scope_by_param"
        )
    keys = set(scopes)
    expected = set(_RAW_THETA_PARAM_NAMES)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise SystemExit(
            f"tight-prior manifest {path} anchor_scope_by_param must contain "
            f"exactly {list(_RAW_THETA_PARAM_NAMES)}; "
            f"missing={missing}, extra={extra}"
        )
    out: dict[str, str] = {}
    for name in _RAW_THETA_PARAM_NAMES:
        value = scopes[name]
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                f"tight-prior manifest {path} "
                f"anchor_scope_by_param[{name}] must be a non-empty string"
            )
        scope = value.strip()
        if scope not in _ANCHOR_SCOPE_VALUES:
            raise SystemExit(
                f"tight-prior manifest {path} "
                f"anchor_scope_by_param[{name}] must be one of "
                f"{list(_ANCHOR_SCOPE_VALUES)}, got {scope!r}"
            )
        if (
            name in _PARAMS_NOT_DIRECTLY_SPM_CMC_ANCHORED
            and scope == "dcm_spm_cmc"
        ):
            raise SystemExit(
                f"tight-prior manifest {path} anchor_scope_by_param[{name}] "
                "cannot be 'dcm_spm_cmc'; current SPM CMC source audit does "
                "not directly anchor H widths"
            )
        out[name] = scope
    return out


def _load_tight_prior_manifest(directory: Path) -> dict[str, object]:
    path = directory / "tight_prior_manifest.json"
    if not path.exists():
        raise SystemExit(f"tight-prior manifest is required at {path}")
    try:
        manifest = _load_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"could not read tight-prior manifest {path}: {exc}") from exc
    missing = [
        field
        for field in _TIGHT_PRIOR_MANIFEST_REQUIRED_FIELDS
        if field not in manifest
    ]
    if missing:
        raise SystemExit(f"tight-prior manifest {path} is missing fields {missing}")
    _manifest_string(manifest, field="source_id", path=path)
    _manifest_string(manifest, field="citation", path=path)
    manifest["date_checked"] = _manifest_iso_date(
        manifest,
        field="date_checked",
        path=path,
    )
    _manifest_string(manifest, field="prior_family", path=path)
    parameter_space = _manifest_string(manifest, field="parameter_space", path=path)
    if parameter_space != "raw_theta":
        raise SystemExit(
            f"tight-prior manifest {path} parameter_space must be 'raw_theta', "
            f"got {parameter_space!r}"
        )
    _as_float(
        manifest["tight_prior_scale"],
        field=f"{path} tight_prior_scale",
    )
    widths = _manifest_raw_theta_std_by_param(manifest, path=path)
    if widths is not None:
        manifest["raw_theta_std_by_param"] = widths
    sources = _manifest_raw_theta_std_source_by_param(manifest, path=path)
    if sources is not None:
        manifest["raw_theta_std_source_by_param"] = sources
    scopes = _manifest_anchor_scope_by_param(manifest, path=path)
    if scopes is not None:
        manifest["anchor_scope_by_param"] = scopes
    return manifest


def _load_optional_tight_prior_manifest(directory: Path | None) -> dict[str, object] | None:
    if directory is None:
        return None
    path = directory / "tight_prior_manifest.json"
    if not path.exists():
        return None
    return _load_tight_prior_manifest(directory)


def _require_tight_prior_anchored(
    rows: list[dict[str, object]],
    *,
    tight_prior_dir: Path,
) -> None:
    for row in rows:
        source = str(row["tight_b3_prior_source"])
        if not source or "placeholder" in source or "requires_source" in source:
            raise SystemExit(
                f"tight B3 prior is not anchored for {row['contrast']}: prior_source={source!r}"
            )
        if not source.startswith("manifest:"):
            raise SystemExit(
                "tight B3 prior source must start with 'manifest:' for "
                f"{row['contrast']}: prior_source={source!r}"
            )

    manifest_path = tight_prior_dir / "tight_prior_manifest.json"
    manifest = _load_tight_prior_manifest(tight_prior_dir)
    manifest_source = (
        "manifest:"
        + _manifest_string(manifest, field="source_id", path=manifest_path)
    )
    manifest_scale = _as_float(
        manifest["tight_prior_scale"],
        field=f"{manifest_path} tight_prior_scale",
    )
    for row in rows:
        source = str(row["tight_b3_prior_source"])
        if source != manifest_source:
            raise SystemExit(
                "manifest source_id does not match tight B3 prior source for "
                f"{row['contrast']}: manifest={manifest_source!r}, row={source!r}"
            )
        row_scale = _as_float(
            row["tight_b3_prior_scale"],
            field=f"{row['contrast']} tight_b3_prior_scale",
        )
        if abs(row_scale - manifest_scale) > max(1e-12, 1e-12 * abs(manifest_scale)):
            raise SystemExit(
                "manifest tight_prior_scale does not match tight B3 prior scale for "
                f"{row['contrast']}: manifest={manifest_scale:g}, row={row_scale:g}"
            )


def _tight_prior_manifest_markdown_lines(
    *,
    manifest: dict[str, object] | None,
    manifest_path: Path,
) -> list[str]:
    if manifest is None:
        return ["Not available in the supplied B3 output directory.", ""]
    widths = _manifest_raw_theta_std_by_param(manifest, path=manifest_path)
    sources = _manifest_raw_theta_std_source_by_param(
        manifest,
        path=manifest_path,
    )
    scopes = _manifest_anchor_scope_by_param(
        manifest,
        path=manifest_path,
    )
    lines = [
        f"- `source_id`: `{_manifest_string(manifest, field='source_id', path=manifest_path)}`",
        f"- `citation`: `{_manifest_string(manifest, field='citation', path=manifest_path)}`",
        f"- `date_checked`: `{_manifest_iso_date(manifest, field='date_checked', path=manifest_path)}`",
        f"- `prior_family`: `{_manifest_string(manifest, field='prior_family', path=manifest_path)}`",
        f"- `parameter_space`: `{_manifest_string(manifest, field='parameter_space', path=manifest_path)}`",
        f"- `tight_prior_scale`: `{_format_number(manifest['tight_prior_scale'])}`",
    ]
    if widths is not None:
        formatted = ", ".join(
            f"`{name}`: `{_format_width_number(widths[name])}`"
            for name in _RAW_THETA_PARAM_NAMES
        )
        lines.append(f"- `raw_theta_std_by_param`: {formatted}")
    if sources is not None:
        formatted_sources = ", ".join(
            f"`{name}`: `{sources[name]}`"
            for name in _RAW_THETA_PARAM_NAMES
        )
        lines.append(f"- `raw_theta_std_source_by_param`: {formatted_sources}")
    if scopes is not None:
        formatted_scopes = ", ".join(
            f"`{name}`: `{scopes[name]}`"
            for name in _RAW_THETA_PARAM_NAMES
        )
        lines.append(f"- `anchor_scope_by_param`: {formatted_scopes}")
    lines.extend(
        [
            f"- manifest path: `{manifest_path}`",
            "",
        ]
    )
    return [
        *lines,
    ]


def _observable_noise_markdown_lines(noise_metadata: dict[str, object]) -> list[str]:
    return [
        "- `observable_signal_std`: "
        f"`{_format_optional_width_number(noise_metadata['target_only_observable_signal_std'])}`",
        "- `target_only_noise_std`: "
        f"`{_format_optional_width_number(noise_metadata['target_only_noise_std'])}`",
        "- `b3_noise_std`: "
        f"`{_format_optional_width_number(noise_metadata['b3_noise_std'])}`",
        "- `shared_sigma_status`: "
        f"`{noise_metadata['shared_sigma_status']}`",
        "- `shared_sigma_abs_diff`: "
        f"`{_format_optional_width_number(noise_metadata['shared_sigma_abs_diff'])}`",
        "- `shared_sigma_rel_diff`: "
        f"`{_format_optional_width_number(noise_metadata['shared_sigma_rel_diff'])}`",
        "- `target_only_noise_source`: "
        f"`{noise_metadata['target_only_noise_source']}`",
        "- `b3_noise_source`: "
        f"`{noise_metadata['b3_noise_source']}`",
        "",
    ]


def _empirical_anchor_markdown_lines(noise_metadata: dict[str, object]) -> list[str]:
    if noise_metadata["empirical_csd_residual_std"] == "":
        return [
            "## Empirical CSD Residual Anchor",
            "",
            "Not supplied. The report audits the run sigma, but it does not yet "
            "convert that sigma to a real-data CSD residual scale.",
            "",
        ]
    return [
        "## Empirical CSD Residual Anchor",
        "",
        "The empirical residual must be measured in the same flattened observable "
        "CSD space used by the certificate likelihood, not in time-domain EEG units.",
        "",
        "- `empirical_csd_residual_std`: "
        f"`{_format_width_number(noise_metadata['empirical_csd_residual_std'])}`",
        "- `empirical_equivalent_snr`: "
        f"`{_format_width_number(noise_metadata['empirical_equivalent_snr'])}`",
        "- `run_noise_to_empirical_noise_ratio`: "
        f"`{_format_width_number(noise_metadata['run_noise_to_empirical_noise_ratio'])}`",
        "",
    ]


def _manifest_metadata_fields(
    *,
    manifest: dict[str, object] | None,
    manifest_path: Path,
) -> dict[str, object]:
    if manifest is None:
        return {
            "tight_prior_manifest_source_id": "",
            "tight_prior_manifest_citation": "",
            "tight_prior_manifest_date_checked": "",
            "tight_prior_manifest_prior_family": "",
            "tight_prior_manifest_parameter_space": "",
            "tight_prior_manifest_raw_theta_std_by_param": "",
            "tight_prior_manifest_raw_theta_std_source_by_param": "",
            "tight_prior_manifest_anchor_scope_by_param": "",
            "tight_prior_manifest_scale": "",
            "tight_prior_manifest_path": "",
        }
    widths = _manifest_raw_theta_std_by_param(manifest, path=manifest_path)
    sources = _manifest_raw_theta_std_source_by_param(
        manifest,
        path=manifest_path,
    )
    scopes = _manifest_anchor_scope_by_param(
        manifest,
        path=manifest_path,
    )
    return {
        "tight_prior_manifest_source_id": _manifest_string(
            manifest,
            field="source_id",
            path=manifest_path,
        ),
        "tight_prior_manifest_citation": _manifest_string(
            manifest,
            field="citation",
            path=manifest_path,
        ),
        "tight_prior_manifest_date_checked": _manifest_iso_date(
            manifest,
            field="date_checked",
            path=manifest_path,
        ),
        "tight_prior_manifest_prior_family": _manifest_string(
            manifest,
            field="prior_family",
            path=manifest_path,
        ),
        "tight_prior_manifest_parameter_space": _manifest_string(
            manifest,
            field="parameter_space",
            path=manifest_path,
        ),
        "tight_prior_manifest_raw_theta_std_by_param": (
            ""
            if widths is None
            else json.dumps(widths, sort_keys=True, separators=(",", ":"))
        ),
        "tight_prior_manifest_raw_theta_std_source_by_param": (
            ""
            if sources is None
            else json.dumps(sources, sort_keys=True, separators=(",", ":"))
        ),
        "tight_prior_manifest_anchor_scope_by_param": (
            ""
            if scopes is None
            else json.dumps(scopes, sort_keys=True, separators=(",", ":"))
        ),
        "tight_prior_manifest_scale": _as_float(
            manifest["tight_prior_scale"],
            field=f"{manifest_path} tight_prior_scale",
        ),
        "tight_prior_manifest_path": str(manifest_path),
    }


def _contrast_anchor_scope_label(
    *,
    contrast: str,
    anchor_scope_by_param: dict[str, str] | None,
) -> str:
    if anchor_scope_by_param is None:
        return ""
    if contrast == "eigenmode_0":
        return "not_applicable"
    param_names = _contrast_param_names(contrast)
    if not param_names:
        return "unknown"
    scopes = {anchor_scope_by_param[name] for name in param_names}
    if scopes == {"dcm_spm_cmc"}:
        return "dcm_spm_cmc"
    if scopes == {"sensitivity"}:
        return "sensitivity"
    if "sensitivity" in scopes:
        return "sensitivity_mixed"
    if scopes == {"nuisance"}:
        return "nuisance"
    if "nuisance" in scopes:
        return "nuisance_mixed"
    return "mixed"


def _contrast_param_names(contrast: str) -> tuple[str, ...]:
    signed_weights = _CONTRAST_PARAM_SIGNED_WEIGHTS.get(contrast)
    if signed_weights is None:
        return tuple(_CONTRAST_PARAM_NAMES.get(contrast, ()))
    return tuple(signed_weights)


def _contrast_param_names_json(contrast: str) -> str:
    if contrast == "eigenmode_0":
        return "[]"
    return json.dumps(
        list(_contrast_param_names(contrast)),
        separators=(",", ":"),
    )


def _contrast_param_signs_json(contrast: str) -> str:
    if contrast == "eigenmode_0":
        return "{}"
    return json.dumps(
        _CONTRAST_PARAM_SIGNED_WEIGHTS.get(contrast, {}),
        separators=(",", ":"),
    )


def _add_tight_prior_manifest_metadata(
    rows: list[dict[str, object]],
    *,
    manifest: dict[str, object] | None,
    manifest_path: Path,
) -> list[dict[str, object]]:
    metadata = _manifest_metadata_fields(
        manifest=manifest,
        manifest_path=manifest_path,
    )
    scopes = (
        None
        if manifest is None
        else _manifest_anchor_scope_by_param(manifest, path=manifest_path)
    )
    return [
        {
            **row,
            **metadata,
            "tight_prior_contrast_anchor_scope": _contrast_anchor_scope_label(
                contrast=str(row["contrast"]),
                anchor_scope_by_param=scopes,
            ),
            "tight_prior_contrast_params": _contrast_param_names_json(
                str(row["contrast"])
            ),
            "tight_prior_contrast_param_signs": _contrast_param_signs_json(
                str(row["contrast"])
            ),
        }
        for row in rows
    ]


def _require_tight_contrast_dcm_anchored(rows: list[dict[str, object]]) -> None:
    for row in rows:
        contrast = str(row["contrast"])
        if contrast == "eigenmode_0":
            continue
        scope = str(row.get("tight_prior_contrast_anchor_scope", ""))
        if scope != "dcm_spm_cmc":
            raise SystemExit(
                "tight-prior contrast is not fully DCM-anchored for "
                f"{contrast}: tight_prior_contrast_anchor_scope={scope!r}"
            )


def _write_markdown(
    path: Path,
    *,
    rows: list[dict[str, object]],
    eigen_counts: str,
    certificate_metadata: dict[str, object],
    noise_metadata: dict[str, object],
    tight_prior_manifest: dict[str, object] | None,
    certificate_path: Path,
    b3_dir: Path,
    tight_b3_dir: Path | None,
    snr: float,
    blind_threshold: float,
) -> None:
    table_lines = [
        (
            "| contrast | target-only certificate | matched-prior B3 | "
            "matched MAP converged | tight-prior B3 | interpretation |"
        ),
        "|---|---:|---:|:---:|---:|---|",
    ]
    for row in rows:
        table_lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['contrast']}`",
                    _format_number(row["target_only_contraction"]),
                    _format_number(row["matched_b3_contraction"]),
                    str(row["matched_b3_converged"]),
                    _format_tight_cell(row),
                    str(row["interpretation"]),
                ]
            )
            + " |"
        )

    markdown = "\n".join(
        [
            "# Same-Settings Certificate vs B3 Comparison",
            "",
            "Generated by `cmc_inverse.scripts.compare_b3_certificate`.",
            "",
            "## Source Artifacts",
            "",
            f"- Certificate JSON: `{certificate_path}`",
            f"- B3 output directory: `{b3_dir}`",
            f"- Separate tight-prior B3 directory: `{tight_b3_dir}`",
            f"- SNR: `{snr:g}`",
            f"- Blind/support threshold: contraction `< {blind_threshold:g}`",
            "",
            "## Certificate Setup Metadata",
            "",
            *[f"- `{key}`: `{value}`" for key, value in certificate_metadata.items()],
            "",
            "## Observable-Space Noise Scale",
            "",
            "This section verifies whether the target-only certificate and B3 "
            "Laplace-MAP comparison are using one shared observable-space sigma.",
            "",
            *_observable_noise_markdown_lines(noise_metadata),
            *_empirical_anchor_markdown_lines(noise_metadata),
            "## Comparison Table",
            "",
            "Contraction near `0` means data-supported. Contraction near `1` means "
            "prior-dominated.",
            "",
            *table_lines,
            "",
            "## Prior Provenance",
            "",
            "| contrast | matched-prior source | tight-prior source | tight-prior scale | tight contrast scope | tight contrast params | tight contrast signs |",
            "|---|---|---|---:|---|---|---|",
            *[
                "| "
                + " | ".join(
                    [
                        f"`{row['contrast']}`",
                        f"`{row['matched_b3_prior_source']}`",
                        f"`{row['tight_b3_prior_source']}`",
                        _format_number(row["tight_b3_prior_scale"]),
                        f"`{row['tight_prior_contrast_anchor_scope']}`",
                        f"`{row['tight_prior_contrast_params']}`",
                        f"`{row['tight_prior_contrast_param_signs']}`",
                    ]
                )
                + " |"
                for row in rows
            ],
            "",
            "## Tight-Prior Manifest",
            "",
            *_tight_prior_manifest_markdown_lines(
                manifest=tight_prior_manifest,
                manifest_path=(
                    (tight_b3_dir if tight_b3_dir is not None else b3_dir)
                    / "tight_prior_manifest.json"
                ),
            ),
            f"At contraction `< {blind_threshold:g}`, `{eigen_counts}` Fisher eigenmodes contract.",
            "",
            "Interpretation: the target-only certificate and matched-prior B3 answer "
            "different questions. The certificate asks what the likelihood can support "
            "without confounder prior help; matched-prior B3 asks what a "
            "prior-regularized Laplace/MAP procedure contracts.",
            "",
            "This is a boundary result, not a final false-confidence claim. Tight-prior "
            "rows must converge and the tight-prior scale must be anchored to DCM "
            "practice before field-facing false-confidence language is allowed.",
            "",
        ]
    )
    path.write_text(markdown, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.blind_threshold <= 0.0:
        raise SystemExit("--blind-threshold must be positive")
    if args.shared_sigma_atol < 0.0:
        raise SystemExit("--shared-sigma-atol must be non-negative")
    if args.shared_sigma_rtol < 0.0:
        raise SystemExit("--shared-sigma-rtol must be non-negative")
    if args.require_tight_contrast_dcm_anchored:
        if not args.require_tight_converged:
            raise SystemExit(
                "--require-tight-contrast-dcm-anchored requires "
                "--require-tight-converged"
            )
        if not args.require_tight_prior_anchored:
            raise SystemExit(
                "--require-tight-contrast-dcm-anchored requires "
                "--require-tight-prior-anchored"
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, eigen_counts, certificate_metadata, noise_metadata = _make_rows(args)
    if args.require_shared_sigma and noise_metadata["shared_sigma_status"] != "matched":
        raise SystemExit(
            "shared sigma check failed: "
            f"status={noise_metadata['shared_sigma_status']!r}, "
            f"target_only_noise_std={noise_metadata['target_only_noise_std']!r}, "
            f"b3_noise_std={noise_metadata['b3_noise_std']!r}"
        )
    tight_prior_dir = args.tight_b3_dir if args.tight_b3_dir is not None else args.b3_dir
    if args.require_tight_converged:
        _require_tight_converged(rows)
    if args.require_tight_prior_anchored:
        _require_tight_prior_anchored(
            rows,
            tight_prior_dir=tight_prior_dir,
        )
    tight_prior_manifest = _load_optional_tight_prior_manifest(tight_prior_dir)
    rows = _add_tight_prior_manifest_metadata(
        rows,
        manifest=tight_prior_manifest,
        manifest_path=tight_prior_dir / "tight_prior_manifest.json",
    )
    if args.require_tight_contrast_dcm_anchored:
        _require_tight_contrast_dcm_anchored(rows)
    _write_csv(args.output_dir / "b3_certificate_comparison_rows.csv", rows)
    _write_markdown(
        args.output_dir / "FINDINGS.md",
        rows=rows,
        eigen_counts=eigen_counts,
        certificate_metadata=certificate_metadata,
        noise_metadata=noise_metadata,
        tight_prior_manifest=tight_prior_manifest,
        certificate_path=args.certificate,
        b3_dir=args.b3_dir,
        tight_b3_dir=args.tight_b3_dir,
        snr=args.snr,
        blind_threshold=args.blind_threshold,
    )
    print(f"wrote {args.output_dir} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
