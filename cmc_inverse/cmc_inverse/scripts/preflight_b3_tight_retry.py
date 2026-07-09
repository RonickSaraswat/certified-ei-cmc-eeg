"""Cheap readiness gate for the manifest-backed B3 tight-prior retry.

This script does not run inference. It verifies that the prerequisite artifacts
for the next heavy local run are internally consistent before compute is spent:

- the target-only certificate contains the requested SNR and controls;
- the completed base B3 run passes strict artifact checks;
- the tight-prior manifest validates with the requested scale.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from cmc_inverse.scripts.audit_b3_runs import audit_b3_run
from cmc_inverse.scripts.run_b3_laplace_map_contrasts import (
    load_tight_prior_manifest,
)

_NAMED_CONTRASTS = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)
_DEFAULT_NAMED_BLIND_MIN_CONTRACTION = 0.95
_DEFAULT_EIGENMODE_CONTROL_MAX_CONTRACTION = 0.05


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", required=True, type=Path)
    parser.add_argument("--base-b3-dir", required=True, type=Path)
    parser.add_argument("--tight-prior-manifest", required=True, type=Path)
    parser.add_argument("--tight-prior-scale", required=True, type=float)
    parser.add_argument("--snr", required=True, type=float)
    parser.add_argument(
        "--named-blind-min-contraction",
        default=_DEFAULT_NAMED_BLIND_MIN_CONTRACTION,
        type=float,
        help=(
            "Minimum target-only contraction ratio required for each named "
            "mechanistic contrast at the requested SNR."
        ),
    )
    parser.add_argument(
        "--eigenmode-control-max-contraction",
        default=_DEFAULT_EIGENMODE_CONTROL_MAX_CONTRACTION,
        type=float,
        help=(
            "Maximum target-only contraction ratio required for at least one "
            "eigenmode positive control at the requested SNR."
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"could not read {label} JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"{label} JSON must contain an object: {path}")
    return payload


def _as_list(value: object, *, field: str) -> list[object]:
    if not isinstance(value, list):
        raise SystemExit(f"certificate field {field!r} must be a list")
    return value


def _float_equal(left: object, right: float) -> bool:
    if isinstance(left, bool) or not isinstance(left, (int, float)):
        return False
    return abs(float(left) - right) <= max(1e-12, 1e-12 * abs(right))


def _as_finite_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{field} must be finite numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise SystemExit(f"{field} must be finite numeric, got {value!r}")
    return out


def _validate_contraction_threshold(value: object, *, field: str) -> float:
    threshold = _as_finite_float(value, field=field)
    if threshold < 0.0 or threshold > 1.0:
        raise SystemExit(f"{field} must be in [0, 1], got {threshold:g}")
    return threshold


def _validate_positive_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{field} must be finite and positive, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise SystemExit(f"{field} must be finite and positive, got {out:g}")
    return out


def _audit_certificate(
    certificate_path: Path,
    *,
    snr: float,
    named_blind_min_contraction: float,
    eigenmode_control_max_contraction: float,
) -> dict[str, object]:
    certificate = _load_json_object(certificate_path, label="certificate")
    named_rows_raw = _as_list(
        certificate.get("complete_template_scale0_contraction_summary"),
        field="complete_template_scale0_contraction_summary",
    )
    eigen_rows_raw = _as_list(
        certificate.get("eigenmode_target_only_summary"),
        field="eigenmode_target_only_summary",
    )
    named_rows = [
        row
        for row in named_rows_raw
        if isinstance(row, dict) and _float_equal(row.get("snr"), snr)
    ]
    if not named_rows:
        raise SystemExit(f"certificate missing required SNR {snr:g}: {certificate_path}")
    contrasts_at_snr = {
        str(row.get("contrast"))
        for row in named_rows
        if isinstance(row.get("contrast"), str)
    }
    missing = sorted(set(_NAMED_CONTRASTS) - contrasts_at_snr)
    if missing:
        raise SystemExit(
            f"certificate missing named contrasts at SNR {snr:g}: {missing}"
        )
    named_contractions: dict[str, float] = {}
    for row in named_rows:
        contrast = row.get("contrast")
        if not isinstance(contrast, str) or contrast not in _NAMED_CONTRASTS:
            continue
        contraction = _as_finite_float(
            row.get("contraction_ratio_median"),
            field=f"{contrast} contraction_ratio_median",
        )
        named_contractions[contrast] = contraction
        if contraction < named_blind_min_contraction:
            raise SystemExit(
                "target-only named contrast is data-supported at requested SNR: "
                f"{contrast} contraction={contraction:g} < "
                f"{named_blind_min_contraction:g}"
            )
    eigenmode_contractions = [
        _as_finite_float(
            row.get("contraction_ratio_median"),
            field="eigenmode contraction_ratio_median",
        )
        for row in eigen_rows_raw
        if isinstance(row, dict) and _float_equal(row.get("snr"), snr)
    ]
    if not eigenmode_contractions:
        raise SystemExit(
            f"certificate missing eigenmode control at SNR {snr:g}: {certificate_path}"
        )
    best_eigenmode_contraction = min(eigenmode_contractions)
    if best_eigenmode_contraction > eigenmode_control_max_contraction:
        raise SystemExit(
            "certificate missing data-supported eigenmode control at requested SNR: "
            f"best contraction={best_eigenmode_contraction:g} > "
            f"{eigenmode_control_max_contraction:g}"
        )
    return {
        "path": str(certificate_path),
        "snr": float(snr),
        "n_named_contrasts_at_snr": len(contrasts_at_snr & set(_NAMED_CONTRASTS)),
        "has_eigenmode_control_at_snr": True,
        "named_blind_min_contraction": float(named_blind_min_contraction),
        "named_contractions": named_contractions,
        "eigenmode_control_max_contraction": float(eigenmode_control_max_contraction),
        "best_eigenmode_contraction": best_eigenmode_contraction,
    }


def _audit_strict_base_b3(base_b3_dir: Path, *, snr: float) -> dict[str, object]:
    audit = audit_b3_run(base_b3_dir)
    errors: list[str] = []
    if audit["status"] != "complete":
        errors.append(f"status={audit['status']}")
    if audit["n_invalid_diagnostics"] != 0:
        errors.append("invalid diagnostics JSONL")
    if audit["n_diagnostics"] == 0:
        errors.append("no diagnostics")
    expected = audit["expected_diagnostics"]
    if expected is not None and audit["n_diagnostics"] != expected:
        errors.append(
            f"diagnostic count {audit['n_diagnostics']} != expected {expected}"
        )
    if audit["n_invalid_progress_events"] != 0:
        errors.append("invalid progress JSONL")
    if audit["last_progress_event"] != "run_complete":
        errors.append(
            f"last progress event {audit['last_progress_event']!r} is not run_complete"
        )
    snrs = audit["snrs"]
    if not isinstance(snrs, list) or not any(_float_equal(value, snr) for value in snrs):
        errors.append(f"base B3 missing required SNR {snr:g}")
    if errors:
        raise SystemExit(
            "base B3 strict audit failed for "
            f"{base_b3_dir}: {', '.join(errors)}"
        )
    return {
        "path": str(base_b3_dir),
        "status": audit["status"],
        "csv_n_rows": audit["csv_n_rows"],
        "n_diagnostics": audit["n_diagnostics"],
        "expected_diagnostics": audit["expected_diagnostics"],
        "n_progress_events": audit["n_progress_events"],
        "last_progress_event": audit["last_progress_event"],
        "n_samples": audit["n_samples"],
        "n_steps": audit["n_steps"],
        "snrs": audit["snrs"],
        "prior_regimes": audit["prior_regimes"],
    }


def _audit_manifest(
    manifest_path: Path,
    *,
    tight_prior_scale: float,
) -> tuple[str, dict[str, object]]:
    try:
        manifest = load_tight_prior_manifest(
            manifest_path,
            expected_tight_prior_scale=tight_prior_scale,
        )
    except Exception as exc:
        raise SystemExit(f"tight-prior manifest validation failed: {exc}") from exc
    scopes = manifest.data.get("anchor_scope_by_param")
    scope_counts: dict[str, int] = {}
    if isinstance(scopes, dict):
        scope_counts = dict(Counter(str(value) for value in scopes.values()))
    return manifest.source, {
        "path": str(manifest_path),
        "source_id": str(manifest.data["source_id"]),
        "prior_family": str(manifest.data["prior_family"]),
        "parameter_space": str(manifest.data["parameter_space"]),
        "date_checked": str(manifest.data["date_checked"]),
        "tight_prior_scale": float(manifest.data["tight_prior_scale"]),
        "anchor_scope_counts": scope_counts,
    }


def build_preflight_report(args: argparse.Namespace) -> dict[str, object]:
    snr = _validate_positive_float(args.snr, field="snr")
    named_blind_min_contraction = _validate_contraction_threshold(
        args.named_blind_min_contraction,
        field="named_blind_min_contraction",
    )
    eigenmode_control_max_contraction = _validate_contraction_threshold(
        args.eigenmode_control_max_contraction,
        field="eigenmode_control_max_contraction",
    )
    certificate = _audit_certificate(
        args.certificate,
        snr=snr,
        named_blind_min_contraction=named_blind_min_contraction,
        eigenmode_control_max_contraction=eigenmode_control_max_contraction,
    )
    base_b3 = _audit_strict_base_b3(args.base_b3_dir, snr=snr)
    prior_source, manifest = _audit_manifest(
        args.tight_prior_manifest,
        tight_prior_scale=float(args.tight_prior_scale),
    )
    return {
        "status": "passed",
        "snr": snr,
        "prior_source": prior_source,
        "certificate": certificate,
        "base_b3": base_b3,
        "manifest": manifest,
        "anchor_scope_counts": manifest["anchor_scope_counts"],
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = build_preflight_report(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
