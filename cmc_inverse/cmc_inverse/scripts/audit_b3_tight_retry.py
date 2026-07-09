"""Audit a manifest-backed tight-prior B3 retry and build comparison reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cmc_inverse.scripts import compare_b3_certificate

_DCM_ONLY_CONTRASTS = (
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", required=True, type=Path)
    parser.add_argument("--base-b3-dir", required=True, type=Path)
    parser.add_argument("--tight-b3-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--comparison-output-dir", required=True, type=Path)
    parser.add_argument("--dcm-only-output-dir", required=True, type=Path)
    parser.add_argument("--snr", required=True, type=float)
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"JSON artifact must contain an object: {path}")
    return data


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise SystemExit(f"could not read CSV artifact {path}: {exc}") from exc
    if not rows:
        raise SystemExit(f"CSV artifact has no rows: {path}")
    return rows


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SystemExit(f"could not read JSONL artifact {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{index} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise SystemExit(f"{path}:{index} must contain a JSON object")
        rows.append(data)
    if not rows:
        raise SystemExit(f"JSONL artifact has no records: {path}")
    return rows


def _as_bool(value: object, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise SystemExit(f"{field} must be boolean-like, got {value!r}")


def _as_positive_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SystemExit(f"{field} must be a positive integer, got {value!r}")
    if value <= 0:
        raise SystemExit(f"{field} must be a positive integer, got {value!r}")
    return value


def _as_float_list(value: object, *, field: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise SystemExit(f"{field} must be a non-empty list")
    out: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SystemExit(f"{field}[{index}] must be numeric, got {item!r}")
        out.append(float(item))
    return out


def _as_str_list(value: object, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise SystemExit(f"{field} must be a non-empty list")
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise SystemExit(f"{field}[{index}] must be a non-empty string")
        out.append(item.strip())
    return out


def _require_required_artifacts(tight_b3_dir: Path) -> dict[str, Path]:
    artifacts = {
        "summary": tight_b3_dir / "b3_laplace_map_summary.json",
        "rows": tight_b3_dir / "b3_laplace_map_contrast_rows.csv",
        "diagnostics": tight_b3_dir / "map_diagnostics.jsonl",
        "progress": tight_b3_dir / "progress.jsonl",
        "manifest": tight_b3_dir / "tight_prior_manifest.json",
        "manifest_validation": tight_b3_dir / "tight_prior_manifest_validation.json",
    }
    missing = [name for name, path in artifacts.items() if not path.exists()]
    if missing:
        raise SystemExit(
            f"tight retry is missing required artifacts {missing}: {tight_b3_dir}"
        )
    return artifacts


def _audit_summary(
    summary: dict[str, Any],
    *,
    rows: list[dict[str, str]],
    diagnostics: list[dict[str, Any]],
) -> None:
    n_rows = _as_positive_int(summary.get("n_rows"), field="summary n_rows")
    if n_rows != len(rows):
        raise SystemExit(
            f"summary n_rows does not match contrast CSV: "
            f"summary={n_rows}, rows={len(rows)}"
        )
    prior_regimes = _as_str_list(
        summary.get("prior_regimes"),
        field="summary prior_regimes",
    )
    if prior_regimes != ["tight_dcm_realistic"]:
        raise SystemExit(
            "summary prior_regimes must describe a tight-only retry: "
            f"{prior_regimes!r}"
        )
    snrs = _as_float_list(summary.get("snrs"), field="summary snrs")
    n_samples = _as_positive_int(summary.get("n_samples"), field="summary n_samples")
    expected_diagnostics = n_samples * len(snrs) * len(prior_regimes)
    if len(diagnostics) != expected_diagnostics:
        raise SystemExit(
            "diagnostic count does not match summary dimensions: "
            f"diagnostics={len(diagnostics)}, expected={expected_diagnostics}"
        )


def _audit_rows(rows: list[dict[str, str]]) -> None:
    for row in rows:
        contrast = row.get("contrast", "<missing contrast>")
        if row.get("prior_regime") != "tight_dcm_realistic":
            raise SystemExit(
                f"tight retry row has unexpected prior_regime for {contrast}: "
                f"{row.get('prior_regime')!r}"
            )
        if not _as_bool(row.get("map_converged"), field=f"{contrast} map_converged"):
            raise SystemExit(f"tight retry row is not converged for {contrast}")
        source = str(row.get("prior_source", ""))
        if not source.startswith("manifest:"):
            raise SystemExit(
                f"tight retry row is not manifest-backed for {contrast}: "
                f"prior_source={source!r}"
            )


def _audit_diagnostics(diagnostics: list[dict[str, Any]]) -> None:
    for index, row in enumerate(diagnostics, start=1):
        if row.get("prior_regime") != "tight_dcm_realistic":
            raise SystemExit(
                f"diagnostic {index} prior_regime is not tight_dcm_realistic: "
                f"{row.get('prior_regime')!r}"
            )
        if not _as_bool(row.get("converged"), field=f"diagnostic {index} converged"):
            raise SystemExit(f"tight retry diagnostic {index} is not converged")
        if _as_bool(
            row.get("overfit_noise_floor_flag", False),
            field=f"diagnostic {index} overfit_noise_floor_flag",
        ):
            raise SystemExit(f"tight retry diagnostic {index} tripped overfit floor")


def _audit_progress(progress: list[dict[str, Any]]) -> None:
    last_event = progress[-1].get("event")
    if last_event != "run_complete":
        raise SystemExit(
            "tight retry does not end with run_complete progress event: "
            f"last_event={last_event!r}"
        )


def _source_id_from_manifest(manifest: dict[str, Any]) -> str:
    source_id = manifest.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise SystemExit("tight-prior manifest has invalid source_id")
    return source_id.strip()


def _expected_anchor_scope_counts(manifest: dict[str, Any]) -> dict[str, int]:
    scopes = manifest.get("anchor_scope_by_param")
    if not isinstance(scopes, dict) or not scopes:
        raise SystemExit("tight-prior manifest has invalid anchor_scope_by_param")
    values: list[str] = []
    for name, value in scopes.items():
        if not isinstance(name, str) or not name:
            raise SystemExit("tight-prior manifest has invalid anchor_scope_by_param key")
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                f"tight-prior manifest has invalid anchor scope for {name!r}"
            )
        values.append(value.strip())
    return dict(Counter(values))


def _normalize_counts(value: object, *, field: str) -> dict[str, int]:
    if not isinstance(value, dict):
        raise SystemExit(f"{field} must be an object")
    out: dict[str, int] = {}
    for key, count in value.items():
        if not isinstance(key, str) or not key:
            raise SystemExit(f"{field} has invalid key {key!r}")
        if isinstance(count, bool) or not isinstance(count, int):
            raise SystemExit(f"{field}[{key!r}] must be an integer")
        out[key] = count
    return out


def _audit_manifest_validation(
    validation: dict[str, Any],
    *,
    manifest: dict[str, Any],
    rows: list[dict[str, str]],
) -> None:
    if validation.get("status") != "valid":
        raise SystemExit(
            "tight-prior manifest validation status is not valid: "
            f"{validation.get('status')!r}"
        )
    if validation.get("mode") != "production":
        raise SystemExit(
            "tight-prior manifest validation mode is not production: "
            f"{validation.get('mode')!r}"
        )
    source = str(validation.get("prior_source", ""))
    if not source.startswith("manifest:"):
        raise SystemExit(
            "tight-prior manifest validation is not manifest-backed: "
            f"prior_source={source!r}"
        )
    expected_source = f"manifest:{_source_id_from_manifest(manifest)}"
    if source != expected_source:
        raise SystemExit(
            "validation prior_source does not match tight-prior manifest: "
            f"validation={source!r}, manifest={expected_source!r}"
        )
    row_sources = {str(row.get("prior_source", "")) for row in rows}
    if row_sources != {expected_source}:
        raise SystemExit(
            "tight retry row prior_source values do not match manifest validation: "
            f"rows={sorted(row_sources)!r}, expected={expected_source!r}"
        )
    expected_counts = _expected_anchor_scope_counts(manifest)
    observed_counts = _normalize_counts(
        validation.get("anchor_scope_counts"),
        field="anchor_scope_counts",
    )
    if observed_counts != expected_counts:
        raise SystemExit(
            "anchor_scope_counts does not match tight-prior manifest: "
            f"validation={observed_counts!r}, manifest={expected_counts!r}"
        )


def _run_comparison(
    *,
    certificate: Path,
    base_b3_dir: Path,
    tight_b3_dir: Path,
    output_dir: Path,
    snr: float,
    dcm_only: bool,
) -> None:
    argv = [
        "--certificate",
        str(certificate),
        "--b3-dir",
        str(base_b3_dir),
        "--tight-b3-dir",
        str(tight_b3_dir),
        "--output-dir",
        str(output_dir),
        "--snr",
        str(snr),
        "--require-tight-converged",
        "--require-tight-prior-anchored",
    ]
    if dcm_only:
        argv.extend(
            [
                "--contrasts",
                ",".join(_DCM_ONLY_CONTRASTS),
                "--require-tight-contrast-dcm-anchored",
            ]
        )
    compare_b3_certificate.main(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    artifacts = _require_required_artifacts(args.tight_b3_dir)
    run_summary = _load_json(artifacts["summary"])
    rows = _load_csv_rows(artifacts["rows"])
    diagnostics = _load_jsonl(artifacts["diagnostics"])
    progress = _load_jsonl(artifacts["progress"])
    manifest = _load_json(artifacts["manifest"])
    validation = _load_json(artifacts["manifest_validation"])

    _audit_summary(run_summary, rows=rows, diagnostics=diagnostics)
    _audit_rows(rows)
    _audit_diagnostics(diagnostics)
    _audit_progress(progress)
    _audit_manifest_validation(validation, manifest=manifest, rows=rows)

    _run_comparison(
        certificate=args.certificate,
        base_b3_dir=args.base_b3_dir,
        tight_b3_dir=args.tight_b3_dir,
        output_dir=args.comparison_output_dir,
        snr=float(args.snr),
        dcm_only=False,
    )
    _run_comparison(
        certificate=args.certificate,
        base_b3_dir=args.base_b3_dir,
        tight_b3_dir=args.tight_b3_dir,
        output_dir=args.dcm_only_output_dir,
        snr=float(args.snr),
        dcm_only=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "passed",
        "tight_b3_dir": str(args.tight_b3_dir),
        "n_tight_rows": len(rows),
        "n_diagnostics": len(diagnostics),
        "n_progress_events": len(progress),
        "last_progress_event": progress[-1].get("event"),
        "prior_source": validation["prior_source"],
        "anchor_scope_counts": validation.get("anchor_scope_counts", {}),
        "full_comparison_output_dir": str(args.comparison_output_dir),
        "dcm_only_output_dir": str(args.dcm_only_output_dir),
    }
    (args.output_dir / "tight_retry_audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"tight retry audit passed: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
