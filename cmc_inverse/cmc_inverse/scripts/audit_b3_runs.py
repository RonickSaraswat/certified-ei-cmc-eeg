"""Audit B3 Laplace-MAP output directories without rerunning inference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results_inference_calibration"),
        help="Directory containing B3 output subdirectories.",
    )
    parser.add_argument(
        "--pattern",
        default="b3_*",
        help="Glob pattern for run directories below --root.",
    )
    parser.add_argument(
        "--format",
        choices=["table", "jsonl"],
        default="table",
        help="Output format.",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit nonzero after printing the audit if any matched run is not complete.",
    )
    parser.add_argument(
        "--require-diagnostics",
        action="store_true",
        help=(
            "Exit nonzero after printing the audit if any complete matched run "
            "has no MAP diagnostic records."
        ),
    )
    parser.add_argument(
        "--require-run-complete-event",
        action="store_true",
        help=(
            "Exit nonzero after printing the audit if any complete matched run "
            "does not end progress.jsonl with event=run_complete."
        ),
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _count_csv_rows(path: Path) -> int | None:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return sum(1 for _ in csv.DictReader(handle))
    except (OSError, csv.Error):
        return None


def _jsonl_stats(path: Path) -> tuple[int, str, int]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0, "", 0
    events = 0
    last_event = ""
    invalid = 0
    for line in lines:
        if not line.strip():
            continue
        events += 1
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if isinstance(payload, dict):
            event = payload.get("event")
            if isinstance(event, str):
                last_event = event
        else:
            invalid += 1
    return events, last_event, invalid


def _manifest_args(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return {}
    args = manifest.get("args", {})
    return args if isinstance(args, dict) else {}


def _operator_mode(operator_manifest: dict[str, Any] | None) -> str | None:
    if operator_manifest is None:
        return None
    mode = operator_manifest.get("mode")
    return mode if isinstance(mode, str) else None


def _expected_diagnostics_from_args(args: dict[str, Any]) -> int | None:
    n_samples = args.get("n_samples")
    snrs = args.get("snrs")
    prior_regimes = args.get("prior_regimes")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        return None
    if n_samples <= 0:
        return None
    if not isinstance(snrs, list) or not snrs:
        return None
    if not isinstance(prior_regimes, list) or not prior_regimes:
        return None
    return n_samples * len(snrs) * len(prior_regimes)


def _status(
    *,
    has_manifest: bool,
    has_summary: bool,
    has_contrast_rows: bool,
    summary_valid: bool,
    summary_n_rows: object,
    csv_n_rows: int | None,
) -> tuple[str, str]:
    if has_summary and has_contrast_rows and summary_valid and csv_n_rows is not None:
        if summary_n_rows != csv_n_rows:
            return "partial", "summary_csv_row_count_mismatch"
        return "complete", "summary_and_contrast_rows_present"
    if has_summary or has_contrast_rows:
        return "partial", "missing_or_invalid_completed_output"
    if has_manifest:
        return "incomplete", "run_manifest_without_completed_outputs"
    return "unknown", "no_b3_run_artifacts_detected"


def audit_b3_run(run_dir: Path) -> dict[str, object]:
    """Return a conservative artifact-based status record for one B3 run."""

    manifest_path = run_dir / "run_manifest.json"
    operator_manifest_path = run_dir / "operator_manifest.json"
    summary_path = run_dir / "b3_laplace_map_summary.json"
    rows_path = run_dir / "b3_laplace_map_contrast_rows.csv"
    diagnostics_path = run_dir / "map_diagnostics.jsonl"
    progress_path = run_dir / "progress.jsonl"

    manifest = _load_json(manifest_path) if manifest_path.exists() else None
    operator_manifest = (
        _load_json(operator_manifest_path)
        if operator_manifest_path.exists()
        else None
    )
    summary = _load_json(summary_path) if summary_path.exists() else None
    csv_n_rows = _count_csv_rows(rows_path) if rows_path.exists() else None
    n_diagnostics, _, n_invalid_diagnostics = _jsonl_stats(diagnostics_path)
    n_progress_events, last_progress_event, n_invalid_progress = _jsonl_stats(
        progress_path
    )
    args = _manifest_args(manifest)
    operator_mode = _operator_mode(operator_manifest)

    status, reason = _status(
        has_manifest=manifest_path.exists(),
        has_summary=summary_path.exists(),
        has_contrast_rows=rows_path.exists(),
        summary_valid=summary is not None,
        summary_n_rows=summary.get("n_rows") if isinstance(summary, dict) else None,
        csv_n_rows=csv_n_rows,
    )
    if status == "unknown" and operator_mode == "execute_preflight_only":
        status = "operator_preflight"
        reason = "operator_preflight_only_without_map_outputs"
    elif status == "unknown" and operator_mode == "dry_run":
        status = "operator_dry_run"
        reason = "operator_dry_run_without_subprocess_outputs"

    return {
        "path": str(run_dir),
        "status": status,
        "reason": reason,
        "has_manifest": manifest_path.exists(),
        "has_operator_manifest": operator_manifest_path.exists(),
        "operator_mode": operator_mode,
        "has_summary": summary_path.exists(),
        "has_contrast_rows": rows_path.exists(),
        "summary_n_rows": (
            summary.get("n_rows") if isinstance(summary, dict) else None
        ),
        "csv_n_rows": csv_n_rows,
        "n_diagnostics": n_diagnostics,
        "n_invalid_diagnostics": n_invalid_diagnostics,
        "expected_diagnostics": _expected_diagnostics_from_args(args),
        "n_progress_events": n_progress_events,
        "n_invalid_progress_events": n_invalid_progress,
        "last_progress_event": last_progress_event,
        "n_samples": args.get("n_samples"),
        "n_steps": args.get("n_steps"),
        "snrs": args.get("snrs"),
        "prior_regimes": args.get("prior_regimes"),
        "target_noise_mode": args.get("target_noise_mode"),
    }


def _audit_runs(root: Path, pattern: str) -> list[dict[str, object]]:
    if not root.exists():
        raise SystemExit(f"root does not exist: {root}")
    run_dirs = [path for path in sorted(root.glob(pattern)) if path.is_dir()]
    return [audit_b3_run(path) for path in run_dirs]


def _print_table(rows: list[dict[str, object]]) -> None:
    header = (
        "status",
        "rows",
        "diag",
        "expected_diag",
        "progress",
        "last_event",
        "n_samples",
        "n_steps",
        "snrs",
        "path",
    )
    print("\t".join(header))
    for row in rows:
        print(
            "\t".join(
                [
                    str(row["status"]),
                    "" if row["csv_n_rows"] is None else str(row["csv_n_rows"]),
                    str(row["n_diagnostics"]),
                    (
                        ""
                        if row["expected_diagnostics"] is None
                        else str(row["expected_diagnostics"])
                    ),
                    str(row["n_progress_events"]),
                    str(row["last_progress_event"]),
                    "" if row["n_samples"] is None else str(row["n_samples"]),
                    "" if row["n_steps"] is None else str(row["n_steps"]),
                    json.dumps(row["snrs"], separators=(",", ":")),
                    str(row["path"]),
                ]
            )
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = _audit_runs(args.root, args.pattern)
    if args.format == "jsonl":
        for row in rows:
            print(json.dumps(row, sort_keys=True, separators=(",", ":")))
    else:
        _print_table(rows)
    if args.require_complete:
        bad = [row for row in rows if row["status"] != "complete"]
        if bad:
            raise SystemExit(
                f"found {len(bad)} non-complete B3 run directories"
            )
    if args.require_diagnostics:
        bad_diag_jsonl = [
            row for row in rows
            if row["status"] == "complete" and row["n_invalid_diagnostics"] != 0
        ]
        if bad_diag_jsonl:
            raise SystemExit(
                f"found {len(bad_diag_jsonl)} complete B3 run directories with "
                "invalid diagnostic JSONL"
            )
        bad_diag = [
            row for row in rows
            if row["status"] == "complete" and row["n_diagnostics"] == 0
        ]
        if bad_diag:
            raise SystemExit(
                f"found {len(bad_diag)} complete B3 run directories without diagnostics"
            )
        bad_diag_count = [
            row for row in rows
            if (
                row["status"] == "complete"
                and row["expected_diagnostics"] is not None
                and row["n_diagnostics"] != row["expected_diagnostics"]
            )
        ]
        if bad_diag_count:
            raise SystemExit(
                f"found {len(bad_diag_count)} complete B3 run directories with "
                "diagnostic count mismatch"
            )
    if args.require_run_complete_event:
        bad_progress_jsonl = [
            row for row in rows
            if row["status"] == "complete" and row["n_invalid_progress_events"] != 0
        ]
        if bad_progress_jsonl:
            raise SystemExit(
                f"found {len(bad_progress_jsonl)} complete B3 run directories with "
                "invalid progress JSONL"
            )
        bad_progress = [
            row for row in rows
            if row["status"] == "complete" and row["last_progress_event"] != "run_complete"
        ]
        if bad_progress:
            raise SystemExit(
                f"found {len(bad_progress)} complete B3 run directories without "
                "run_complete progress event"
            )


if __name__ == "__main__":
    main()
