"""Summarize a B3 tight-retry operator run without rerunning inference."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_KNOWN_STATUSES = (
    "operator_dry_run",
    "operator_preflight_passed",
    "operator_pipeline_passed",
    "operator_pipeline_failed",
    "operator_pipeline_incomplete",
)
_GUARD_EXPECTED_STATUSES = (
    "operator_preflight_passed",
    "operator_pipeline_passed",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="Operator output directory or its operator_manifest.json file.",
    )
    parser.add_argument(
        "--require-status",
        choices=_KNOWN_STATUSES,
        default=None,
        help="Exit nonzero unless the artifact-backed operator status matches.",
    )
    parser.add_argument(
        "--require-manifest-guard-consistent",
        action="store_true",
        help=(
            "Exit nonzero unless the manifest's saved status guard command is "
            "present and matches the command recomputed from the manifest."
        ),
    )
    return parser.parse_args(argv)


def _load_dict(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_path(path: Path) -> Path:
    candidate = path / "operator_manifest.json" if path.is_dir() else path
    if not candidate.exists():
        raise SystemExit(f"operator manifest not found: {candidate}")
    return candidate


def _string_list(payload: dict[str, Any], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _string_or_none(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _required_string(
    payload: dict[str, Any],
    key: str,
) -> tuple[str | None, list[str]]:
    if key not in payload or payload.get(key) is None:
        return None, [f"manifest_{key}_missing"]
    value = payload.get(key)
    if isinstance(value, str):
        return value, []
    return None, [f"manifest_{key}_non_string"]


def _optional_string(
    payload: dict[str, Any],
    key: str,
) -> tuple[str | None, list[str]]:
    if key not in payload:
        return None, []
    value = payload.get(key)
    if value is None:
        return None, []
    if isinstance(value, str):
        return value, []
    return None, [f"manifest_{key}_non_string"]


def _optional_int(
    payload: dict[str, Any],
    key: str,
) -> tuple[int | None, list[str]]:
    if key not in payload:
        return None, []
    value = payload.get(key)
    if value is None:
        return None, []
    if isinstance(value, bool):
        return None, [f"manifest_{key}_bool"]
    if isinstance(value, int):
        return value, []
    return None, [f"manifest_{key}_non_integer"]


def _strict_string_list_or_none(
    payload: dict[str, Any],
    key: str,
) -> tuple[list[str] | None, list[str]]:
    if key not in payload:
        return None, []
    value = payload.get(key)
    if not isinstance(value, list):
        return None, [f"manifest_{key}_not_list"]
    if any(not isinstance(item, str) for item in value):
        return None, [f"manifest_{key}_non_string_item"]
    return value, []


def _strict_string_list(
    payload: dict[str, Any],
    key: str,
) -> tuple[list[str], list[str]]:
    if key not in payload:
        return [], []
    value = payload.get(key)
    if not isinstance(value, list):
        return [], [f"manifest_{key}_not_list"]
    items: list[str] = []
    reasons: list[str] = []
    for item in value:
        if isinstance(item, str):
            items.append(item)
        else:
            reasons.append(f"manifest_{key}_non_string_item")
    return items, sorted(set(reasons))


def _path_or_none(payload: dict[str, Any], key: str) -> Path | None:
    value = payload.get(key)
    return Path(value) if isinstance(value, str) and value else None


def _path_record(path: Path | None) -> dict[str, object]:
    if path is None:
        return {"path": None, "exists": False, "is_file": False, "is_dir": False}
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
    }


def _expected_status_guard_command(
    tight_b3_dir: Path | None,
    expected_status: str | None,
) -> list[str] | None:
    if tight_b3_dir is None or expected_status is None:
        return None
    if expected_status not in _GUARD_EXPECTED_STATUSES:
        return None
    return [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(tight_b3_dir),
        "--require-status",
        expected_status,
        "--require-manifest-guard-consistent",
    ]


def _guard_matches_expected(
    manifest_guard: list[str] | None,
    expected_guard: list[str] | None,
) -> bool | None:
    if manifest_guard is None and expected_guard is None:
        return None
    return manifest_guard == expected_guard


def _guard_consistency(
    *,
    manifest_expected_status: str | None,
    manifest_guard: list[str] | None,
    expected_guard: list[str] | None,
    manifest_guard_parse_errors: list[str],
) -> tuple[str, list[str]]:
    if (
        manifest_expected_status is None
        and manifest_guard is None
        and expected_guard is None
        and not manifest_guard_parse_errors
    ):
        return "not_recorded", ["manifest_guard_not_recorded"]

    reasons: list[str] = []
    reasons.extend(manifest_guard_parse_errors)
    if manifest_expected_status is None:
        reasons.append("manifest_expected_status_missing")
    elif manifest_expected_status not in _KNOWN_STATUSES:
        reasons.append(f"manifest_expected_status_unknown:{manifest_expected_status}")
    elif manifest_expected_status not in _GUARD_EXPECTED_STATUSES:
        reasons.append(
            "manifest_expected_status_not_post_run_success:"
            f"{manifest_expected_status}"
        )
    if manifest_guard is None and not manifest_guard_parse_errors:
        reasons.append("manifest_status_guard_command_missing")
    if expected_guard is None:
        reasons.append("expected_status_guard_command_unavailable")
    if reasons:
        if manifest_guard_parse_errors or any(
            reason.startswith("manifest_expected_status_unknown:")
            or reason.startswith("manifest_expected_status_not_post_run_success:")
            for reason in reasons
        ):
            return "invalid", reasons
        return "incomplete", reasons
    if manifest_guard != expected_guard:
        return "mismatch", ["manifest_status_guard_command_mismatch"]
    return "valid", []


def _planned_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return []
    return [step for step in steps if isinstance(step, dict)]


def _planned_step_parse_reasons(payload: dict[str, Any]) -> list[str]:
    if "steps" not in payload:
        return []
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return ["manifest_steps_not_list"]
    reasons: list[str] = []
    names: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            reasons.append("manifest_steps_non_dict_item")
            continue
        name = step.get("name")
        if isinstance(name, str):
            names.append(name)
        else:
            reasons.append("manifest_steps_name_non_string")
        command = step.get("command")
        if "command" not in step:
            reasons.append("manifest_steps_command_missing")
        elif not isinstance(command, list):
            reasons.append("manifest_steps_command_not_list")
        elif any(not isinstance(item, str) for item in command):
            reasons.append("manifest_steps_command_non_string_item")
        log_path = step.get("log_path")
        if "log_path" not in step:
            reasons.append("manifest_steps_log_path_missing")
        elif not isinstance(log_path, str):
            reasons.append("manifest_steps_log_path_non_string")
    counts = Counter(names)
    reasons.extend(
        f"manifest_steps_duplicate_name:{name}"
        for name, count in sorted(counts.items())
        if count > 1
    )
    return sorted(set(reasons))


def _step_statuses(payload: dict[str, Any]) -> list[dict[str, object]]:
    completed_steps = set(_strict_string_list(payload, "completed_steps")[0])
    failed_step = _optional_string(payload, "failed_step")[0]
    statuses: list[dict[str, object]] = []
    for step in _planned_steps(payload):
        name = _string_or_none(step, "name") or ""
        log_path = _path_or_none(step, "log_path")
        statuses.append(
            {
                "name": name,
                "completed": name in completed_steps,
                "failed": name == failed_step,
                "log_path": None if log_path is None else str(log_path),
                "log_exists": False if log_path is None else log_path.exists(),
            }
        )
    return statuses


def _planned_step_names(payload: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for step in _step_statuses(payload):
        name = step.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _completed_step_consistency_reasons(
    *,
    completed_steps: list[str],
    planned_steps: list[str],
) -> list[str]:
    planned_step_set = set(planned_steps)
    reasons = [
        f"manifest_completed_steps_unknown:{step}"
        for step in sorted(set(completed_steps) - planned_step_set)
    ]
    counts = Counter(completed_steps)
    reasons.extend(
        f"manifest_completed_steps_duplicate:{step}"
        for step, count in sorted(counts.items())
        if count > 1
    )
    return reasons


def _completed_step_log_reasons(
    payload: dict[str, Any],
    completed_steps: list[str],
) -> list[str]:
    completed_step_set = set(completed_steps)
    reasons: list[str] = []
    for step in _step_statuses(payload):
        name = step.get("name")
        if not isinstance(name, str) or name not in completed_step_set:
            continue
        log_path = step.get("log_path")
        if isinstance(log_path, str) and step.get("log_exists") is True:
            continue
        reasons.append(f"completed_step_log_missing:{name}")
    return sorted(set(reasons))


def _required_return_code_reasons(
    *,
    mode: str | None,
    return_code: int | None,
    return_code_parse_reasons: list[str],
) -> list[str]:
    if mode not in {"execute_preflight_only", "execute"}:
        return []
    if return_code is None and not return_code_parse_reasons:
        return ["manifest_return_code_missing"]
    return []


def _dry_run_consistency_reasons(
    *,
    payload: dict[str, Any],
    mode: str | None,
    failed_step: str | None,
    failed_step_parse_reasons: list[str],
    completed_steps: list[str],
    completed_step_reasons: list[str],
    planned_step_reasons: list[str],
) -> list[str]:
    if mode != "dry_run":
        return []
    reasons: list[str] = []
    reasons.extend(planned_step_reasons)
    reasons.extend(completed_step_reasons)
    if failed_step is not None or failed_step_parse_reasons:
        reasons.append("manifest_dry_run_has_failed_step")
    if "return_code" in payload and payload.get("return_code") is not None:
        reasons.append("manifest_dry_run_has_return_code")
    if completed_steps:
        reasons.append("manifest_dry_run_has_completed_steps")
    return reasons


def _operator_status(
    payload: dict[str, Any],
    *,
    b3_summary_exists: bool,
    manifest_validation_status: object,
    preflight_status: object,
    post_run_audit_status: object,
) -> str:
    mode, mode_reasons = _required_string(payload, "mode")
    planned_steps = _planned_step_names(payload)
    planned_step_reasons = _planned_step_parse_reasons(payload)
    completed_steps, completed_step_reasons = _strict_string_list(
        payload,
        "completed_steps",
    )
    completed_step_reasons.extend(
        _completed_step_consistency_reasons(
            completed_steps=completed_steps,
            planned_steps=planned_steps,
        )
    )
    completed_step_log_reasons = _completed_step_log_reasons(payload, completed_steps)
    failed_step, failed_step_reasons = _optional_string(payload, "failed_step")
    return_code, return_code_reasons = _optional_int(payload, "return_code")
    return_code_reasons.extend(
        _required_return_code_reasons(
            mode=mode,
            return_code=return_code,
            return_code_parse_reasons=return_code_reasons,
        )
    )
    dry_run_reasons = _dry_run_consistency_reasons(
        payload=payload,
        mode=mode,
        failed_step=failed_step,
        failed_step_parse_reasons=failed_step_reasons,
        completed_steps=completed_steps,
        completed_step_reasons=completed_step_reasons,
        planned_step_reasons=planned_step_reasons,
    )

    if mode == "dry_run":
        if (
            not mode_reasons
            and not dry_run_reasons
            and not planned_step_reasons
            and not completed_step_reasons
            and not completed_step_log_reasons
            and not failed_step_reasons
            and not return_code_reasons
        ):
            return "operator_dry_run"
        return "operator_pipeline_incomplete"
    if failed_step is not None or (return_code is not None and return_code != 0):
        return "operator_pipeline_failed"
    if mode == "execute_preflight_only" and return_code == 0:
        if (
            planned_steps
            and completed_steps == planned_steps
            and not mode_reasons
            and not planned_step_reasons
            and not completed_step_reasons
            and not completed_step_log_reasons
            and not failed_step_reasons
            and not return_code_reasons
            and manifest_validation_status == "valid"
            and preflight_status == "passed"
        ):
            return "operator_preflight_passed"
    if mode == "execute" and return_code == 0:
        if (
            planned_steps
            and completed_steps == planned_steps
            and not mode_reasons
            and not planned_step_reasons
            and not completed_step_reasons
            and not completed_step_log_reasons
            and not failed_step_reasons
            and not return_code_reasons
            and b3_summary_exists
            and post_run_audit_status == "passed"
        ):
            return "operator_pipeline_passed"
    return "operator_pipeline_incomplete"


def _status_reasons(
    payload: dict[str, Any],
    *,
    status: str,
    b3_summary_exists: bool,
    manifest_validation_status: object,
    preflight_status: object,
    post_run_audit_status: object,
) -> list[str]:
    if status in {"operator_dry_run", "operator_preflight_passed", "operator_pipeline_passed"}:
        return []

    reasons: list[str] = []
    mode, mode_reasons = _required_string(payload, "mode")
    failed_step, failed_step_reasons = _optional_string(payload, "failed_step")
    return_code, return_code_reasons = _optional_int(payload, "return_code")
    return_code_reasons.extend(
        _required_return_code_reasons(
            mode=mode,
            return_code=return_code,
            return_code_parse_reasons=return_code_reasons,
        )
    )
    dry_run_reasons = _dry_run_consistency_reasons(
        payload=payload,
        mode=mode,
        failed_step=failed_step,
        failed_step_parse_reasons=failed_step_reasons,
        completed_steps=[],
        completed_step_reasons=[],
        planned_step_reasons=[],
    )
    reasons.extend(mode_reasons)
    reasons.extend(failed_step_reasons)
    reasons.extend(return_code_reasons)
    reasons.extend(dry_run_reasons)
    if failed_step is not None:
        reasons.append(f"failed_step:{failed_step}")
    if return_code is not None and return_code != 0:
        reasons.append(f"nonzero_return_code:{return_code}")
    if status == "operator_pipeline_failed":
        return reasons

    planned_steps = _planned_step_names(payload)
    planned_step_reasons = _planned_step_parse_reasons(payload)
    completed_steps, completed_step_reasons = _strict_string_list(
        payload,
        "completed_steps",
    )
    completed_step_reasons.extend(
        _completed_step_consistency_reasons(
            completed_steps=completed_steps,
            planned_steps=planned_steps,
        )
    )
    completed_step_log_reasons = _completed_step_log_reasons(payload, completed_steps)
    if mode == "dry_run":
        reasons.extend(
            _dry_run_consistency_reasons(
                payload=payload,
                mode=mode,
                failed_step=failed_step,
                failed_step_parse_reasons=failed_step_reasons,
                completed_steps=completed_steps,
                completed_step_reasons=completed_step_reasons,
                planned_step_reasons=planned_step_reasons,
            )
        )
        return sorted(set(reasons))
    reasons.extend(planned_step_reasons)
    reasons.extend(completed_step_reasons)
    reasons.extend(completed_step_log_reasons)
    if mode != "dry_run" and planned_steps and completed_steps != planned_steps:
        reasons.append("planned_steps_not_completed")

    if mode == "execute_preflight_only":
        if manifest_validation_status != "valid":
            reasons.append("manifest_validation_not_valid")
        if preflight_status != "passed":
            reasons.append("preflight_not_passed")
    elif mode == "execute":
        if not b3_summary_exists:
            reasons.append("missing_b3_summary")
        if post_run_audit_status != "passed":
            reasons.append("post_run_audit_not_passed")
    elif not mode_reasons and mode not in {"dry_run", "execute_preflight_only", "execute"}:
        reasons.append("unknown_operator_mode")

    return reasons


def _nested_status(path: Path | None, filename: str) -> dict[str, Any] | None:
    if path is None:
        return None
    return _load_dict(path / filename)


def _b3_summary(tight_b3_dir: Path | None) -> dict[str, object]:
    summary_path = (
        tight_b3_dir / "b3_laplace_map_summary.json"
        if tight_b3_dir is not None
        else None
    )
    summary = _load_dict(summary_path) if summary_path is not None else None
    return {
        "b3_summary_path": None if summary_path is None else str(summary_path),
        "b3_summary_exists": False if summary_path is None else summary_path.exists(),
        "b3_summary_n_rows": summary.get("n_rows") if isinstance(summary, dict) else None,
    }


def _post_run_audit_summary(audit_dir: Path | None) -> dict[str, object]:
    audit_summary_path = (
        audit_dir / "tight_retry_audit_summary.json" if audit_dir is not None else None
    )
    audit_summary = (
        _load_dict(audit_summary_path) if audit_summary_path is not None else None
    )
    return {
        "post_run_audit_summary_path": (
            None if audit_summary_path is None else str(audit_summary_path)
        ),
        "post_run_audit_summary_exists": (
            False if audit_summary_path is None else audit_summary_path.exists()
        ),
        "post_run_audit_status": (
            audit_summary.get("status") if isinstance(audit_summary, dict) else None
        ),
    }


def summarize_operator_run(path: Path) -> dict[str, object]:
    """Return a read-only artifact summary for one operator wrapper run.

    The summary intentionally uses manifest/artifact evidence only. It does not
    query process tables and never launches B3 inference.
    """

    operator_manifest = _manifest_path(path)
    payload = _load_dict(operator_manifest)
    if payload is None:
        raise SystemExit(f"operator manifest is not valid JSON object: {operator_manifest}")

    tight_b3_dir = _path_or_none(payload, "tight_b3_dir")
    manifest_validation_dir = _path_or_none(payload, "manifest_validation_dir")
    preflight_report = _path_or_none(payload, "preflight_report")
    audit_dir = _path_or_none(payload, "audit_dir")
    comparison_output_dir = _path_or_none(payload, "comparison_output_dir")
    dcm_only_output_dir = _path_or_none(payload, "dcm_only_output_dir")

    preflight = _load_dict(preflight_report) if preflight_report is not None else None
    manifest_validation = _nested_status(
        manifest_validation_dir,
        "tight_prior_manifest_validation.json",
    )
    anchor_scope_counts = None
    if isinstance(preflight, dict):
        anchor_scope_counts = preflight.get("anchor_scope_counts")
    if anchor_scope_counts is None and isinstance(manifest_validation, dict):
        anchor_scope_counts = manifest_validation.get("anchor_scope_counts")

    artifact_paths = {
        "tight_b3_dir": _path_record(tight_b3_dir),
        "manifest_validation_dir": _path_record(manifest_validation_dir),
        "preflight_report": _path_record(preflight_report),
        "audit_dir": _path_record(audit_dir),
        "comparison_output_dir": _path_record(comparison_output_dir),
        "dcm_only_output_dir": _path_record(dcm_only_output_dir),
    }

    b3_summary = _b3_summary(tight_b3_dir)
    post_run_audit_summary = _post_run_audit_summary(audit_dir)
    manifest_validation_status = (
        manifest_validation.get("status")
        if isinstance(manifest_validation, dict)
        else None
    )
    preflight_status = preflight.get("status") if isinstance(preflight, dict) else None

    status = _operator_status(
        payload,
        b3_summary_exists=bool(b3_summary["b3_summary_exists"]),
        manifest_validation_status=manifest_validation_status,
        preflight_status=preflight_status,
        post_run_audit_status=post_run_audit_summary["post_run_audit_status"],
    )
    manifest_expected_status = _string_or_none(payload, "expected_status")
    (
        manifest_status_guard_command,
        manifest_status_guard_parse_errors,
    ) = _strict_string_list_or_none(
        payload,
        "status_guard_command",
    )
    expected_status_guard_command = _expected_status_guard_command(
        tight_b3_dir,
        manifest_expected_status,
    )
    guard_consistency_status, guard_consistency_reasons = _guard_consistency(
        manifest_expected_status=manifest_expected_status,
        manifest_guard=manifest_status_guard_command,
        expected_guard=expected_status_guard_command,
        manifest_guard_parse_errors=manifest_status_guard_parse_errors,
    )
    summary: dict[str, object] = {
        "operator_manifest": str(operator_manifest),
        "status": status,
        "status_reasons": _status_reasons(
            payload,
            status=status,
            b3_summary_exists=bool(b3_summary["b3_summary_exists"]),
            manifest_validation_status=manifest_validation_status,
            preflight_status=preflight_status,
            post_run_audit_status=post_run_audit_summary["post_run_audit_status"],
        ),
        "mode": payload.get("mode"),
        "run_id": payload.get("run_id"),
        "return_code": payload.get("return_code"),
        "failed_step": payload.get("failed_step"),
        "manifest_expected_status": manifest_expected_status,
        "manifest_status_guard_command": manifest_status_guard_command,
        "expected_status_guard_command": expected_status_guard_command,
        "manifest_status_guard_command_matches_expected": _guard_matches_expected(
            manifest_status_guard_command,
            expected_status_guard_command,
        ),
        "manifest_guard_consistency_status": guard_consistency_status,
        "manifest_guard_consistency_reasons": guard_consistency_reasons,
        "completed_steps": _strict_string_list(payload, "completed_steps")[0],
        "planned_steps": [
            step.get("name")
            for step in _planned_steps(payload)
            if isinstance(step.get("name"), str)
        ],
        "step_statuses": _step_statuses(payload),
        "artifact_paths": artifact_paths,
        "preflight_status": preflight_status,
        "manifest_validation_status": manifest_validation_status,
        "prior_source": (
            manifest_validation.get("prior_source")
            if isinstance(manifest_validation, dict)
            else None
        ),
        "anchor_scope_counts": anchor_scope_counts,
    }
    summary.update(b3_summary)
    summary.update(post_run_audit_summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = summarize_operator_run(args.path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.require_status is not None and summary["status"] != args.require_status:
        print(
            f"required operator status {args.require_status!r}, "
            f"actual status {summary['status']!r}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if (
        args.require_manifest_guard_consistent
        and summary["manifest_guard_consistency_status"] != "valid"
    ):
        print(
            "required manifest guard consistency 'valid', "
            f"actual consistency {summary['manifest_guard_consistency_status']!r}; "
            f"reasons={summary['manifest_guard_consistency_reasons']!r}",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
