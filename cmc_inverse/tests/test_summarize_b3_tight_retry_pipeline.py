from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmc_inverse.scripts.summarize_b3_tight_retry_pipeline import (
    main,
    summarize_operator_run,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_step_logs(payload: dict[str, object], step_names: set[str]) -> None:
    steps = payload["steps"]
    assert isinstance(steps, list)
    for step in steps:
        assert isinstance(step, dict)
        if step.get("name") not in step_names:
            continue
        log_path = step["log_path"]
        assert isinstance(log_path, str)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"{step['name']} ok\n", encoding="utf-8")


def _operator_manifest(
    root: Path,
    *,
    mode: str,
    completed_steps: list[object],
    failed_step: str | None = None,
    return_code: int | None = None,
) -> Path:
    tight_b3_dir = root / "b3_prod_seed11_n1_snr40_tight_anchored_test"
    manifest_validation_dir = root / "tight_prior_manifest_preflight_seed11_n1_snr40_test"
    reports = root / "reports"
    log_dir = tight_b3_dir / "operator_logs"
    steps = [
        {
            "name": "manifest_validate",
            "command": ["python", "-m", "cmc_inverse.scripts.run_b3_laplace_map_contrasts"],
            "log_path": str(log_dir / "01_manifest_validate.log"),
        },
        {
            "name": "readiness_preflight",
            "command": ["python", "-m", "cmc_inverse.scripts.preflight_b3_tight_retry"],
            "log_path": str(log_dir / "02_readiness_preflight.log"),
        },
    ]
    if mode == "execute":
        steps.extend(
            [
                {
                    "name": "tight_retry",
                    "command": [
                        "python",
                        "-m",
                        "cmc_inverse.scripts.run_b3_laplace_map_contrasts",
                    ],
                    "log_path": str(log_dir / "03_tight_retry.log"),
                },
                {
                    "name": "post_run_audit",
                    "command": [
                        "python",
                        "-m",
                        "cmc_inverse.scripts.audit_b3_tight_retry",
                    ],
                    "log_path": str(log_dir / "04_post_run_audit.log"),
                },
            ]
        )

    manifest_path = tight_b3_dir / "operator_manifest.json"
    _write_json(
        manifest_path,
        {
            "mode": mode,
            "run_id": "test",
            "tight_b3_dir": str(tight_b3_dir),
            "manifest_validation_dir": str(manifest_validation_dir),
            "preflight_report": str(reports / "b3_tight_retry_preflight.json"),
            "audit_dir": str(reports / "b3_tight_retry_audit"),
            "comparison_output_dir": str(reports / "b3_certificate_comparison"),
            "dcm_only_output_dir": str(reports / "b3_certificate_comparison_dcm"),
            "operator_manifest": str(manifest_path),
            "completed_steps": completed_steps,
            "failed_step": failed_step,
            "return_code": return_code,
            "steps": steps,
        },
    )
    return manifest_path


def test_summarize_preflight_operator_parses_steps_and_readiness_status(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    Path(payload["steps"][0]["log_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(payload["steps"][0]["log_path"]).write_text("manifest ok\n", encoding="utf-8")
    Path(payload["steps"][1]["log_path"]).write_text("preflight ok\n", encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {
            "status": "valid",
            "prior_source": "manifest:test",
            "anchor_scope_counts": {"dcm_spm_cmc": 11, "sensitivity": 2},
        },
    )
    _write_json(
        Path(payload["preflight_report"]),
        {
            "status": "passed",
            "snr": 40.0,
            "anchor_scope_counts": {"dcm_spm_cmc": 11, "sensitivity": 2},
        },
    )

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_preflight_passed"
    assert summary["status_reasons"] == []
    assert summary["mode"] == "execute_preflight_only"
    assert summary["completed_steps"] == ["manifest_validate", "readiness_preflight"]
    assert summary["planned_steps"] == ["manifest_validate", "readiness_preflight"]
    step_statuses = summary["step_statuses"]
    assert isinstance(step_statuses, list)
    assert [step["log_exists"] for step in step_statuses] == [True, True]
    assert [step["completed"] for step in step_statuses] == [True, True]
    assert summary["preflight_status"] == "passed"
    assert summary["manifest_validation_status"] == "valid"
    assert summary["anchor_scope_counts"] == {"dcm_spm_cmc": 11, "sensitivity": 2}


def test_summarize_rejects_non_string_completed_step_item(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight", 3],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_completed_steps_non_string_item" in status_reasons


def test_summarize_reports_unknown_completed_step(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight", "ghost_step"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_completed_steps_unknown:ghost_step" in status_reasons


def test_summarize_reports_duplicate_completed_step(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=[
            "manifest_validate",
            "readiness_preflight",
            "readiness_preflight",
        ],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_completed_steps_duplicate:readiness_preflight" in status_reasons


def test_summarize_rejects_non_dict_planned_step_item(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"].append("not-a-step-dict")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_non_dict_item" in status_reasons


def test_summarize_rejects_planned_step_without_string_name(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"].append(
        {
            "name": 7,
            "command": ["python", "-m", "cmc_inverse.scripts.noop"],
            "log_path": "operator_logs/03_bad.log",
        }
    )
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_name_non_string" in status_reasons


def test_summarize_rejects_planned_step_missing_command(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["steps"][0]["command"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_command_missing" in status_reasons


def test_summarize_rejects_planned_step_command_not_list(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"][0]["command"] = (
        "python -m cmc_inverse.scripts.run_b3_laplace_map_contrasts"
    )
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_command_not_list" in status_reasons


def test_summarize_rejects_planned_step_command_non_string_item(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"][0]["command"] = [
        "python",
        "-m",
        7,
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_command_non_string_item" in status_reasons


def test_summarize_rejects_non_string_failed_step(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["failed_step"] = 7
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_failed_step_non_string" in status_reasons


def test_summarize_reports_missing_mode(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["mode"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_mode_missing" in status_reasons


def test_summarize_rejects_non_string_mode(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["mode"] = 7
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_mode_non_string" in status_reasons


def test_summarize_rejects_boolean_return_code(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["return_code"] = False
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_return_code_bool" in status_reasons


def test_summarize_rejects_non_integer_return_code(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["return_code"] = "0"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_return_code_non_integer" in status_reasons


def test_summarize_reports_null_return_code_for_preflight_operator(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_return_code_missing" in status_reasons


def test_summarize_reports_missing_return_code_for_preflight_operator(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["return_code"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_return_code_missing" in status_reasons


def test_summarize_preflight_operator_without_reports_is_incomplete(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_step_logs(payload, {"manifest_validate", "readiness_preflight"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    assert summary["status_reasons"] == [
        "manifest_validation_not_valid",
        "preflight_not_passed",
    ]
    assert summary["preflight_status"] is None
    assert summary["manifest_validation_status"] is None


def test_summarize_preflight_operator_without_completed_log_is_incomplete(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_step_logs(payload, {"manifest_validate"})
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "completed_step_log_missing:readiness_preflight" in status_reasons


def test_summarize_rejects_planned_step_log_path_non_string(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute_preflight_only",
        completed_steps=["manifest_validate", "readiness_preflight"],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"][0]["log_path"] = 7
    _write_step_logs(payload, {"readiness_preflight"})
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_json(
        Path(payload["manifest_validation_dir"]) / "tight_prior_manifest_validation.json",
        {"status": "valid"},
    )
    _write_json(Path(payload["preflight_report"]), {"status": "passed"})

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_log_path_non_string" in status_reasons


def test_summarize_failed_execute_operator_reports_failed_step(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute",
        completed_steps=["manifest_validate", "readiness_preflight"],
        failed_step="tight_retry",
        return_code=1,
    )

    summary = summarize_operator_run(manifest_path)

    assert summary["status"] == "operator_pipeline_failed"
    assert summary["status_reasons"] == [
        "failed_step:tight_retry",
        "nonzero_return_code:1",
    ]
    assert summary["mode"] == "execute"
    assert summary["failed_step"] == "tight_retry"
    assert summary["return_code"] == 1
    step_statuses = summary["step_statuses"]
    assert isinstance(step_statuses, list)
    statuses = {step["name"]: step for step in step_statuses}
    assert statuses["manifest_validate"]["completed"] is True
    assert statuses["tight_retry"]["failed"] is True
    assert statuses["post_run_audit"]["completed"] is False


def test_summarize_completed_execute_operator_detects_summary_artifact(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute",
        completed_steps=[
            "manifest_validate",
            "readiness_preflight",
            "tight_retry",
            "post_run_audit",
        ],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_step_logs(
        payload,
        {"manifest_validate", "readiness_preflight", "tight_retry", "post_run_audit"},
    )
    _write_json(Path(payload["tight_b3_dir"]) / "b3_laplace_map_summary.json", {"n_rows": 8})
    _write_json(
        Path(payload["audit_dir"]) / "tight_retry_audit_summary.json",
        {"status": "passed"},
    )

    summary = summarize_operator_run(manifest_path)

    assert summary["status"] == "operator_pipeline_passed"
    assert summary["status_reasons"] == []
    assert summary["b3_summary_exists"] is True
    assert summary["b3_summary_n_rows"] == 8
    assert summary["post_run_audit_status"] == "passed"


def test_summarize_completed_execute_without_summary_is_incomplete(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute",
        completed_steps=[
            "manifest_validate",
            "readiness_preflight",
            "tight_retry",
            "post_run_audit",
        ],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_step_logs(
        payload,
        {"manifest_validate", "readiness_preflight", "tight_retry", "post_run_audit"},
    )

    summary = summarize_operator_run(manifest_path)

    assert summary["status"] == "operator_pipeline_incomplete"
    assert summary["status_reasons"] == [
        "missing_b3_summary",
        "post_run_audit_not_passed",
    ]
    assert summary["b3_summary_exists"] is False


def test_summarize_completed_execute_without_passed_audit_is_incomplete(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="execute",
        completed_steps=[
            "manifest_validate",
            "readiness_preflight",
            "tight_retry",
            "post_run_audit",
        ],
        return_code=0,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_step_logs(
        payload,
        {"manifest_validate", "readiness_preflight", "tight_retry", "post_run_audit"},
    )
    _write_json(Path(payload["tight_b3_dir"]) / "b3_laplace_map_summary.json", {"n_rows": 8})

    summary = summarize_operator_run(manifest_path)

    assert summary["status"] == "operator_pipeline_incomplete"
    assert summary["status_reasons"] == ["post_run_audit_not_passed"]
    assert summary["b3_summary_exists"] is True
    assert summary["post_run_audit_status"] is None


def test_summarize_cli_prints_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )

    main([str(manifest_path.parent)])

    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "operator_dry_run"
    assert summary["operator_manifest"] == str(manifest_path)


def test_summarize_rejects_dry_run_with_failed_step(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        failed_step="manifest_validate",
        return_code=None,
    )

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_dry_run_has_failed_step" in status_reasons


def test_summarize_rejects_dry_run_with_return_code(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=0,
    )

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_dry_run_has_return_code" in status_reasons


def test_summarize_rejects_dry_run_with_completed_steps(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=["manifest_validate"],
        return_code=None,
    )

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_dry_run_has_completed_steps" in status_reasons


def test_summarize_rejects_dry_run_with_malformed_planned_step(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["steps"].append("not-a-step-dict")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["status"] == "operator_pipeline_incomplete"
    status_reasons = summary["status_reasons"]
    assert isinstance(status_reasons, list)
    assert "manifest_steps_non_dict_item" in status_reasons


def test_summarize_exposes_manifest_expected_status_and_guard(
    tmp_path: Path,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    guard = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
    ]
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = guard
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_expected_status"] == "operator_pipeline_passed"
    assert summary["manifest_status_guard_command"] == guard
    assert summary["expected_status_guard_command"] == guard
    assert summary["manifest_status_guard_command_matches_expected"] is True
    assert summary["manifest_guard_consistency_status"] == "valid"
    assert summary["manifest_guard_consistency_reasons"] == []


def test_summarize_old_manifest_guard_fields_are_none(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_expected_status"] is None
    assert summary["manifest_status_guard_command"] is None
    assert summary["expected_status_guard_command"] is None
    assert summary["manifest_status_guard_command_matches_expected"] is None
    assert summary["manifest_guard_consistency_status"] == "not_recorded"
    assert summary["manifest_guard_consistency_reasons"] == ["manifest_guard_not_recorded"]


def test_summarize_detects_stale_manifest_guard_command(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_guard = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
    ]
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        "results_inference_calibration/stale_path",
        "--require-status",
        "operator_pipeline_passed",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["expected_status_guard_command"] == expected_guard
    assert summary["manifest_status_guard_command_matches_expected"] is False
    assert summary["manifest_guard_consistency_status"] == "mismatch"
    assert summary["manifest_guard_consistency_reasons"] == [
        "manifest_status_guard_command_mismatch"
    ]


def test_summarize_detects_incomplete_manifest_guard_metadata(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_pipeline_passed"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_guard_consistency_status"] == "incomplete"
    assert summary["manifest_guard_consistency_reasons"] == [
        "manifest_status_guard_command_missing"
    ]


def test_summarize_rejects_unknown_manifest_expected_status(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_typo_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_typo_passed",
        "--require-manifest-guard-consistent",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_expected_status"] == "operator_typo_passed"
    assert summary["expected_status_guard_command"] is None
    assert summary["manifest_status_guard_command_matches_expected"] is False
    assert summary["manifest_guard_consistency_status"] == "invalid"
    assert summary["manifest_guard_consistency_reasons"] == [
        "manifest_expected_status_unknown:operator_typo_passed",
        "expected_status_guard_command_unavailable",
    ]


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "expected_status",
    ["operator_dry_run", "operator_pipeline_failed"],
)
def test_summarize_rejects_non_post_run_success_manifest_expected_status(
    tmp_path: Path,
    expected_status: str,
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = expected_status
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        expected_status,
        "--require-manifest-guard-consistent",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_expected_status"] == expected_status
    assert summary["expected_status_guard_command"] is None
    assert summary["manifest_status_guard_command_matches_expected"] is False
    assert summary["manifest_guard_consistency_status"] == "invalid"
    assert summary["manifest_guard_consistency_reasons"] == [
        f"manifest_expected_status_not_post_run_success:{expected_status}",
        "expected_status_guard_command_unavailable",
    ]


def test_summarize_rejects_non_string_manifest_guard_items(tmp_path: Path) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
        3,
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = summarize_operator_run(manifest_path.parent)

    assert summary["manifest_status_guard_command"] is None
    assert summary["manifest_status_guard_command_matches_expected"] is False
    assert summary["manifest_guard_consistency_status"] == "invalid"
    assert summary["manifest_guard_consistency_reasons"] == [
        "manifest_status_guard_command_non_string_item"
    ]


def test_summarize_cli_require_guard_consistency_fails_when_guard_has_non_string_item(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
        3,
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main([str(manifest_path.parent), "--require-manifest-guard-consistent"])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["manifest_guard_consistency_status"] == "invalid"
    assert "actual consistency 'invalid'" in captured.err
    assert "manifest_status_guard_command_non_string_item" in captured.err


def test_summarize_cli_require_guard_consistency_fails_when_expected_status_unknown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_typo_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_typo_passed",
        "--require-manifest-guard-consistent",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main([str(manifest_path.parent), "--require-manifest-guard-consistent"])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["manifest_guard_consistency_status"] == "invalid"
    assert "actual consistency 'invalid'" in captured.err
    assert "manifest_expected_status_unknown:operator_typo_passed" in captured.err


def test_summarize_cli_require_guard_consistency_passes_when_valid(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest_path.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    main([str(manifest_path.parent), "--require-manifest-guard-consistent"])

    summary = json.loads(capsys.readouterr().out)
    assert summary["manifest_guard_consistency_status"] == "valid"


def test_summarize_cli_require_guard_consistency_fails_when_stale(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["expected_status"] = "operator_pipeline_passed"
    payload["status_guard_command"] = [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        "results_inference_calibration/stale_path",
        "--require-status",
        "operator_pipeline_passed",
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main([str(manifest_path.parent), "--require-manifest-guard-consistent"])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["manifest_guard_consistency_status"] == "mismatch"
    assert "required manifest guard consistency 'valid'" in captured.err
    assert "actual consistency 'mismatch'" in captured.err


def test_summarize_cli_require_guard_consistency_fails_for_old_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )

    with pytest.raises(SystemExit) as exc_info:
        main([str(manifest_path.parent), "--require-manifest-guard-consistent"])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["manifest_guard_consistency_status"] == "not_recorded"
    assert "required manifest guard consistency 'valid'" in captured.err
    assert "actual consistency 'not_recorded'" in captured.err


def test_summarize_cli_require_status_passes_when_status_matches(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )

    main([str(manifest_path.parent), "--require-status", "operator_dry_run"])

    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "operator_dry_run"


def test_summarize_cli_require_status_fails_when_status_mismatches(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _operator_manifest(
        tmp_path,
        mode="dry_run",
        completed_steps=[],
        return_code=None,
    )

    with pytest.raises(SystemExit) as exc_info:
        main([str(manifest_path.parent), "--require-status", "operator_pipeline_passed"])

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["status"] == "operator_dry_run"
    assert "required operator status 'operator_pipeline_passed'" in captured.err
    assert "actual status 'operator_dry_run'" in captured.err


def test_summarize_missing_operator_manifest_exits_nonzero(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="operator manifest not found"):
        summarize_operator_run(tmp_path / "missing")
