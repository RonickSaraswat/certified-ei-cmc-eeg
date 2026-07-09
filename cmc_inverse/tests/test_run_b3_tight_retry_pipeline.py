from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmc_inverse.scripts.run_b3_tight_retry_pipeline import (
    build_pipeline_plan,
    main,
    parse_args,
)


def test_parse_args_defaults_to_safe_dry_run() -> None:
    args = parse_args([])

    assert args.execute is False
    assert args.preflight_only is False
    assert args.snr == 40.0
    assert args.tight_prior_scale == 1.0
    assert args.n_samples == 1
    assert args.n_steps == 160
    assert args.max_iters == 200


def test_build_pipeline_plan_orders_gates_before_heavy_run(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ]
    )

    plan = build_pipeline_plan(args)

    assert [step.name for step in plan.steps] == [
        "manifest_validate",
        "readiness_preflight",
        "tight_retry",
        "post_run_audit",
    ]
    assert (
        plan.tight_b3_dir
        == tmp_path
        / "results"
        / "b3_prod_seed11_n1_snr40_tight_anchored_unit"
    )
    assert (
        plan.audit_dir
        == tmp_path
        / "reports"
        / "b3_tight_retry_audit_seed11_n1_snr40_unit"
    )

    manifest_step = plan.steps[0]
    assert "--validate-tight-prior-manifest-only" in manifest_step.command
    assert "--tight-prior-manifest" in manifest_step.command
    assert "--tight-prior-scale" in manifest_step.command
    assert manifest_step.command[manifest_step.command.index("--tight-prior-scale") + 1] == "1"

    heavy_step = plan.steps[2]
    assert heavy_step.name == "tight_retry"
    assert "--prior-regimes" in heavy_step.command
    assert heavy_step.command[heavy_step.command.index("--prior-regimes") + 1] == "tight_dcm"
    assert "--tight-prior-manifest" in heavy_step.command
    assert "--tight-prior-scale" in heavy_step.command


def test_build_pipeline_plan_names_artifacts_from_run_dimensions(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
            "--seed",
            "23",
            "--n-samples",
            "8",
            "--snr",
            "1000",
        ]
    )

    plan = build_pipeline_plan(args)

    assert (
        plan.tight_b3_dir
        == tmp_path
        / "results"
        / "b3_prod_seed23_n8_snr1000_tight_anchored_unit"
    )
    assert (
        plan.preflight_report
        == tmp_path
        / "reports"
        / "b3_tight_retry_preflight_seed23_n8_snr1000_unit.json"
    )
    assert (
        plan.manifest_validation_dir
        == tmp_path
        / "results"
        / "tight_prior_manifest_preflight_seed23_n8_snr1000_unit"
    )
    assert (
        plan.audit_dir
        == tmp_path
        / "reports"
        / "b3_tight_retry_audit_seed23_n8_snr1000_unit"
    )
    audit_step = plan.steps[-1]
    assert audit_step.command[audit_step.command.index("--comparison-output-dir") + 1] == str(
        tmp_path / "reports" / "b3_certificate_comparison_seed23_n8_snr1000_unit"
    )
    assert audit_step.command[audit_step.command.index("--dcm-only-output-dir") + 1] == str(
        tmp_path
        / "reports"
        / "b3_certificate_comparison_seed23_n8_snr1000_dcm_anchored_unit"
    )


def test_build_pipeline_plan_respects_explicit_comparison_dirs(tmp_path: Path) -> None:
    comparison_dir = tmp_path / "custom_comparison"
    dcm_dir = tmp_path / "custom_dcm"
    args = parse_args(
        [
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
            "--comparison-output-dir",
            str(comparison_dir),
            "--dcm-only-output-dir",
            str(dcm_dir),
        ]
    )

    plan = build_pipeline_plan(args)
    audit_step = plan.steps[-1]

    assert audit_step.command[audit_step.command.index("--comparison-output-dir") + 1] == str(
        comparison_dir
    )
    assert audit_step.command[audit_step.command.index("--dcm-only-output-dir") + 1] == str(
        dcm_dir
    )


def test_preflight_only_plan_omits_heavy_and_audit(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--preflight-only",
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ]
    )

    plan = build_pipeline_plan(args)

    assert [step.name for step in plan.steps] == [
        "manifest_validate",
        "readiness_preflight",
    ]
    assert (
        plan.tight_b3_dir
        == tmp_path
        / "results"
        / "b3_tight_retry_preflight_operator_seed11_n1_snr40_unit"
    )
    assert "b3_prod" not in str(plan.operator_manifest)


def test_main_dry_run_writes_operator_manifest_without_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_runner(command: list[str], log_path: Path) -> int:
        calls.append(command)
        log_path.write_text("should not be called in dry run\n", encoding="utf-8")
        return 0

    monkeypatch.chdir(tmp_path)
    exit_code = main(
        [
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ],
        runner=fake_runner,
    )

    assert exit_code == 0
    assert calls == []
    manifest = (
        tmp_path
        / "results"
        / "b3_prod_seed11_n1_snr40_tight_anchored_unit"
        / "operator_manifest.json"
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry_run"
    assert [step["name"] for step in payload["steps"]] == [
        "manifest_validate",
        "readiness_preflight",
        "tight_retry",
        "post_run_audit",
    ]
    assert payload["run_id"] == "unit"
    assert payload["expected_status"] == "operator_pipeline_passed"
    assert payload["status_guard_command"] == [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest.parent),
        "--require-status",
        "operator_pipeline_passed",
        "--require-manifest-guard-consistent",
    ]
    assert payload["comparison_output_dir"] == str(
        tmp_path / "reports" / "b3_certificate_comparison_seed11_n1_snr40_unit"
    )
    assert payload["dcm_only_output_dir"] == str(
        tmp_path
        / "reports"
        / "b3_certificate_comparison_seed11_n1_snr40_dcm_anchored_unit"
    )


def test_preflight_dry_run_manifest_records_preflight_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "--preflight-only",
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ]
    )

    assert exit_code == 0
    manifest = (
        tmp_path
        / "results"
        / "b3_tight_retry_preflight_operator_seed11_n1_snr40_unit"
        / "operator_manifest.json"
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["expected_status"] == "operator_preflight_passed"
    assert payload["status_guard_command"] == [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(manifest.parent),
        "--require-status",
        "operator_preflight_passed",
        "--require-manifest-guard-consistent",
    ]


def test_main_dry_run_prints_exact_full_pipeline_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ]
    )

    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "Post-run guard:" in stdout
    assert "python -m cmc_inverse.scripts.summarize_b3_tight_retry_pipeline" in stdout
    assert (
        str(tmp_path / "results" / "b3_prod_seed11_n1_snr40_tight_anchored_unit")
        in stdout
    )
    assert "--require-status operator_pipeline_passed" in stdout
    assert "--require-manifest-guard-consistent" in stdout


def test_main_preflight_dry_run_prints_exact_preflight_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "--preflight-only",
            "--run-id",
            "unit",
            "--output-root",
            str(tmp_path / "results"),
            "--reports-root",
            str(tmp_path / "reports"),
        ]
    )

    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "Post-run guard:" in stdout
    assert (
        str(
            tmp_path
            / "results"
            / "b3_tight_retry_preflight_operator_seed11_n1_snr40_unit"
        )
        in stdout
    )
    assert "--require-status operator_preflight_passed" in stdout
    assert "--require-manifest-guard-consistent" in stdout
    assert "operator_pipeline_passed" not in stdout


def test_main_refuses_existing_b3_artifacts_before_writing_manifest(
    tmp_path: Path,
) -> None:
    args = [
        "--run-id",
        "unit",
        "--output-root",
        str(tmp_path / "results"),
        "--reports-root",
        str(tmp_path / "reports"),
        "--execute",
    ]
    plan = build_pipeline_plan(parse_args(args))
    plan.tight_b3_dir.mkdir(parents=True)
    (plan.tight_b3_dir / "b3_laplace_map_summary.json").write_text(
        "{}\n",
        encoding="utf-8",
    )
    plan.operator_manifest.write_text("old manifest\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(command: list[str], log_path: Path) -> int:
        calls.append(command)
        return 0

    exit_code = main(args, runner=fake_runner)

    assert exit_code == 2
    assert calls == []
    assert plan.operator_manifest.read_text(encoding="utf-8") == "old manifest\n"


def test_main_allows_execute_after_dry_run_only_artifacts(tmp_path: Path) -> None:
    args = [
        "--run-id",
        "unit",
        "--output-root",
        str(tmp_path / "results"),
        "--reports-root",
        str(tmp_path / "reports"),
        "--preflight-only",
        "--execute",
    ]
    plan = build_pipeline_plan(parse_args(args))
    (plan.tight_b3_dir / "operator_logs").mkdir(parents=True)
    plan.operator_manifest.parent.mkdir(parents=True, exist_ok=True)
    plan.operator_manifest.write_text("dry-run manifest\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(command: list[str], log_path: Path) -> int:
        calls.append(command)
        return 0

    exit_code = main(args, runner=fake_runner)

    assert exit_code == 0
    assert len(calls) == 2


def test_main_refuses_existing_comparison_reports_on_full_execute(
    tmp_path: Path,
) -> None:
    args = [
        "--run-id",
        "unit",
        "--output-root",
        str(tmp_path / "results"),
        "--reports-root",
        str(tmp_path / "reports"),
        "--execute",
    ]
    plan = build_pipeline_plan(parse_args(args))
    audit_step = plan.steps[-1]
    comparison_dir = Path(
        audit_step.command[audit_step.command.index("--comparison-output-dir") + 1]
    )
    comparison_dir.mkdir(parents=True)
    (comparison_dir / "FINDINGS.md").write_text("old report\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_runner(command: list[str], log_path: Path) -> int:
        calls.append(command)
        return 0

    exit_code = main(args, runner=fake_runner)

    assert exit_code == 2
    assert calls == []


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("option", "value"),
    [
        ("--snr", "0"),
        ("--snr", "nan"),
        ("--n-samples", "0"),
        ("--n-steps", "0"),
        ("--seed", "-1"),
        ("--target-noise-seed", "-1"),
        ("--max-iters", "0"),
        ("--gradient-tol", "0"),
        ("--line-search-shrink", "0"),
        ("--line-search-shrink", "1"),
        ("--noise-floor-min-fraction", "-0.01"),
        ("--noise-floor-min-fraction", "1.01"),
        ("--tight-prior-scale", "0"),
    ],
)
def test_main_rejects_invalid_run_parameters_before_manifest(
    tmp_path: Path,
    option: str,
    value: str,
) -> None:
    args = [
        "--run-id",
        "unit",
        "--output-root",
        str(tmp_path / "results"),
        "--reports-root",
        str(tmp_path / "reports"),
        option,
        value,
        "--execute",
    ]
    calls: list[list[str]] = []

    def fake_runner(command: list[str], log_path: Path) -> int:
        calls.append(command)
        return 0

    exit_code = main(args, runner=fake_runner)

    assert exit_code == 2
    assert calls == []
    assert not list((tmp_path / "results").glob("**/operator_manifest.json"))
