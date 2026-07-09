from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cmc_inverse.scripts.audit_b3_runs import audit_b3_run, main


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_audit_b3_run_marks_summary_and_rows_complete(tmp_path: Path) -> None:
    run_dir = tmp_path / "b3_complete"
    run_dir.mkdir()
    _write_json(
        run_dir / "run_manifest.json",
        {
            "script": "cmc_inverse.scripts.run_b3_laplace_map_contrasts",
            "started_unix": 1782855673.0,
            "args": {
                "n_samples": 1,
                "n_steps": 160,
                "snrs": [40.0],
                "prior_regimes": ["matched_simulator", "tight_dcm"],
            },
        },
    )
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 2})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [
            {"contrast": "global_H_e_minus_H_i", "map_converged": "True"},
            {"contrast": "eigenmode_0", "map_converged": "True"},
        ],
    )
    (run_dir / "map_diagnostics.jsonl").write_text(
        '{"map_converged": true}\n{"map_converged": true}\n',
        encoding="utf-8",
    )
    (run_dir / "progress.jsonl").write_text(
        '{"event": "job_start"}\n{"event": "job_done"}\n',
        encoding="utf-8",
    )

    audit = audit_b3_run(run_dir)

    assert audit["status"] == "complete"
    assert audit["reason"] == "summary_and_contrast_rows_present"
    assert audit["summary_n_rows"] == 2
    assert audit["csv_n_rows"] == 2
    assert audit["n_diagnostics"] == 2
    assert audit["n_progress_events"] == 2
    assert audit["last_progress_event"] == "job_done"
    assert audit["n_samples"] == 1
    assert audit["n_steps"] == 160
    assert audit["snrs"] == [40.0]
    assert audit["prior_regimes"] == ["matched_simulator", "tight_dcm"]


def test_audit_b3_run_marks_manifest_only_directory_incomplete(tmp_path: Path) -> None:
    run_dir = tmp_path / "b3_aborted"
    run_dir.mkdir()
    _write_json(
        run_dir / "run_manifest.json",
        {
            "script": "cmc_inverse.scripts.run_b3_laplace_map_contrasts",
            "args": {
                "n_samples": 3,
                "n_steps": 160,
                "snrs": [3.0, 40.0, 1000.0],
                "prior_regimes": ["matched_simulator", "tight_dcm"],
            },
        },
    )

    audit = audit_b3_run(run_dir)

    assert audit["status"] == "incomplete"
    assert audit["reason"] == "run_manifest_without_completed_outputs"
    assert audit["has_manifest"] is True
    assert audit["has_summary"] is False
    assert audit["has_contrast_rows"] is False
    assert audit["n_samples"] == 3
    assert audit["snrs"] == [3.0, 40.0, 1000.0]


def test_audit_b3_run_marks_preflight_only_operator_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "b3_prod_seed11_n1_snr40_tight_anchored_preflight"
    run_dir.mkdir()
    _write_json(
        run_dir / "operator_manifest.json",
        {
            "mode": "execute_preflight_only",
            "completed_steps": ["manifest_validate", "readiness_preflight"],
            "return_code": 0,
        },
    )

    audit = audit_b3_run(run_dir)

    assert audit["status"] == "operator_preflight"
    assert audit["reason"] == "operator_preflight_only_without_map_outputs"
    assert audit["operator_mode"] == "execute_preflight_only"
    assert audit["has_operator_manifest"] is True
    assert audit["has_manifest"] is False
    assert audit["has_summary"] is False
    assert audit["has_contrast_rows"] is False


def test_audit_b3_run_marks_dry_run_operator_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "b3_tight_retry_preflight_operator_seed11_n1_snr40_dry"
    run_dir.mkdir()
    _write_json(
        run_dir / "operator_manifest.json",
        {
            "mode": "dry_run",
            "completed_steps": [],
            "return_code": None,
        },
    )

    audit = audit_b3_run(run_dir)

    assert audit["status"] == "operator_dry_run"
    assert audit["reason"] == "operator_dry_run_without_subprocess_outputs"
    assert audit["operator_mode"] == "dry_run"
    assert audit["has_operator_manifest"] is True
    assert audit["has_manifest"] is False
    assert audit["has_summary"] is False
    assert audit["has_contrast_rows"] is False


def test_audit_b3_run_marks_summary_csv_row_mismatch_partial(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "b3_mismatched"
    run_dir.mkdir()
    _write_json(
        run_dir / "run_manifest.json",
        {"script": "cmc_inverse.scripts.run_b3_laplace_map_contrasts"},
    )
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 3})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [
            {"contrast": "global_H_e_minus_H_i", "map_converged": "True"},
            {"contrast": "eigenmode_0", "map_converged": "True"},
        ],
    )

    audit = audit_b3_run(run_dir)

    assert audit["status"] == "partial"
    assert audit["reason"] == "summary_csv_row_count_mismatch"
    assert audit["summary_n_rows"] == 3
    assert audit["csv_n_rows"] == 2


def test_audit_b3_runs_cli_writes_jsonl(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    complete = tmp_path / "b3_complete"
    incomplete = tmp_path / "b3_incomplete"
    complete.mkdir()
    incomplete.mkdir()
    _write_json(complete / "run_manifest.json", {"args": {"n_samples": 1}})
    _write_json(complete / "b3_laplace_map_summary.json", {"n_rows": 1})
    _write_csv(
        complete / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": "eigenmode_0"}],
    )
    _write_json(incomplete / "run_manifest.json", {"args": {"n_samples": 2}})

    main(["--root", str(tmp_path), "--format", "jsonl"])

    lines = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in lines]
    assert [Path(item["path"]).name for item in payloads] == [
        "b3_complete",
        "b3_incomplete",
    ]
    assert [item["status"] for item in payloads] == ["complete", "incomplete"]


def test_audit_b3_runs_require_complete_fails_on_incomplete_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    complete = tmp_path / "b3_complete"
    incomplete = tmp_path / "b3_incomplete"
    complete.mkdir()
    incomplete.mkdir()
    _write_json(complete / "run_manifest.json", {"args": {"n_samples": 1}})
    _write_json(complete / "b3_laplace_map_summary.json", {"n_rows": 1})
    _write_csv(
        complete / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": "eigenmode_0"}],
    )
    _write_json(incomplete / "run_manifest.json", {"args": {"n_samples": 2}})

    with pytest.raises(SystemExit, match="non-complete B3 run directories"):
        main(["--root", str(tmp_path), "--require-complete"])

    output = capsys.readouterr().out
    assert "b3_complete" in output
    assert "b3_incomplete" in output
    assert "incomplete" in output


def test_audit_b3_runs_require_diagnostics_fails_on_complete_run_without_diag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "b3_complete_no_diag"
    run_dir.mkdir()
    _write_json(run_dir / "run_manifest.json", {"args": {"n_samples": 1}})
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 1})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": "eigenmode_0"}],
    )

    with pytest.raises(SystemExit, match="complete B3 run directories without diagnostics"):
        main(["--root", str(tmp_path), "--require-diagnostics"])

    output = capsys.readouterr().out
    assert "b3_complete_no_diag" in output
    assert "complete" in output


def test_audit_b3_runs_require_diagnostics_fails_on_count_mismatch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "b3_complete_short_diag"
    run_dir.mkdir()
    _write_json(
        run_dir / "run_manifest.json",
        {
            "args": {
                "n_samples": 1,
                "snrs": [40.0],
                "prior_regimes": ["matched_simulator", "tight_dcm"],
            }
        },
    )
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 2})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [
            {"contrast": "global_H_e_minus_H_i"},
            {"contrast": "eigenmode_0"},
        ],
    )
    (run_dir / "map_diagnostics.jsonl").write_text(
        '{"converged": true, "prior_regime": "matched_simulator"}\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="diagnostic count mismatch"):
        main(["--root", str(tmp_path), "--require-diagnostics"])

    output = capsys.readouterr().out
    assert "b3_complete_short_diag" in output
    assert "complete" in output


def test_audit_b3_runs_require_diagnostics_rejects_malformed_jsonl(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "b3_complete_bad_diag_jsonl"
    run_dir.mkdir()
    _write_json(
        run_dir / "run_manifest.json",
        {
            "args": {
                "n_samples": 1,
                "snrs": [40.0],
                "prior_regimes": ["matched_simulator", "tight_dcm"],
            }
        },
    )
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 2})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [
            {"contrast": "global_H_e_minus_H_i"},
            {"contrast": "eigenmode_0"},
        ],
    )
    (run_dir / "map_diagnostics.jsonl").write_text(
        '{"converged": true, "prior_regime": "matched_simulator"}\n'
        'not-json\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="invalid diagnostic JSONL"):
        main(["--root", str(tmp_path), "--require-diagnostics"])

    output = capsys.readouterr().out
    assert "b3_complete_bad_diag_jsonl" in output


def test_audit_b3_runs_require_run_complete_event_fails_on_nonterminal_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "b3_complete_nonterminal_progress"
    run_dir.mkdir()
    _write_json(run_dir / "run_manifest.json", {"args": {"n_samples": 1}})
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 1})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": "eigenmode_0"}],
    )
    (run_dir / "progress.jsonl").write_text(
        '{"event": "job_start"}\n{"event": "job_done"}\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="without run_complete progress event"):
        main(["--root", str(tmp_path), "--require-run-complete-event"])

    output = capsys.readouterr().out
    assert "b3_complete_nonterminal_progress" in output
    assert "job_done" in output


def test_audit_b3_runs_require_run_complete_event_rejects_malformed_jsonl(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "b3_complete_bad_progress_jsonl"
    run_dir.mkdir()
    _write_json(run_dir / "run_manifest.json", {"args": {"n_samples": 1}})
    _write_json(run_dir / "b3_laplace_map_summary.json", {"n_rows": 1})
    _write_csv(
        run_dir / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": "eigenmode_0"}],
    )
    (run_dir / "progress.jsonl").write_text(
        'not-json\n{"event": "run_complete"}\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="invalid progress JSONL"):
        main(["--root", str(tmp_path), "--require-run-complete-event"])

    output = capsys.readouterr().out
    assert "b3_complete_bad_progress_jsonl" in output
