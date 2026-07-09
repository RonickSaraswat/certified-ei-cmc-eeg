from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import pytest


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_certificate(path: Path) -> None:
    _write_json(
        path,
        {
            "config": "cmc_inverse/configs/small_synthetic.yaml",
            "seed": 11,
            "n_anatomies": 1,
            "n_steps": 160,
            "snrs": [40.0],
            "lead_field_provider": "sample",
            "lead_field_reference": "none",
            "lead_field_scale": "none",
            "complete_template_scale0_contraction_summary": [
                {
                    "contrast": "global_H_e_minus_H_i",
                    "snr": 40.0,
                    "confounder_prior_scale": 0.0,
                    "contraction_ratio_median": 0.9999999989,
                    "prior_sd_delta_median": 1.6,
                    "posterior_sd_delta_median": 1.6,
                    "n": 1,
                },
                {
                    "contrast": "global_tau_e_minus_tau_i",
                    "snr": 40.0,
                    "confounder_prior_scale": 0.0,
                    "contraction_ratio_median": 0.9999999966,
                    "prior_sd_delta_median": 0.8,
                    "posterior_sd_delta_median": 0.8,
                    "n": 1,
                },
                {
                    "contrast": "global_E_to_I_minus_I_to_E_gains",
                    "snr": 40.0,
                    "confounder_prior_scale": 0.0,
                    "contraction_ratio_median": 1.0,
                    "prior_sd_delta_median": 0.9,
                    "posterior_sd_delta_median": 0.9,
                    "n": 1,
                },
            ],
            "eigenmode_target_only_summary": [
                {
                    "mode_rank": 1,
                    "snr": 40.0,
                    "contraction_ratio_median": 8.0e-7,
                    "prior_variance_median": 0.2,
                    "posterior_variance_median": 1.6e-7,
                    "n": 1,
                }
            ],
            "eigenmode_target_only_counts": [
                {
                    "snr": 40.0,
                    "contraction_threshold": 0.95,
                    "n_modes_tested": 104,
                    "n_modes_below_threshold": 44,
                }
            ],
        },
    )


def _base_rows() -> list[dict[str, object]]:
    return [
        {
            "contrast": "global_H_e_minus_H_i",
            "prior_regime": "matched_simulator",
            "posterior_contraction_ratio": "0.0588",
            "prior_sd": "1.645",
            "posterior_sd": "0.3989",
            "prior_source": "simulator_raw_theta_moments",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "data_supported",
        },
        {
            "contrast": "global_tau_e_minus_tau_i",
            "prior_regime": "matched_simulator",
            "posterior_contraction_ratio": "0.0171",
            "prior_sd": "0.826",
            "posterior_sd": "0.1079",
            "prior_source": "simulator_raw_theta_moments",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "data_supported",
        },
        {
            "contrast": "global_E_to_I_minus_I_to_E_gains",
            "prior_regime": "matched_simulator",
            "posterior_contraction_ratio": "0.9962",
            "prior_sd": "0.8679",
            "posterior_sd": "0.8663",
            "prior_source": "simulator_raw_theta_moments",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "calibrated_uninformative",
        },
        {
            "contrast": "eigenmode_0",
            "prior_regime": "matched_simulator",
            "posterior_contraction_ratio": "7.7e-7",
            "prior_sd": "0.459",
            "posterior_sd": "0.0004",
            "prior_source": "simulator_raw_theta_moments",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "data_supported",
        },
    ]


def _tight_rows(*, converged: bool = True) -> list[dict[str, object]]:
    source = "manifest:spm_cmc_diag_tau_gain_h_sensitivity_20260701"
    status = "True" if converged else "False"
    verdict = "prior_dominated_tight_narrow_but_empty" if converged else "map_not_converged"
    return [
        {
            "contrast": "global_H_e_minus_H_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.22",
            "prior_sd": "0.16",
            "posterior_sd": "0.075",
            "prior_source": source,
            "prior_scale": "1.0",
            "map_converged": status,
            "verdict": verdict,
        },
        {
            "contrast": "global_tau_e_minus_tau_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.18",
            "prior_sd": "0.08",
            "posterior_sd": "0.034",
            "prior_source": source,
            "prior_scale": "1.0",
            "map_converged": status,
            "verdict": verdict,
        },
        {
            "contrast": "global_E_to_I_minus_I_to_E_gains",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.99",
            "prior_sd": "0.09",
            "posterior_sd": "0.089",
            "prior_source": source,
            "prior_scale": "1.0",
            "map_converged": status,
            "verdict": verdict,
        },
        {
            "contrast": "eigenmode_0",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "8.0e-5",
            "prior_sd": "0.046",
            "posterior_sd": "0.00041",
            "prior_source": source,
            "prior_scale": "1.0",
            "map_converged": status,
            "verdict": "data_supported" if converged else verdict,
        },
    ]


def _manifest_payload() -> dict[str, object]:
    names = ["tau_e", "tau_i", "H_e", "H_i", *[f"g{i}" for i in range(9)]]
    scopes = {name: "dcm_spm_cmc" for name in names}
    scopes["H_e"] = "sensitivity"
    scopes["H_i"] = "sensitivity"
    return {
        "source_id": "spm_cmc_diag_tau_gain_h_sensitivity_20260701",
        "citation": "SPM CMC source audit plus H sensitivity protocol",
        "prior_family": "raw_theta_gaussian_diag",
        "tight_prior_scale": 1.0,
        "parameter_space": "raw_theta",
        "date_checked": "2026-07-01",
        "raw_theta_std_by_param": {name: 0.1767766953 for name in names},
        "raw_theta_std_source_by_param": {
            name: (
                "Sensitivity protocol for H width"
                if name in {"H_e", "H_i"}
                else "SPM spm_cmc_priors V.T/V.G=1/32"
            )
            for name in names
        },
        "anchor_scope_by_param": scopes,
    }


def _write_base_dir(path: Path) -> None:
    _write_rows(path / "b3_laplace_map_contrast_rows.csv", _base_rows())


def _write_tight_dir(path: Path, *, converged: bool = True, overfit: bool = False) -> None:
    path.mkdir(parents=True)
    _write_rows(path / "b3_laplace_map_contrast_rows.csv", _tight_rows(converged=converged))
    _write_json(
        path / "b3_laplace_map_summary.json",
        {
            "n_samples": 1,
            "snrs": [40.0],
            "prior_regimes": ["tight_dcm_realistic"],
            "n_rows": 4,
        },
    )
    _write_json(path / "tight_prior_manifest.json", _manifest_payload())
    _write_json(
        path / "tight_prior_manifest_validation.json",
        {
            "status": "valid",
            "mode": "production",
            "prior_source": "manifest:spm_cmc_diag_tau_gain_h_sensitivity_20260701",
            "source_id": "spm_cmc_diag_tau_gain_h_sensitivity_20260701",
            "citation": "SPM CMC source audit plus H sensitivity protocol",
            "prior_family": "raw_theta_gaussian_diag",
            "tight_prior_scale": 1.0,
            "parameter_space": "raw_theta",
            "date_checked": "2026-07-01",
            "anchor_scope_counts": {"dcm_spm_cmc": 11, "sensitivity": 2},
        },
    )
    diagnostics = {
        "converged": converged,
        "gradient_norm": 0.25 if converged else 3.0,
        "gradient_tol": 1.0,
        "overfit_noise_floor_flag": overfit,
        "prior_regime": "tight_dcm_realistic",
        "sample_index": 0,
        "snr": 40.0,
    }
    (path / "map_diagnostics.jsonl").write_text(
        json.dumps(diagnostics) + "\n",
        encoding="utf-8",
    )
    (path / "progress.jsonl").write_text(
        '{"event": "job_start"}\n{"event": "job_done"}\n{"event": "run_complete"}\n',
        encoding="utf-8",
    )


def test_audit_tight_retry_writes_full_and_dcm_only_reports(tmp_path: Path) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    full_report = tmp_path / "full_report"
    dcm_report = tmp_path / "dcm_report"
    audit_out = tmp_path / "audit"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)

    module.main(
        [
            "--certificate",
            str(certificate),
            "--base-b3-dir",
            str(base_dir),
            "--tight-b3-dir",
            str(tight_dir),
            "--output-dir",
            str(audit_out),
            "--comparison-output-dir",
            str(full_report),
            "--dcm-only-output-dir",
            str(dcm_report),
            "--snr",
            "40",
        ]
    )

    summary = json.loads((audit_out / "tight_retry_audit_summary.json").read_text())
    assert summary["status"] == "passed"
    assert summary["n_tight_rows"] == 4
    assert summary["n_diagnostics"] == 1
    assert summary["anchor_scope_counts"] == {"dcm_spm_cmc": 11, "sensitivity": 2}
    assert summary["full_comparison_output_dir"] == str(full_report)
    assert summary["dcm_only_output_dir"] == str(dcm_report)
    assert (full_report / "FINDINGS.md").exists()
    dcm_rows = list(csv.DictReader((dcm_report / "b3_certificate_comparison_rows.csv").open()))
    assert {row["contrast"] for row in dcm_rows} == {
        "global_tau_e_minus_tau_i",
        "global_E_to_I_minus_I_to_E_gains",
        "eigenmode_0",
    }
    assert {
        row["tight_prior_contrast_anchor_scope"]
        for row in dcm_rows
        if row["contrast"] != "eigenmode_0"
    } == {"dcm_spm_cmc"}


def test_audit_tight_retry_rejects_nonconverged_or_overfit_run(tmp_path: Path) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir, converged=False, overfit=True)

    with pytest.raises(SystemExit, match="not converged"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_manifest_validation_source_mismatch(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    validation_path = tight_dir / "tight_prior_manifest_validation.json"
    validation = json.loads(validation_path.read_text())
    validation["prior_source"] = "manifest:different_source"
    validation_path.write_text(json.dumps(validation), encoding="utf-8")

    with pytest.raises(SystemExit, match="validation prior_source"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_bad_anchor_scope_counts(tmp_path: Path) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    validation_path = tight_dir / "tight_prior_manifest_validation.json"
    validation = json.loads(validation_path.read_text())
    validation["anchor_scope_counts"] = {"dcm_spm_cmc": 13}
    validation_path.write_text(json.dumps(validation), encoding="utf-8")

    with pytest.raises(SystemExit, match="anchor_scope_counts"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_summary_row_count_mismatch(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    summary_path = tight_dir / "b3_laplace_map_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["n_rows"] = 99
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(SystemExit, match="summary n_rows"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_summary_prior_regime_mismatch(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    summary_path = tight_dir / "b3_laplace_map_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["prior_regimes"] = ["matched_simulator", "tight_dcm_realistic"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(SystemExit, match="summary prior_regimes"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_diagnostic_regime_mismatch(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    diagnostics_path = tight_dir / "map_diagnostics.jsonl"
    diagnostic = json.loads(diagnostics_path.read_text().splitlines()[0])
    diagnostic["prior_regime"] = "matched_simulator"
    diagnostics_path.write_text(json.dumps(diagnostic) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="diagnostic 1 prior_regime"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )


def test_audit_tight_retry_rejects_nonterminal_progress(tmp_path: Path) -> None:
    module = importlib.import_module("cmc_inverse.scripts.audit_b3_tight_retry")
    certificate = tmp_path / "certificate.json"
    base_dir = tmp_path / "base_b3"
    tight_dir = tmp_path / "tight_b3"
    _write_certificate(certificate)
    _write_base_dir(base_dir)
    _write_tight_dir(tight_dir)
    (tight_dir / "progress.jsonl").write_text(
        '{"event": "job_start"}\n{"event": "job_done"}\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="run_complete progress event"):
        module.main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--output-dir",
                str(tmp_path / "audit"),
                "--comparison-output-dir",
                str(tmp_path / "full_report"),
                "--dcm-only-output-dir",
                str(tmp_path / "dcm_report"),
                "--snr",
                "40",
            ]
        )
