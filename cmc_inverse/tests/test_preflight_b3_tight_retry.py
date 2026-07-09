from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cmc_inverse.scripts.preflight_b3_tight_retry import main


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_certificate(
    path: Path,
    *,
    snr: float = 40.0,
    named_contraction: float = 0.9999999989,
    eigenmode_contraction: float = 8.0e-7,
) -> None:
    _write_json(
        path,
        {
            "complete_template_scale0_contraction_summary": [
                {
                    "contrast": "global_H_e_minus_H_i",
                    "snr": snr,
                    "contraction_ratio_median": named_contraction,
                },
                {
                    "contrast": "global_tau_e_minus_tau_i",
                    "snr": snr,
                    "contraction_ratio_median": named_contraction,
                },
                {
                    "contrast": "global_E_to_I_minus_I_to_E_gains",
                    "snr": snr,
                    "contraction_ratio_median": named_contraction,
                },
            ],
            "eigenmode_target_only_summary": [
                {
                    "mode_rank": 1,
                    "snr": snr,
                    "contraction_ratio_median": eigenmode_contraction,
                }
            ],
        },
    )


def _write_base_b3_dir(
    path: Path,
    *,
    include_diagnostics: bool = True,
    snrs: list[float] | None = None,
) -> None:
    run_snrs = [40.0] if snrs is None else snrs
    _write_json(
        path / "run_manifest.json",
        {
            "script": "cmc_inverse.scripts.run_b3_laplace_map_contrasts",
            "args": {
                "n_samples": 1,
                "n_steps": 160,
                "snrs": run_snrs,
                "prior_regimes": ["matched_simulator", "tight_dcm"],
            },
        },
    )
    _write_json(path / "b3_laplace_map_summary.json", {"n_rows": 8})
    _write_rows(
        path / "b3_laplace_map_contrast_rows.csv",
        [{"contrast": f"row_{index}"} for index in range(8)],
    )
    if include_diagnostics:
        (path / "map_diagnostics.jsonl").write_text(
            '{"converged": true, "prior_regime": "matched_simulator"}\n'
            '{"converged": false, "prior_regime": "tight_dcm_realistic"}\n',
            encoding="utf-8",
        )
    (path / "progress.jsonl").write_text(
        '{"event": "job_start"}\n{"event": "run_complete"}\n',
        encoding="utf-8",
    )


def _manifest_payload(*, scale: float = 1.0) -> dict[str, object]:
    names = ["tau_e", "tau_i", "H_e", "H_i", *[f"g{i}" for i in range(9)]]
    scopes = {name: "dcm_spm_cmc" for name in names}
    scopes["H_e"] = "sensitivity"
    scopes["H_i"] = "sensitivity"
    return {
        "source_id": "spm_cmc_diag_tau_gain_h_sensitivity_20260701",
        "citation": "SPM CMC source audit plus H sensitivity protocol",
        "prior_family": "raw_theta_gaussian_diag",
        "tight_prior_scale": scale,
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


def test_preflight_b3_tight_retry_passes_and_writes_report(tmp_path: Path) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    main(
        [
            "--certificate",
            str(certificate),
            "--base-b3-dir",
            str(base_b3),
            "--tight-prior-manifest",
            str(manifest),
            "--tight-prior-scale",
            "1.0",
            "--snr",
            "40",
            "--output",
            str(report),
        ]
    )

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "passed"
    assert payload["prior_source"] == "manifest:spm_cmc_diag_tau_gain_h_sensitivity_20260701"
    assert payload["base_b3"]["status"] == "complete"
    assert payload["base_b3"]["last_progress_event"] == "run_complete"
    assert payload["anchor_scope_counts"] == {"dcm_spm_cmc": 11, "sensitivity": 2}
    assert payload["certificate"]["n_named_contrasts_at_snr"] == 3
    assert payload["certificate"]["has_eigenmode_control_at_snr"] is True


def test_preflight_b3_tight_retry_rejects_non_strict_base_b3(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3, include_diagnostics=False)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="base B3 strict audit failed"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_manifest_scale_mismatch(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload(scale=0.5))

    with pytest.raises(SystemExit, match="tight-prior manifest validation failed"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_certificate_without_requested_snr(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate, snr=100.0)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="certificate missing required SNR"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_zero_snr(tmp_path: Path) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="snr must be finite and positive"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "0",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_nan_snr(tmp_path: Path) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="snr must be finite and positive"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "nan",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_base_b3_without_requested_snr(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate, snr=40.0)
    _write_base_b3_dir(base_b3, snrs=[100.0])
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="base B3 missing required SNR"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_certificate_named_contraction_below_blind_threshold(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate, named_contraction=0.50)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="target-only named contrast is data-supported"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_certificate_without_data_supported_control(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate, eigenmode_contraction=0.99)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="certificate missing data-supported eigenmode"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_negative_named_blind_threshold(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="named_blind_min_contraction"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--named-blind-min-contraction",
                "-1",
                "--output",
                str(report),
            ]
        )


def test_preflight_b3_tight_retry_rejects_eigenmode_threshold_above_one(
    tmp_path: Path,
) -> None:
    certificate = tmp_path / "certificate.json"
    base_b3 = tmp_path / "base_b3"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "preflight.json"
    _write_certificate(certificate)
    _write_base_b3_dir(base_b3)
    _write_json(manifest, _manifest_payload())

    with pytest.raises(SystemExit, match="eigenmode_control_max_contraction"):
        main(
            [
                "--certificate",
                str(certificate),
                "--base-b3-dir",
                str(base_b3),
                "--tight-prior-manifest",
                str(manifest),
                "--tight-prior-scale",
                "1.0",
                "--snr",
                "40",
                "--eigenmode-control-max-contraction",
                "2",
                "--output",
                str(report),
            ]
        )
