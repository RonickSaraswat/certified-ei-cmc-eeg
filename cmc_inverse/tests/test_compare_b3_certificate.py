from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cmc_inverse.cmc.node_torch import N_PARAMS
from cmc_inverse.evaluation.estimable_directions import (
    complete_physical_template_vectors,
)
import cmc_inverse.scripts.compare_b3_certificate as compare_module
from cmc_inverse.scripts.compare_b3_certificate import _RAW_THETA_PARAM_NAMES, main


def _write_certificate(path: Path) -> None:
    certificate = {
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
                "noise_std_median": 0.75856032371521,
                "observable_signal_std_median": 30.3424129486084,
                "n": 1,
            },
            {
                "contrast": "global_tau_e_minus_tau_i",
                "snr": 40.0,
                "confounder_prior_scale": 0.0,
                "contraction_ratio_median": 0.9999999966,
                "prior_sd_delta_median": 0.8,
                "posterior_sd_delta_median": 0.8,
                "noise_std_median": 0.75856032371521,
                "observable_signal_std_median": 30.3424129486084,
                "n": 1,
            },
            {
                "contrast": "global_E_to_I_minus_I_to_E_gains",
                "snr": 40.0,
                "confounder_prior_scale": 0.0,
                "contraction_ratio_median": 1.0,
                "prior_sd_delta_median": 0.9,
                "posterior_sd_delta_median": 0.9,
                "noise_std_median": 0.75856032371521,
                "observable_signal_std_median": 30.3424129486084,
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
                "noise_std_median": 0.75856032371521,
                "observable_signal_std_median": 30.3424129486084,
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
        "sample_summaries": [
            {
                "sample_index": 0,
                "observable_signal_std": 30.3424129486084,
                "noise_stds": [0.75856032371521],
                "snrs": [40.0],
            }
        ],
    }
    path.write_text(json.dumps(certificate), encoding="utf-8")


def _write_b3_dir(path: Path, *, noise_std: float = 0.75856032371521) -> None:
    path.mkdir(parents=True)
    rows = [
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
        {
            "contrast": "global_H_e_minus_H_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.46",
            "prior_sd": "0.16",
            "posterior_sd": "0.11",
            "prior_source": "dcm_realistic_placeholder_requires_source_before_manuscript",
            "prior_scale": "0.1",
            "map_converged": "False",
            "verdict": "map_not_converged",
        },
    ]
    with (path / "b3_laplace_map_contrast_rows.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (path / "map_diagnostics.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 0,
                "snr": 40.0,
                "prior_regime": "matched_simulator",
                "noise_variance": float(noise_std**2),
                "converged": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_tight_retry_dir(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "tight_prior_manifest.json").write_text(
        json.dumps(
            {
                "source_id": "spm_dcm_cmc_prior_v1",
                "citation": "Documented DCM CMC prior settings",
                "date_checked": "2026-07-01",
                "prior_family": "raw_theta_gaussian_scale",
                "tight_prior_scale": 0.1,
                "parameter_space": "raw_theta",
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "contrast": "global_H_e_minus_H_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.22",
            "prior_sd": "0.16",
            "posterior_sd": "0.075",
            "prior_source": "manifest:spm_dcm_cmc_prior_v1",
            "prior_scale": "0.1",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "global_tau_e_minus_tau_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.18",
            "prior_sd": "0.08",
            "posterior_sd": "0.034",
            "prior_source": "manifest:spm_dcm_cmc_prior_v1",
            "prior_scale": "0.1",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "global_E_to_I_minus_I_to_E_gains",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.99",
            "prior_sd": "0.09",
            "posterior_sd": "0.089",
            "prior_source": "manifest:spm_dcm_cmc_prior_v1",
            "prior_scale": "0.1",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "eigenmode_0",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "8.0e-5",
            "prior_sd": "0.046",
            "posterior_sd": "0.00041",
            "prior_source": "manifest:spm_dcm_cmc_prior_v1",
            "prior_scale": "0.1",
            "map_converged": "True",
            "verdict": "data_supported",
        },
    ]
    with (path / "b3_laplace_map_contrast_rows.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_tight_diag_retry_dir(path: Path) -> None:
    path.mkdir(parents=True)
    widths = {
        "tau_e": 0.1767766953,
        "tau_i": 0.1767766953,
        "H_e": 0.25,
        "H_i": 0.25,
        **{f"g{i}": 0.1767766953 for i in range(9)},
    }
    width_sources = {
        "tau_e": "SPM spm_cmc_priors V.T=1/32",
        "tau_i": "SPM spm_cmc_priors V.T=1/32",
        "H_e": "explicit H mapping protocol v1",
        "H_i": "explicit H mapping protocol v1",
        **{f"g{i}": "SPM spm_cmc_priors V.G=1/32" for i in range(9)},
    }
    anchor_scope = {
        "tau_e": "dcm_spm_cmc",
        "tau_i": "dcm_spm_cmc",
        "H_e": "sensitivity",
        "H_i": "sensitivity",
        **{f"g{i}": "dcm_spm_cmc" for i in range(9)},
    }
    (path / "tight_prior_manifest.json").write_text(
        json.dumps(
            {
                "source_id": "spm_cmc_diag_prior_v1",
                "citation": "SPM CMC source audit plus explicit H mapping",
                "date_checked": "2026-07-01",
                "prior_family": "raw_theta_gaussian_diag",
                "tight_prior_scale": 1.0,
                "parameter_space": "raw_theta",
                "raw_theta_std_by_param": widths,
                "raw_theta_std_source_by_param": width_sources,
                "anchor_scope_by_param": anchor_scope,
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "contrast": "global_H_e_minus_H_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.22",
            "prior_sd": "0.16",
            "posterior_sd": "0.075",
            "prior_source": "manifest:spm_cmc_diag_prior_v1",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "global_tau_e_minus_tau_i",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.18",
            "prior_sd": "0.08",
            "posterior_sd": "0.034",
            "prior_source": "manifest:spm_cmc_diag_prior_v1",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "global_E_to_I_minus_I_to_E_gains",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "0.99",
            "prior_sd": "0.09",
            "posterior_sd": "0.089",
            "prior_source": "manifest:spm_cmc_diag_prior_v1",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "prior_dominated_tight_narrow_but_empty",
        },
        {
            "contrast": "eigenmode_0",
            "prior_regime": "tight_dcm_realistic",
            "posterior_contraction_ratio": "8.0e-5",
            "prior_sd": "0.046",
            "posterior_sd": "0.00041",
            "prior_source": "manifest:spm_cmc_diag_prior_v1",
            "prior_scale": "1.0",
            "map_converged": "True",
            "verdict": "data_supported",
        },
    ]
    with (path / "b3_laplace_map_contrast_rows.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_compare_b3_certificate_writes_csv_and_markdown(tmp_path: Path) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    by_contrast = {row["contrast"]: row for row in rows}

    assert float(
        by_contrast["global_H_e_minus_H_i"]["target_only_contraction"]
    ) == pytest.approx(
        0.9999999989
    )
    assert float(
        by_contrast["global_H_e_minus_H_i"]["matched_b3_contraction"]
    ) == pytest.approx(
        0.0588
    )
    assert by_contrast["global_E_to_I_minus_I_to_E_gains"]["interpretation"] == (
        "blind_in_certificate_and_matched_b3"
    )
    assert float(by_contrast["eigenmode_0"]["target_only_contraction"]) == pytest.approx(
        8.0e-7
    )
    assert float(by_contrast["eigenmode_0"]["matched_b3_contraction"]) == pytest.approx(
        7.7e-7
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_b3_status"] == "not_converged"
    assert by_contrast["global_H_e_minus_H_i"]["tight_b3_prior_source"] == (
        "dcm_realistic_placeholder_requires_source_before_manuscript"
    )
    assert float(
        by_contrast["global_H_e_minus_H_i"]["target_only_noise_std"]
    ) == pytest.approx(0.75856032371521)
    assert float(
        by_contrast["global_H_e_minus_H_i"]["target_only_observable_signal_std"]
    ) == pytest.approx(30.3424129486084)
    assert float(by_contrast["global_H_e_minus_H_i"]["b3_noise_std"]) == pytest.approx(
        0.75856032371521
    )
    assert by_contrast["global_H_e_minus_H_i"]["shared_sigma_status"] == "matched"

    markdown = (output_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert "Source Artifacts" in markdown
    assert "Observable-Space Noise Scale" in markdown
    assert "`observable_signal_std`: `30.342413`" in markdown
    assert "`target_only_noise_std`: `0.75856`" in markdown
    assert "`b3_noise_std`: `0.75856`" in markdown
    assert "`shared_sigma_status`: `matched`" in markdown
    assert str(certificate_path) in markdown
    assert str(b3_dir) in markdown
    assert "`n_steps`: `160`" in markdown
    assert "`lead_field_provider`: `sample`" in markdown
    assert "different questions" in markdown
    assert "not a final false-confidence claim" in markdown
    assert "44/104" in markdown


def test_compare_b3_certificate_reports_empirical_csd_residual_anchor(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
            "--empirical-csd-residual-std",
            "1.5",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    row = rows[0]
    assert float(row["empirical_csd_residual_std"]) == pytest.approx(1.5)
    assert float(row["empirical_equivalent_snr"]) == pytest.approx(
        30.3424129486084 / 1.5
    )
    assert float(row["run_noise_to_empirical_noise_ratio"]) == pytest.approx(
        0.75856032371521 / 1.5
    )

    markdown = (output_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert "Empirical CSD Residual Anchor" in markdown
    assert "flattened observable CSD space" in markdown


def test_compare_b3_certificate_can_require_shared_sigma(tmp_path: Path) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir, noise_std=0.9)

    with pytest.raises(SystemExit, match="shared sigma"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
                "--require-shared-sigma",
            ]
        )


def test_compare_b3_certificate_can_merge_separate_tight_retry_dir(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--tight-b3-dir",
            str(tight_dir),
            "--require-tight-converged",
            "--require-tight-prior-anchored",
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    by_contrast = {row["contrast"]: row for row in rows}

    assert by_contrast["global_H_e_minus_H_i"]["tight_b3_status"] == "converged"
    assert float(by_contrast["global_H_e_minus_H_i"]["tight_b3_contraction"]) == pytest.approx(
        0.22
    )
    assert float(by_contrast["global_H_e_minus_H_i"]["matched_b3_contraction"]) == pytest.approx(
        0.0588
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_b3_prior_source"] == (
        "manifest:spm_dcm_cmc_prior_v1"
    )
    assert float(by_contrast["global_H_e_minus_H_i"]["tight_b3_prior_scale"]) == pytest.approx(
        0.1
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_source_id"] == (
        "spm_dcm_cmc_prior_v1"
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_citation"] == (
        "Documented DCM CMC prior settings"
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_date_checked"] == (
        "2026-07-01"
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_prior_family"] == (
        "raw_theta_gaussian_scale"
    )
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_parameter_space"] == (
        "raw_theta"
    )
    assert float(
        by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_scale"]
    ) == pytest.approx(0.1)
    assert by_contrast["global_H_e_minus_H_i"]["tight_prior_manifest_path"].endswith(
        "tight_prior_manifest.json"
    )

    markdown = (output_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert str(tight_dir) in markdown
    assert (
        "| `global_H_e_minus_H_i` | 1 | 0.0588 | True | 0.22 (converged) |"
        in markdown
    )
    assert "manifest:spm_dcm_cmc_prior_v1" in markdown
    assert "Documented DCM CMC prior settings" in markdown
    assert "`date_checked`: `2026-07-01`" in markdown
    assert "raw_theta_gaussian_scale" in markdown
    assert "raw_theta" in markdown


def test_compare_b3_certificate_reports_diag_manifest_widths(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--tight-b3-dir",
            str(tight_dir),
            "--require-tight-converged",
            "--require-tight-prior-anchored",
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    by_contrast = {row["contrast"]: row for row in rows}
    h_row = by_contrast["global_H_e_minus_H_i"]
    tau_row = by_contrast["global_tau_e_minus_tau_i"]
    gains_row = by_contrast["global_E_to_I_minus_I_to_E_gains"]
    control_row = by_contrast["eigenmode_0"]

    assert h_row["tight_prior_manifest_prior_family"] == "raw_theta_gaussian_diag"
    assert h_row["tight_prior_contrast_anchor_scope"] == "sensitivity"
    assert tau_row["tight_prior_contrast_anchor_scope"] == "dcm_spm_cmc"
    assert gains_row["tight_prior_contrast_anchor_scope"] == "dcm_spm_cmc"
    assert control_row["tight_prior_contrast_anchor_scope"] == "not_applicable"
    assert h_row["tight_prior_manifest_date_checked"] == "2026-07-01"
    assert json.loads(h_row["tight_prior_contrast_params"]) == ["H_e", "H_i"]
    assert json.loads(tau_row["tight_prior_contrast_params"]) == ["tau_e", "tau_i"]
    assert json.loads(gains_row["tight_prior_contrast_params"]) == [
        "g3",
        "g5",
        "g8",
        "g0",
        "g4",
        "g7",
    ]
    assert json.loads(control_row["tight_prior_contrast_params"]) == []
    widths = json.loads(h_row["tight_prior_manifest_raw_theta_std_by_param"])
    assert widths["tau_e"] == pytest.approx(0.1767766953)
    assert widths["H_e"] == pytest.approx(0.25)
    assert widths["g8"] == pytest.approx(0.1767766953)
    sources = json.loads(h_row["tight_prior_manifest_raw_theta_std_source_by_param"])
    assert sources["tau_e"] == "SPM spm_cmc_priors V.T=1/32"
    assert sources["H_e"] == "explicit H mapping protocol v1"
    assert sources["g8"] == "SPM spm_cmc_priors V.G=1/32"
    anchor_scope = json.loads(h_row["tight_prior_manifest_anchor_scope_by_param"])
    assert anchor_scope["tau_e"] == "dcm_spm_cmc"
    assert anchor_scope["H_e"] == "sensitivity"
    assert anchor_scope["g8"] == "dcm_spm_cmc"

    markdown = (output_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert "`raw_theta_std_by_param`" in markdown
    assert "`raw_theta_std_source_by_param`" in markdown
    assert "`anchor_scope_by_param`" in markdown
    assert "`date_checked`: `2026-07-01`" in markdown
    assert "tight contrast scope" in markdown
    assert "tight contrast params" in markdown
    assert "`H_e`: `0.25`" in markdown
    assert "`g8`: `0.176777`" in markdown
    assert "explicit H mapping protocol v1" in markdown
    assert "`H_e`: `sensitivity`" in markdown
    assert "`g8`: `dcm_spm_cmc`" in markdown
    assert "`sensitivity`" in markdown


def test_compare_b3_certificate_reports_signed_contrast_params_from_templates(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--tight-b3-dir",
            str(tight_dir),
            "--require-tight-converged",
            "--require-tight-prior-anchored",
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    by_contrast = {row["contrast"]: row for row in rows}
    templates = complete_physical_template_vectors(n_regions=1)

    for contrast in [
        "global_H_e_minus_H_i",
        "global_tau_e_minus_tau_i",
        "global_E_to_I_minus_I_to_E_gains",
    ]:
        signed_params = json.loads(
            by_contrast[contrast]["tight_prior_contrast_param_signs"]
        )
        template = templates[contrast].reshape(1, N_PARAMS)[0]
        expected = {
            _RAW_THETA_PARAM_NAMES[param_idx]: pytest.approx(float(weight))
            for param_idx, weight in enumerate(template)
            if weight != 0.0
        }
        assert signed_params == expected

    assert json.loads(
        by_contrast["global_E_to_I_minus_I_to_E_gains"][
            "tight_prior_contrast_param_signs"
        ]
    ) == {
        "g3": pytest.approx(1.0),
        "g5": pytest.approx(1.0),
        "g8": pytest.approx(1.0),
        "g0": pytest.approx(-1.0),
        "g4": pytest.approx(-1.0),
        "g7": pytest.approx(-1.0),
    }
    assert json.loads(
        by_contrast["eigenmode_0"]["tight_prior_contrast_param_signs"]
    ) == {}

    markdown = (output_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert "tight contrast signs" in markdown
    assert '`{"H_e":1.0,"H_i":-1.0}`' in markdown


def test_contrast_scope_uses_signed_weight_params_as_source_of_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anchor_scope = {name: "dcm_spm_cmc" for name in _RAW_THETA_PARAM_NAMES}
    anchor_scope["H_e"] = "sensitivity"
    anchor_scope["H_i"] = "sensitivity"

    monkeypatch.setitem(
        compare_module._CONTRAST_PARAM_SIGNED_WEIGHTS,
        "global_H_e_minus_H_i",
        {"H_e": 1.0, "H_i": -1.0},
    )
    monkeypatch.setitem(
        compare_module._CONTRAST_PARAM_NAMES,
        "global_H_e_minus_H_i",
        ("tau_e", "tau_i"),
    )

    assert (
        compare_module._contrast_anchor_scope_label(
            contrast="global_H_e_minus_H_i",
            anchor_scope_by_param=anchor_scope,
        )
        == "sensitivity"
    )


def test_compare_b3_certificate_rejects_sensitivity_rows_when_dcm_scope_required(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    with pytest.raises(SystemExit, match="global_H_e_minus_H_i"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--require-tight-contrast-dcm-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_accepts_dcm_scoped_tau_gain_subset(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    main(
        [
            "--certificate",
            str(certificate_path),
            "--b3-dir",
            str(b3_dir),
            "--tight-b3-dir",
            str(tight_dir),
            "--require-tight-converged",
            "--require-tight-prior-anchored",
            "--require-tight-contrast-dcm-anchored",
            "--contrasts",
            "global_tau_e_minus_tau_i,global_E_to_I_minus_I_to_E_gains",
            "--output-dir",
            str(output_dir),
            "--snr",
            "40",
        ]
    )

    rows = list(csv.DictReader((output_dir / "b3_certificate_comparison_rows.csv").open()))
    by_contrast = {row["contrast"]: row for row in rows}
    assert set(by_contrast) == {
        "global_tau_e_minus_tau_i",
        "global_E_to_I_minus_I_to_E_gains",
        "eigenmode_0",
    }
    assert by_contrast["global_tau_e_minus_tau_i"][
        "tight_prior_contrast_anchor_scope"
    ] == "dcm_spm_cmc"
    assert by_contrast["global_E_to_I_minus_I_to_E_gains"][
        "tight_prior_contrast_anchor_scope"
    ] == "dcm_spm_cmc"
    assert by_contrast["eigenmode_0"]["tight_prior_contrast_anchor_scope"] == (
        "not_applicable"
    )


def test_compare_b3_certificate_dcm_scope_requires_convergence_gate(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    with pytest.raises(SystemExit, match="--require-tight-converged"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-prior-anchored",
                "--require-tight-contrast-dcm-anchored",
                "--contrasts",
                "global_tau_e_minus_tau_i,global_E_to_I_minus_I_to_E_gains",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_dcm_scope_requires_prior_anchor_gate(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)

    with pytest.raises(SystemExit, match="--require-tight-prior-anchored"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-contrast-dcm-anchored",
                "--contrasts",
                "global_tau_e_minus_tau_i,global_E_to_I_minus_I_to_E_gains",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_incomplete_diag_manifest_widths(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["raw_theta_std_by_param"]["H_e"] = "NEEDS_MAPPING"
    del manifest["raw_theta_std_by_param"]["g8"]
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="raw_theta_std_by_param"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_incomplete_diag_manifest_sources(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["raw_theta_std_source_by_param"]["H_e"] = "EXCLUDE_OR_SENSITIVITY_ONLY"
    del manifest["raw_theta_std_source_by_param"]["g8"]
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="raw_theta_std_source_by_param"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_diag_manifest_exclude_placeholder_source(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["raw_theta_std_source_by_param"]["H_e"] = (
        "EXCLUDE_OR_SENSITIVITY_ONLY"
    )
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="placeholder"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_missing_diag_manifest_anchor_scope(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    del manifest["anchor_scope_by_param"]
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="anchor_scope_by_param"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_diag_manifest_h_marked_spm_cmc(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_diag_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_diag_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["anchor_scope_by_param"]["H_i"] = "dcm_spm_cmc"
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="H_i"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_free_text_tight_prior_source_even_if_converged(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    rows_path = tight_dir / "b3_laplace_map_contrast_rows.csv"
    rows = list(csv.DictReader(rows_path.open(encoding="utf-8")))
    for row in rows:
        row["prior_source"] = "dcm_prior_literature_anchor"
    with rows_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(SystemExit, match="must start with 'manifest:'"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_requires_tight_prior_manifest_file(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    (tight_dir / "tight_prior_manifest.json").unlink()

    with pytest.raises(SystemExit, match="tight-prior manifest"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_requires_real_tight_manifest_date_checked(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    manifest_path = tight_dir / "tight_prior_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    del manifest["date_checked"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="date_checked"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )

    manifest["date_checked"] = "YYYY-MM-DD"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="date_checked"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_tight_manifest_source_mismatch(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["source_id"] = "different_source"
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="manifest source_id"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_tight_manifest_scale_mismatch(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["tight_prior_scale"] = 0.2
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="manifest tight_prior_scale"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_rejects_tight_manifest_parameter_space_mismatch(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    tight_dir = tmp_path / "tight_retry"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    _write_tight_retry_dir(tight_dir)
    manifest = json.loads((tight_dir / "tight_prior_manifest.json").read_text())
    manifest["parameter_space"] = "physical"
    (tight_dir / "tight_prior_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SystemExit, match="raw_theta"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--tight-b3-dir",
                str(tight_dir),
                "--require-tight-converged",
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_fails_when_tight_convergence_is_required(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)

    with pytest.raises(SystemExit, match="tight B3 row is not converged"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--require-tight-converged",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_fails_when_tight_prior_anchor_is_required(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)

    with pytest.raises(SystemExit, match="tight B3 prior is not anchored"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--require-tight-prior-anchored",
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )


def test_compare_b3_certificate_fails_when_named_certificate_row_missing(
    tmp_path: Path,
) -> None:
    certificate_path = tmp_path / "certificate.json"
    b3_dir = tmp_path / "b3"
    output_dir = tmp_path / "report"
    _write_certificate(certificate_path)
    _write_b3_dir(b3_dir)
    data = json.loads(certificate_path.read_text(encoding="utf-8"))
    data["complete_template_scale0_contraction_summary"] = data[
        "complete_template_scale0_contraction_summary"
    ][:-1]
    certificate_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit, match="missing certificate row"):
        main(
            [
                "--certificate",
                str(certificate_path),
                "--b3-dir",
                str(b3_dir),
                "--output-dir",
                str(output_dir),
                "--snr",
                "40",
            ]
        )
