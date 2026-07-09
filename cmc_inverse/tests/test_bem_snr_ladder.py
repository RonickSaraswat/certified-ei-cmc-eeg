import json
from pathlib import Path

from cmc_inverse.scripts.run_bem_snr_ladder import _analysis_command
from cmc_inverse.scripts.summarize_bem_snr_ladder import summarize_runs


def _fake_run(*, provider: str, reference: str, scale: str, ratios: dict[str, list[float]]):
    snrs = [10.0, 100.0]
    rows = []
    for contrast, contrast_ratios in ratios.items():
        for snr, ratio in zip(snrs, contrast_ratios, strict=True):
            rows.append(
                {
                    "confounder_prior_scale": 0.0,
                    "contrast": contrast,
                    "contrast_kind": "complete_physical_template_scale0",
                    "n": 2,
                    "direct_info_median": 1.0,
                    "pinv_trap_variance_median": 1.0,
                    "posterior_variance_median": ratio,
                    "prior_variance_median": 1.0,
                    "contraction_ratio_median": ratio,
                    "prior_sd_delta_median": 1.0,
                    "posterior_sd_delta_median": ratio**0.5,
                    "snr": snr,
                    "noise_std_median": 1.0 / snr,
                    "observable_signal_std_median": 1.0,
                }
            )
    return {
        "noise_axis": "snr",
        "noise_model": "additive Gaussian noise on the flattened observable vector",
        "snrs": snrs,
        "lead_field_provider": provider,
        "lead_field_reference": reference,
        "lead_field_scale": scale,
        "random_reference_frobenius_norm": 2.0,
        "n_anatomies": 2,
        "n_steps": 16,
        "seed": 0,
        "observable": "csd",
        "band": "1,45",
        "sample_summaries": [
            {
                "lead_field_frobenius_norm": 2.0,
                "observable_signal_std": 1.0,
            }
        ],
        "bem_metadata": ({"final_frobenius_norm": 2.0} if provider == "fsaverage-bem" else None),
        "complete_template_scale0_contraction_summary": rows,
    }


def test_summarize_runs_writes_counts_cliffs_and_comparison(tmp_path: Path) -> None:
    random_json = tmp_path / "random.json"
    bem_json = tmp_path / "bem.json"
    random_json.write_text(
        json.dumps(
            _fake_run(
                provider="sample",
                reference="common-average",
                scale="none",
                ratios={"a": [1.0, 0.9], "b": [0.8, 0.7]},
            )
        )
    )
    bem_json.write_text(
        json.dumps(
            _fake_run(
                provider="fsaverage-bem",
                reference="common-average",
                scale="match-random-median-frobenius",
                ratios={"a": [0.8, 0.6], "b": [1.0, 0.8]},
            )
        )
    )

    summary = summarize_runs(
        random_json=random_json,
        bem_json=bem_json,
        output_dir=tmp_path / "summary",
        thresholds=[0.95],
        key_templates=["a"],
    )

    counts = {
        (row["operator"], row["snr"]): row["n_below_0p95"] for row in summary["counts_by_snr"]
    }
    assert counts[("random", 10.0)] == 1
    assert counts[("random", 100.0)] == 2
    assert counts[("bem", 10.0)] == 1
    assert counts[("bem", 100.0)] == 2

    comparison = {row["contrast"]: row for row in summary["cliff_comparison_0p95"]}
    assert comparison["a"]["random_cliff_snr"] == 100.0
    assert comparison["a"]["bem_cliff_snr"] == 10.0
    assert comparison["a"]["direction"] == "bem_easier_lower_cliff_snr"

    assert (tmp_path / "summary" / "template_counts_by_snr.csv").exists()
    assert (tmp_path / "summary" / "template_cliffs.csv").exists()
    assert (tmp_path / "summary" / "key_template_curves.csv").exists()
    assert (tmp_path / "summary" / "ladder_summary.md").exists()


def test_analysis_command_keeps_bem_metadata_and_scale_flags() -> None:
    command = _analysis_command(
        python_executable="python",
        config=Path("cfg.yaml"),
        output=Path("out.json"),
        n_anatomies=3,
        n_steps=160,
        seed=0,
        observable="csd",
        band="1,45",
        snrs="3,10",
        threshold_fracs="0.01",
        n_directions=104,
        top_k=104,
        rcond=1e-8,
        lead_field_provider="fsaverage-bem",
        lead_field_reference="common-average",
        lead_field_scale="match-random-median-frobenius",
        bem_metadata_output=Path("bem_metadata.json"),
    )

    assert "--snrs" in command
    assert "--lead-field-provider" in command
    assert "fsaverage-bem" in command
    assert "--lead-field-reference" in command
    assert "common-average" in command
    assert "--lead-field-scale" in command
    assert "match-random-median-frobenius" in command
    assert "--bem-metadata-output" in command
