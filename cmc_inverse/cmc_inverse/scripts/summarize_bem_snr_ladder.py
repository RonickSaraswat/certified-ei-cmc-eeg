"""Summarize random-vs-BEM SNR-ladder estimability runs.

The inputs are JSON files written by ``run_estimable_direction_naming`` with
``--snrs`` enabled. Outputs are deliberately flat files so they can be inspected
without loading the full 40+ MB diagnostic JSONs:

* ``template_counts_by_snr.csv``: number of complete biological templates below
  each contraction threshold at each SNR.
* ``template_cliffs.csv``: first SNR where each template crosses each threshold.
* ``key_template_curves.csv``: contraction curves for the headline templates.
* ``ladder_summary.json`` and ``ladder_summary.md``: run/audit metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_KEY_TEMPLATES: tuple[str, ...] = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
    "global_H_e",
    "global_H_i",
    "global_tau_e",
    "global_tau_i",
    "global_all_gains",
)

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.95, 0.5, 0.1)


def parse_float_list(text: str) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one numeric value is required")
    bad = [value for value in values if not np.isfinite(value)]
    if bad:
        raise ValueError(f"values must be finite, got {bad}")
    return values


def parse_string_list(text: str) -> list[str]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one value is required")
    return values


def _load_run(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if data.get("noise_axis") != "snr":
        raise ValueError(f"{path} was not run on the SNR axis")
    if "complete_template_scale0_contraction_summary" not in data:
        raise ValueError(f"{path} does not contain complete-template contraction summary")
    return data


def load_available_runs(
    *,
    random_json: Path | None,
    bem_json: Path | None,
) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    if random_json is not None and random_json.exists():
        runs["random"] = _load_run(random_json)
    if bem_json is not None and bem_json.exists():
        runs["bem"] = _load_run(bem_json)
    if not runs:
        raise FileNotFoundError("no input JSON files exist")
    return runs


def _threshold_label(threshold: float) -> str:
    return f"{threshold:g}"


def _safe_float(value: object, default: float = float("nan")) -> float:
    if value is None:
        return default
    out = float(value)
    return out if np.isfinite(out) else default


def template_counts_by_snr(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for operator, data in runs.items():
        rows = data["complete_template_scale0_contraction_summary"]
        by_snr: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_snr[float(row["snr"])].append(row)
        for snr, group in sorted(by_snr.items()):
            ratios = np.asarray([float(row["contraction_ratio_median"]) for row in group])
            row_out: dict[str, Any] = {
                "operator": operator,
                "snr": float(snr),
                "n_templates": int(len(group)),
                "noise_std_median": float(
                    np.median([float(row["noise_std_median"]) for row in group])
                ),
                "observable_signal_std_median": float(
                    np.median([float(row["observable_signal_std_median"]) for row in group])
                ),
                "contraction_ratio_median": float(np.median(ratios)),
                "contraction_ratio_min": float(np.min(ratios)),
                "contraction_ratio_max": float(np.max(ratios)),
            }
            for threshold in thresholds:
                label = _threshold_label(threshold).replace(".", "p")
                row_out[f"n_below_{label}"] = int(np.sum(ratios < float(threshold)))
            rows_out.append(row_out)
    return rows_out


def template_cliffs(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for operator, data in runs.items():
        rows = data["complete_template_scale0_contraction_summary"]
        by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_template[str(row["contrast"])].append(row)

        for contrast, group_unsorted in sorted(by_template.items()):
            group = sorted(group_unsorted, key=lambda row: float(row["snr"]))
            min_snr_row = group[0]
            max_snr_row = group[-1]
            for threshold in thresholds:
                crossing = next(
                    (
                        row
                        for row in group
                        if float(row["contraction_ratio_median"]) < float(threshold)
                    ),
                    None,
                )
                rows_out.append(
                    {
                        "operator": operator,
                        "contrast": contrast,
                        "threshold": float(threshold),
                        "cliff_snr": (None if crossing is None else float(crossing["snr"])),
                        "cliff_noise_std_median": (
                            None if crossing is None else float(crossing["noise_std_median"])
                        ),
                        "contraction_at_cliff": (
                            None
                            if crossing is None
                            else float(crossing["contraction_ratio_median"])
                        ),
                        "ratio_at_min_snr": float(min_snr_row["contraction_ratio_median"]),
                        "ratio_at_max_snr": float(max_snr_row["contraction_ratio_median"]),
                        "min_snr": float(min_snr_row["snr"]),
                        "max_snr": float(max_snr_row["snr"]),
                    }
                )
    return rows_out


def key_template_curves(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    key_templates: Iterable[str],
) -> list[dict[str, Any]]:
    wanted = set(key_templates)
    rows_out: list[dict[str, Any]] = []
    for operator, data in runs.items():
        rows = data["complete_template_scale0_contraction_summary"]
        for row in rows:
            contrast = str(row["contrast"])
            if contrast not in wanted:
                continue
            rows_out.append(
                {
                    "operator": operator,
                    "contrast": contrast,
                    "snr": float(row["snr"]),
                    "noise_std_median": float(row["noise_std_median"]),
                    "observable_signal_std_median": float(row["observable_signal_std_median"]),
                    "direct_info_median": float(row["direct_info_median"]),
                    "posterior_variance_median": float(row["posterior_variance_median"]),
                    "prior_variance_median": float(row["prior_variance_median"]),
                    "contraction_ratio_median": float(row["contraction_ratio_median"]),
                    "prior_sd_delta_median": float(row["prior_sd_delta_median"]),
                    "posterior_sd_delta_median": float(row["posterior_sd_delta_median"]),
                }
            )
    return sorted(rows_out, key=lambda row: (row["contrast"], row["operator"], row["snr"]))


def geometry_audit(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for operator, data in runs.items():
        sample_summaries = data.get("sample_summaries", [])
        lead_norms = [
            float(row["lead_field_frobenius_norm"])
            for row in sample_summaries
            if "lead_field_frobenius_norm" in row
        ]
        signal_stds = [
            float(row["observable_signal_std"])
            for row in sample_summaries
            if "observable_signal_std" in row
        ]
        out[operator] = {
            "noise_axis": data.get("noise_axis"),
            "noise_model": data.get("noise_model"),
            "snrs": data.get("snrs"),
            "lead_field_provider": data.get("lead_field_provider"),
            "lead_field_reference": data.get("lead_field_reference"),
            "lead_field_scale": data.get("lead_field_scale"),
            "random_reference_frobenius_norm": data.get("random_reference_frobenius_norm"),
            "lead_field_frobenius_norm_median": (
                None if not lead_norms else float(np.median(lead_norms))
            ),
            "observable_signal_std_median": (
                None if not signal_stds else float(np.median(signal_stds))
            ),
            "n_anatomies": data.get("n_anatomies"),
            "n_steps": data.get("n_steps"),
            "seed": data.get("seed"),
            "observable": data.get("observable"),
            "band": data.get("band"),
            "bem_metadata": data.get("bem_metadata"),
        }
    return out


def compare_cliffs(
    cliffs: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.95,
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, float], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in cliffs:
        by_key[(str(row["contrast"]), float(row["threshold"]))][str(row["operator"])] = row

    out: list[dict[str, Any]] = []
    for (contrast, row_threshold), group in sorted(by_key.items()):
        if abs(row_threshold - float(threshold)) > 1e-12:
            continue
        random_cliff = group.get("random", {}).get("cliff_snr")
        bem_cliff = group.get("bem", {}).get("cliff_snr")
        random_value = None if random_cliff is None else _safe_float(random_cliff)
        bem_value = None if bem_cliff is None else _safe_float(bem_cliff)
        if random_value is None or bem_value is None:
            ratio = None
            direction = "missing"
        else:
            ratio = bem_value / max(random_value, 1e-300)
            if ratio < 1.0:
                direction = "bem_easier_lower_cliff_snr"
            elif ratio > 1.0:
                direction = "bem_harder_higher_cliff_snr"
            else:
                direction = "unchanged"
        out.append(
            {
                "contrast": contrast,
                "threshold": float(row_threshold),
                "random_cliff_snr": random_value,
                "bem_cliff_snr": bem_value,
                "bem_over_random_cliff_snr": ratio,
                "direction": direction,
            }
        )
    return out


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown_summary(
    path: Path,
    *,
    runs: Mapping[str, Mapping[str, Any]],
    counts: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    key_rows: Sequence[Mapping[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append("# BEM SNR Ladder Summary")
    lines.append("")
    lines.append("## Run Audit")
    for operator, data in runs.items():
        lines.append(
            "- "
            f"{operator}: provider={data.get('lead_field_provider')}, "
            f"reference={data.get('lead_field_reference')}, "
            f"scale={data.get('lead_field_scale')}, "
            f"axis={data.get('noise_axis')}, "
            f"n={data.get('n_anatomies')}, steps={data.get('n_steps')}"
        )
    lines.append("")
    lines.append("## Template Counts Below 0.95")
    for row in counts:
        if "n_below_0p95" not in row:
            continue
        lines.append(
            "- "
            f"{row['operator']} SNR={row['snr']:g}: "
            f"{row['n_below_0p95']}/{row['n_templates']}"
        )
    lines.append("")
    lines.append("## Cliff Comparison At 0.95")
    for row in comparisons[:20]:
        lines.append(
            "- "
            f"{row['contrast']}: random={row['random_cliff_snr']}, "
            f"bem={row['bem_cliff_snr']}, direction={row['direction']}"
        )
    lines.append("")
    lines.append("## Key Template Rows")
    for row in key_rows:
        lines.append(
            "- "
            f"{row['operator']} {row['contrast']} SNR={row['snr']:g}: "
            f"contraction={row['contraction_ratio_median']:.6g}"
        )
    path.write_text("\n".join(lines) + "\n")


def summarize_runs(
    *,
    random_json: Path | None,
    bem_json: Path | None,
    output_dir: Path,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    key_templates: Sequence[str] = DEFAULT_KEY_TEMPLATES,
) -> dict[str, Any]:
    runs = load_available_runs(random_json=random_json, bem_json=bem_json)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = template_counts_by_snr(runs, thresholds=thresholds)
    cliffs = template_cliffs(runs, thresholds=thresholds)
    key_rows = key_template_curves(runs, key_templates=key_templates)
    comparisons = compare_cliffs(cliffs, threshold=0.95)
    audit = geometry_audit(runs)

    _write_csv(output_dir / "template_counts_by_snr.csv", counts)
    _write_csv(output_dir / "template_cliffs.csv", cliffs)
    _write_csv(output_dir / "key_template_curves.csv", key_rows)
    _write_csv(output_dir / "cliff_comparison_0p95.csv", comparisons)

    summary = {
        "inputs": {
            "random_json": None if random_json is None else str(random_json),
            "bem_json": None if bem_json is None else str(bem_json),
        },
        "thresholds": [float(value) for value in thresholds],
        "key_templates": list(key_templates),
        "geometry_audit": audit,
        "counts_by_snr": counts,
        "cliff_comparison_0p95": comparisons,
        "outputs": {
            "template_counts_by_snr": str(output_dir / "template_counts_by_snr.csv"),
            "template_cliffs": str(output_dir / "template_cliffs.csv"),
            "key_template_curves": str(output_dir / "key_template_curves.csv"),
            "cliff_comparison_0p95": str(output_dir / "cliff_comparison_0p95.csv"),
        },
    }
    (output_dir / "ladder_summary.json").write_text(json.dumps(summary, indent=2))
    _write_markdown_summary(
        output_dir / "ladder_summary.md",
        runs=runs,
        counts=counts,
        comparisons=comparisons,
        key_rows=key_rows,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-json", type=Path, default=None)
    parser.add_argument("--bem-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{value:g}" for value in DEFAULT_THRESHOLDS),
        help="Comma-separated contraction thresholds.",
    )
    parser.add_argument(
        "--key-templates",
        default=",".join(DEFAULT_KEY_TEMPLATES),
        help="Comma-separated template names to extract as full curves.",
    )
    args = parser.parse_args(argv)

    summary = summarize_runs(
        random_json=args.random_json,
        bem_json=args.bem_json,
        output_dir=args.output_dir,
        thresholds=parse_float_list(args.thresholds),
        key_templates=parse_string_list(args.key_templates),
    )
    print(json.dumps(summary["outputs"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
