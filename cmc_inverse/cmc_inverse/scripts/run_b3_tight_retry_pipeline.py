"""Local operator pipeline for the manifest-backed B3 tight-prior retry.

The default mode is a dry run: it writes an operator manifest with every command
that would be executed, but it does not launch the expensive MAP fit. Use
``--execute`` only when ready to spend compute locally.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

_DEFAULT_CONFIG = Path("cmc_inverse/configs/small_synthetic.yaml")
_DEFAULT_MANIFEST = Path(
    "docs/tight_prior_diag_manifest_spm_cmc_tau_gain_h_sensitivity_20260701.json"
)
_DEFAULT_CERTIFICATE = Path(
    "results_inference_calibration/"
    "b3_certificate_compare_seed11_n1_steps160_snr40.json"
)
_DEFAULT_BASE_B3_DIR = Path(
    "results_inference_calibration/"
    "b3_noisy_n1_steps160_snr40_20260630_230417"
)
Runner = Callable[[list[str], Path], int]


@dataclass(frozen=True)
class PipelineStep:
    name: str
    command: list[str]
    log_path: Path


@dataclass(frozen=True)
class PipelinePlan:
    run_id: str
    tight_b3_dir: Path
    manifest_validation_dir: Path
    preflight_report: Path
    audit_dir: Path
    comparison_output_dir: Path
    dcm_only_output_dir: Path
    operator_manifest: Path
    steps: list[PipelineStep]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=_DEFAULT_CONFIG, type=Path)
    parser.add_argument("--tight-prior-manifest", default=_DEFAULT_MANIFEST, type=Path)
    parser.add_argument("--certificate", default=_DEFAULT_CERTIFICATE, type=Path)
    parser.add_argument("--base-b3-dir", default=_DEFAULT_BASE_B3_DIR, type=Path)
    parser.add_argument("--output-root", default=Path("results_inference_calibration"), type=Path)
    parser.add_argument("--reports-root", default=Path("reports"), type=Path)
    parser.add_argument("--comparison-output-dir", default=None, type=Path)
    parser.add_argument("--dcm-only-output-dir", default=None, type=Path)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--snr", default=40.0, type=float)
    parser.add_argument("--n-samples", default=1, type=int)
    parser.add_argument("--n-steps", default=160, type=int)
    parser.add_argument("--observable", default="csd")
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--max-iters", default=200, type=int)
    parser.add_argument("--gradient-tol", default=1.0, type=float)
    parser.add_argument("--line-search-shrink", default=0.5, type=float)
    parser.add_argument("--noise-floor-min-fraction", default=0.05, type=float)
    parser.add_argument("--target-noise-mode", default="noisy")
    parser.add_argument("--target-noise-seed", default=11, type=int)
    parser.add_argument("--tight-prior-scale", default=1.0, type=float)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run or dry-run only manifest validation and readiness preflight.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run subprocesses. Without this flag, only write a manifest.",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> list[str]:
    """Return run-parameter validation errors before paths are constructed.

    The operator wrapper launches expensive MAP jobs and writes run manifests.
    Rejecting invalid scientific controls here prevents values such as NaN SNRs
    or nonpositive tolerances from leaking into output names, logs, or heavy
    subprocess calls.
    """

    errors: list[str] = []

    def require_positive_float(field: str, label: str) -> None:
        value = float(getattr(args, field))
        if not math.isfinite(value) or value <= 0.0:
            errors.append(f"{label} must be finite and > 0; got {value!r}")

    def require_positive_int(field: str, label: str) -> None:
        value = int(getattr(args, field))
        if value <= 0:
            errors.append(f"{label} must be > 0; got {value!r}")

    def require_nonnegative_int(field: str, label: str) -> None:
        value = int(getattr(args, field))
        if value < 0:
            errors.append(f"{label} must be >= 0; got {value!r}")

    require_positive_float("snr", "--snr")
    require_positive_int("n_samples", "--n-samples")
    require_positive_int("n_steps", "--n-steps")
    require_nonnegative_int("seed", "--seed")
    require_positive_int("max_iters", "--max-iters")
    require_positive_float("gradient_tol", "--gradient-tol")
    require_nonnegative_int("target_noise_seed", "--target-noise-seed")
    require_positive_float("tight_prior_scale", "--tight-prior-scale")

    line_search_shrink = float(args.line_search_shrink)
    if not math.isfinite(line_search_shrink) or not (0.0 < line_search_shrink < 1.0):
        errors.append(
            "--line-search-shrink must be finite and in the open interval "
            f"(0, 1); got {line_search_shrink!r}"
        )

    noise_floor_min_fraction = float(args.noise_floor_min_fraction)
    if not math.isfinite(noise_floor_min_fraction) or not (
        0.0 <= noise_floor_min_fraction <= 1.0
    ):
        errors.append(
            "--noise-floor-min-fraction must be finite and in the closed "
            f"interval [0, 1]; got {noise_floor_min_fraction!r}"
        )

    return errors


def _format_float(value: float) -> str:
    return f"{value:g}"


def _snr_label(snr: float) -> str:
    return _format_float(snr).replace(".", "p").replace("-", "neg")


def _dimension_label(*, seed: int, n_samples: int, snr: float) -> str:
    return f"seed{seed}_n{n_samples}_snr{_snr_label(snr)}"


def _default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _python_module_command(module: str) -> list[str]:
    return [sys.executable, "-m", module]


def build_pipeline_plan(args: argparse.Namespace) -> PipelinePlan:
    run_id = str(args.run_id or _default_run_id())
    snr = float(args.snr)
    snr_text = _format_float(snr)
    dimension_label = _dimension_label(
        seed=int(args.seed),
        n_samples=int(args.n_samples),
        snr=snr,
    )

    output_root = Path(args.output_root)
    reports_root = Path(args.reports_root)
    tight_b3_dir_name = (
        f"b3_tight_retry_preflight_operator_{dimension_label}_{run_id}"
        if args.preflight_only
        else f"b3_prod_{dimension_label}_tight_anchored_{run_id}"
    )
    tight_b3_dir = output_root / tight_b3_dir_name
    manifest_validation_dir = (
        output_root / f"tight_prior_manifest_preflight_{dimension_label}_{run_id}"
    )
    preflight_report = (
        reports_root
        / f"b3_tight_retry_preflight_{dimension_label}_{run_id}.json"
    )
    audit_dir = reports_root / f"b3_tight_retry_audit_{dimension_label}_{run_id}"
    comparison_output_dir = (
        Path(args.comparison_output_dir)
        if args.comparison_output_dir is not None
        else reports_root / f"b3_certificate_comparison_{dimension_label}_{run_id}"
    )
    dcm_only_output_dir = (
        Path(args.dcm_only_output_dir)
        if args.dcm_only_output_dir is not None
        else reports_root
        / f"b3_certificate_comparison_{dimension_label}_dcm_anchored_{run_id}"
    )
    log_dir = tight_b3_dir / "operator_logs"
    operator_manifest = tight_b3_dir / "operator_manifest.json"

    manifest_validate = PipelineStep(
        name="manifest_validate",
        log_path=log_dir / "01_manifest_validate.log",
        command=[
            *_python_module_command("cmc_inverse.scripts.run_b3_laplace_map_contrasts"),
            "--config",
            str(args.config),
            "--output-dir",
            str(manifest_validation_dir),
            "--n-samples",
            str(args.n_samples),
            "--n-steps",
            str(args.n_steps),
            "--snrs",
            snr_text,
            "--observable",
            str(args.observable),
            "--band",
            str(args.band),
            "--seed",
            str(args.seed),
            "--prior-regimes",
            "tight_dcm",
            "--tight-prior-scale",
            _format_float(float(args.tight_prior_scale)),
            "--tight-prior-manifest",
            str(args.tight_prior_manifest),
            "--validate-tight-prior-manifest-only",
        ],
    )
    readiness_preflight = PipelineStep(
        name="readiness_preflight",
        log_path=log_dir / "02_readiness_preflight.log",
        command=[
            *_python_module_command("cmc_inverse.scripts.preflight_b3_tight_retry"),
            "--certificate",
            str(args.certificate),
            "--base-b3-dir",
            str(args.base_b3_dir),
            "--tight-prior-manifest",
            str(args.tight_prior_manifest),
            "--tight-prior-scale",
            _format_float(float(args.tight_prior_scale)),
            "--snr",
            snr_text,
            "--output",
            str(preflight_report),
        ],
    )
    tight_retry = PipelineStep(
        name="tight_retry",
        log_path=log_dir / "03_tight_retry.log",
        command=[
            *_python_module_command("cmc_inverse.scripts.run_b3_laplace_map_contrasts"),
            "--config",
            str(args.config),
            "--output-dir",
            str(tight_b3_dir),
            "--n-samples",
            str(args.n_samples),
            "--n-steps",
            str(args.n_steps),
            "--snrs",
            snr_text,
            "--observable",
            str(args.observable),
            "--band",
            str(args.band),
            "--seed",
            str(args.seed),
            "--max-iters",
            str(args.max_iters),
            "--gradient-tol",
            _format_float(float(args.gradient_tol)),
            "--line-search-shrink",
            _format_float(float(args.line_search_shrink)),
            "--noise-floor-min-fraction",
            _format_float(float(args.noise_floor_min_fraction)),
            "--target-noise-mode",
            str(args.target_noise_mode),
            "--target-noise-seed",
            str(args.target_noise_seed),
            "--prior-regimes",
            "tight_dcm",
            "--tight-prior-scale",
            _format_float(float(args.tight_prior_scale)),
            "--tight-prior-manifest",
            str(args.tight_prior_manifest),
        ],
    )
    post_run_audit = PipelineStep(
        name="post_run_audit",
        log_path=log_dir / "04_post_run_audit.log",
        command=[
            *_python_module_command("cmc_inverse.scripts.audit_b3_tight_retry"),
            "--certificate",
            str(args.certificate),
            "--base-b3-dir",
            str(args.base_b3_dir),
            "--tight-b3-dir",
            str(tight_b3_dir),
            "--output-dir",
            str(audit_dir),
            "--comparison-output-dir",
            str(comparison_output_dir),
            "--dcm-only-output-dir",
            str(dcm_only_output_dir),
            "--snr",
            snr_text,
        ],
    )

    steps = [manifest_validate, readiness_preflight]
    if not args.preflight_only:
        steps.extend([tight_retry, post_run_audit])

    return PipelinePlan(
        run_id=run_id,
        tight_b3_dir=tight_b3_dir,
        manifest_validation_dir=manifest_validation_dir,
        preflight_report=preflight_report,
        audit_dir=audit_dir,
        comparison_output_dir=comparison_output_dir,
        dcm_only_output_dir=dcm_only_output_dir,
        operator_manifest=operator_manifest,
        steps=steps,
    )


def _step_payload(step: PipelineStep) -> dict[str, object]:
    return {
        "name": step.name,
        "command": step.command,
        "log_path": str(step.log_path),
    }


def _expected_status(plan: PipelinePlan) -> str:
    step_names = [step.name for step in plan.steps]
    if step_names == ["manifest_validate", "readiness_preflight"]:
        return "operator_preflight_passed"
    return "operator_pipeline_passed"


def _status_guard_command(plan: PipelinePlan) -> list[str]:
    expected_status = _expected_status(plan)
    return [
        "python",
        "-m",
        "cmc_inverse.scripts.summarize_b3_tight_retry_pipeline",
        str(plan.tight_b3_dir),
        "--require-status",
        expected_status,
        "--require-manifest-guard-consistent",
    ]


def _write_operator_manifest(
    plan: PipelinePlan,
    *,
    mode: str,
    completed_steps: list[str] | None = None,
    failed_step: str | None = None,
    return_code: int | None = None,
) -> None:
    plan.operator_manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": mode,
        "run_id": plan.run_id,
        "tight_b3_dir": str(plan.tight_b3_dir),
        "manifest_validation_dir": str(plan.manifest_validation_dir),
        "preflight_report": str(plan.preflight_report),
        "audit_dir": str(plan.audit_dir),
        "comparison_output_dir": str(plan.comparison_output_dir),
        "dcm_only_output_dir": str(plan.dcm_only_output_dir),
        "operator_manifest": str(plan.operator_manifest),
        "expected_status": _expected_status(plan),
        "status_guard_command": _status_guard_command(plan),
        "completed_steps": completed_steps or [],
        "failed_step": failed_step,
        "return_code": return_code,
        "steps": [_step_payload(step) for step in plan.steps],
    }
    plan.operator_manifest.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


_PROTECTED_B3_OUTPUT_FILES = (
    "run_manifest.json",
    "tight_prior_manifest.json",
    "tight_prior_manifest_validation.json",
    "progress.jsonl",
    "map_diagnostics.jsonl",
    "b3_laplace_map_contrast_rows.csv",
    "b3_laplace_map_summary.json",
)


def _non_empty_path(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(path.iterdir())
    return False


def _existing_artifact_conflicts(
    plan: PipelinePlan,
    *,
    include_report_outputs: bool,
) -> list[Path]:
    conflicts = [
        plan.tight_b3_dir / name
        for name in _PROTECTED_B3_OUTPUT_FILES
        if (plan.tight_b3_dir / name).exists()
    ]
    if include_report_outputs:
        for path in (
            plan.audit_dir,
            plan.comparison_output_dir,
            plan.dcm_only_output_dir,
        ):
            if _non_empty_path(path):
                conflicts.append(path)
    return conflicts


def _default_runner(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n\n")
        handle.flush()
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return int(completed.returncode)


def _print_plan(plan: PipelinePlan, *, execute: bool) -> None:
    mode = "execute" if execute else "dry-run"
    print(f"mode: {mode}")
    print(f"operator_manifest: {plan.operator_manifest}")
    print(f"tight_b3_dir: {plan.tight_b3_dir}")
    print(f"audit_dir: {plan.audit_dir}")
    for index, step in enumerate(plan.steps, start=1):
        print()
        print(f"[{index}] {step.name}")
        print("log:", step.log_path)
        print(" ".join(step.command))
    print()
    print("Post-run guard:")
    print(" ".join(_status_guard_command(plan)))


def main(argv: list[str] | None = None, *, runner: Runner | None = None) -> int:
    args = parse_args(argv)
    validation_errors = _validate_args(args)
    if validation_errors:
        joined = "\n".join(f"  - {error}" for error in validation_errors)
        print(f"invalid B3 tight-retry parameters:\n{joined}", file=sys.stderr)
        return 2

    plan = build_pipeline_plan(args)
    execute = bool(args.execute)
    mode = "execute_preflight_only" if execute and args.preflight_only else (
        "execute" if execute else "dry_run"
    )
    conflicts = _existing_artifact_conflicts(
        plan,
        include_report_outputs=execute and not args.preflight_only,
    )
    if conflicts:
        joined = "\n".join(f"  - {path}" for path in conflicts)
        print(
            "refusing to reuse an output path with existing B3/audit artifacts:\n"
            f"{joined}\n"
            "Choose a new --run-id or move the existing artifacts aside.",
            file=sys.stderr,
        )
        return 2

    _write_operator_manifest(plan, mode=mode)
    _print_plan(plan, execute=execute)
    if not execute:
        print("\nDry run only. Re-run with --execute to launch subprocesses.")
        return 0

    run_step = _default_runner if runner is None else runner
    completed_steps: list[str] = []
    for step in plan.steps:
        return_code = run_step(step.command, step.log_path)
        if return_code != 0:
            _write_operator_manifest(
                plan,
                mode=mode,
                completed_steps=completed_steps,
                failed_step=step.name,
                return_code=return_code,
            )
            print(f"failed step: {step.name}; see {step.log_path}", file=sys.stderr)
            return return_code
        completed_steps.append(step.name)

    _write_operator_manifest(
        plan,
        mode=mode,
        completed_steps=completed_steps,
        return_code=0,
    )
    print(f"pipeline finished; see {plan.operator_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
