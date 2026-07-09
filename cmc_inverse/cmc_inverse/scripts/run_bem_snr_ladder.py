"""Run the random-vs-fsaverage-BEM SNR ladder with complete run logs.

This is an orchestration wrapper around ``run_estimable_direction_naming``.
It does not change the identifiability calculation. Its job is to make the
comparison reproducible:

* both operators are evaluated on the SNR axis;
* common-average reference is applied symmetrically by default;
* BEM can receive only a single global Frobenius scale match;
* every subprocess stdout/stderr stream is tee'd into a log file;
* run metadata, git state, package versions, and generated file paths are saved.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cmc_inverse.scripts.summarize_bem_snr_ladder import summarize_runs

DEFAULT_SNRS = "3,10,20,40,100,300,1000,3000,10000,30000,100000,300000,1000000"
DEFAULT_THRESHOLD_FRACS = "0.01,0.001,0.0001"
MappingLike = dict[str, Any]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _command_text(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def _run_capture(command: Sequence[str], *, cwd: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            check=False,
            text=True,
            capture_output=True,
        )
        return {
            "command": list(command),
            "returncode": int(completed.returncode),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except OSError as exc:
        return {
            "command": list(command),
            "returncode": None,
            "stdout": "",
            "stderr": repr(exc),
        }


def configure_local_runtime_environment(output_dir: Path) -> dict[str, str]:
    """Set writable cache/config locations for MNE, Matplotlib, and Numba."""

    cache_root = output_dir / "runtime_cache"
    matplotlib_dir = cache_root / "matplotlib"
    mne_home_dir = cache_root / "mne_home"
    mne_data_fallback = cache_root / "mne_data"
    for path in (matplotlib_dir, mne_home_dir, mne_data_fallback):
        path.mkdir(parents=True, exist_ok=True)

    existing_mne_data = Path.home() / "mne_data"
    mne_data_dir = existing_mne_data if existing_mne_data.exists() else mne_data_fallback

    defaults = {
        "MPLCONFIGDIR": str(matplotlib_dir),
        # MNE 1.11 still consults ~/.mne unless this test hook is set.
        "_MNE_FAKE_HOME_DIR": str(mne_home_dir),
        "MNE_DATA": str(mne_data_dir),
        # The installed MNE/Numba combination can fail while caching helpers
        # from site-packages. This analysis does not require Numba JIT.
        "NUMBA_DISABLE_JIT": "1",
    }
    applied: dict[str, str] = {}
    for key, value in defaults.items():
        if not os.environ.get(key):
            os.environ[key] = value
            applied[key] = value
    return applied


def _write_text_capture(path: Path, capture: MappingLike) -> None:
    text = (
        f"$ {_command_text(capture['command'])}\n"
        f"returncode={capture['returncode']}\n\n"
        "## stdout\n"
        f"{capture['stdout']}\n"
        "## stderr\n"
        f"{capture['stderr']}\n"
    )
    path.write_text(text)


def collect_environment_metadata(
    *, cwd: Path, python_executable: str, output_dir: Path
) -> dict[str, Any]:
    captures = {
        "python_version": _run_capture([python_executable, "--version"], cwd=cwd),
        "git_root": _run_capture(["git", "rev-parse", "--show-toplevel"], cwd=cwd),
        "git_head": _run_capture(["git", "rev-parse", "HEAD"], cwd=cwd),
        "git_status_short": _run_capture(["git", "status", "--short"], cwd=cwd),
        "git_diff_stat": _run_capture(["git", "diff", "--stat"], cwd=cwd),
        "pip_freeze": _run_capture([python_executable, "-m", "pip", "freeze"], cwd=cwd),
        "package_versions": _run_capture(
            [
                python_executable,
                "-c",
                (
                    "import importlib.util, json, platform; "
                    "mods=['numpy','torch','mne','nibabel','matplotlib']; "
                    "out={'python': platform.python_version(), 'packages': {}}; "
                    "import importlib.metadata as md; "
                    "\nfor m in mods:\n"
                    "    try: out['packages'][m]=md.version(m)\n"
                    "    except Exception as exc: out['packages'][m]=repr(exc)\n"
                    "print(json.dumps(out, indent=2))"
                ),
            ],
            cwd=cwd,
        ),
        "mne_sys_info": _run_capture(
            [
                python_executable,
                "-c",
                (
                    "import importlib.util; "
                    "spec=importlib.util.find_spec('mne'); "
                    "\nif spec is None:\n"
                    "    print('mne not installed')\n"
                    "else:\n"
                    "    import traceback\n"
                    "    import mne\n"
                    "    try:\n"
                    "        mne.sys_info()\n"
                    "    except Exception:\n"
                    "        print('mne.sys_info() failed; traceback follows')\n"
                    "        traceback.print_exc()"
                ),
            ],
            cwd=cwd,
        ),
    }
    for name, capture in captures.items():
        _write_text_capture(output_dir / f"{name}.log", capture)

    selected_env_keys = (
        "MNE_DATA",
        "SUBJECTS_DIR",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "PYTHONPATH",
        "MPLCONFIGDIR",
        "_MNE_FAKE_HOME_DIR",
        "MNE_DATA",
        "NUMBA_DISABLE_JIT",
    )
    return {
        "created_at_utc": _utc_now(),
        "cwd": str(cwd),
        "python_executable": python_executable,
        "platform": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "selected_environment": {
            key: os.environ.get(key) for key in selected_env_keys if os.environ.get(key)
        },
        "captures": {
            key: {
                "returncode": value["returncode"],
                "log": str(output_dir / f"{key}.log"),
            }
            for key, value in captures.items()
        },
    }


def _analysis_command(
    *,
    python_executable: str,
    config: Path,
    output: Path,
    n_anatomies: int,
    n_steps: int,
    seed: int,
    observable: str,
    band: str,
    snrs: str,
    threshold_fracs: str,
    n_directions: int,
    top_k: int,
    rcond: float,
    lead_field_provider: str,
    lead_field_reference: str,
    lead_field_scale: str,
    bem_metadata_output: Path | None,
) -> list[str]:
    command = [
        python_executable,
        "-m",
        "cmc_inverse.scripts.run_estimable_direction_naming",
        "--config",
        str(config),
        "--output",
        str(output),
        "--n-anatomies",
        str(n_anatomies),
        "--n-steps",
        str(n_steps),
        "--seed",
        str(seed),
        "--observable",
        observable,
        "--band",
        band,
        "--snrs",
        snrs,
        "--threshold-fracs",
        threshold_fracs,
        "--n-directions",
        str(n_directions),
        "--top-k",
        str(top_k),
        "--rcond",
        f"{rcond:g}",
        "--lead-field-provider",
        lead_field_provider,
        "--lead-field-reference",
        lead_field_reference,
    ]
    if lead_field_scale != "none":
        command.extend(["--lead-field-scale", lead_field_scale])
    if bem_metadata_output is not None:
        command.extend(["--bem-metadata-output", str(bem_metadata_output)])
    return command


def run_and_tee(command: Sequence[str], *, cwd: Path, log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    started_at = _utc_now()
    with log_path.open("w") as log:
        log.write(f"started_at_utc={started_at}\n")
        log.write(f"cwd={cwd}\n")
        log.write(f"$ {_command_text(command)}\n\n")
        log.flush()
        print(f"$ {_command_text(command)}", flush=True)
        proc = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        returncode = proc.wait()
        ended_at = _utc_now()
        duration_seconds = time.monotonic() - start
        footer = (
            "\n"
            f"ended_at_utc={ended_at}\n"
            f"returncode={returncode}\n"
            f"duration_seconds={duration_seconds:.3f}\n"
        )
        log.write(footer)
        log.flush()
        sys.stdout.write(footer)
    return {
        "command": list(command),
        "log_path": str(log_path),
        "started_at_utc": started_at,
        "ended_at_utc": ended_at,
        "duration_seconds": duration_seconds,
        "returncode": int(returncode),
    }


def _write_manifest(path: Path, manifest: MappingLike) -> None:
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("cmc_inverse/configs/bem_ladder_synthetic.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to results_estimability/bem_ladder_<timestamp>.",
    )
    parser.add_argument("--n-anatomies", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observable", default="csd", choices=["csd", "complex", "magnitude"])
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--snrs", default=DEFAULT_SNRS)
    parser.add_argument("--threshold-fracs", default=DEFAULT_THRESHOLD_FRACS)
    parser.add_argument("--n-directions", type=int, default=104)
    parser.add_argument("--top-k", type=int, default=104)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument(
        "--lead-field-reference",
        default="common-average",
        choices=["none", "common-average"],
    )
    parser.add_argument(
        "--bem-scale",
        default="match-random-median-frobenius",
        choices=["none", "match-random-median-frobenius"],
    )
    parser.add_argument(
        "--run",
        default="both",
        choices=["both", "random", "bem", "summary-only"],
        help="Which stages to execute.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a stage when its JSON output already exists.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not write derived CSV/JSON summaries after the run.",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.n_anatomies <= 0:
        raise ValueError("--n-anatomies must be positive")
    if args.n_steps <= 0:
        raise ValueError("--n-steps must be positive")
    if args.n_directions <= 0 or args.top_k <= 0:
        raise ValueError("--n-directions and --top-k must be positive")
    if args.rcond < 0.0:
        raise ValueError("--rcond must be non-negative")

    cwd = Path.cwd()
    output_dir = args.output_dir or Path("results_estimability") / f"bem_ladder_{_timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_env_defaults = configure_local_runtime_environment(output_dir)
    random_json = output_dir / f"random_snr_n{args.n_anatomies}_top{args.top_k}.json"
    bem_json = output_dir / f"bem_snr_n{args.n_anatomies}_top{args.top_k}.json"
    bem_metadata = output_dir / "bem_metadata.json"
    manifest_path = output_dir / "run_manifest.json"

    random_command = _analysis_command(
        python_executable=args.python,
        config=args.config,
        output=random_json,
        n_anatomies=args.n_anatomies,
        n_steps=args.n_steps,
        seed=args.seed,
        observable=args.observable,
        band=args.band,
        snrs=args.snrs,
        threshold_fracs=args.threshold_fracs,
        n_directions=args.n_directions,
        top_k=args.top_k,
        rcond=args.rcond,
        lead_field_provider="sample",
        lead_field_reference=args.lead_field_reference,
        lead_field_scale="none",
        bem_metadata_output=None,
    )
    bem_command = _analysis_command(
        python_executable=args.python,
        config=args.config,
        output=bem_json,
        n_anatomies=args.n_anatomies,
        n_steps=args.n_steps,
        seed=args.seed,
        observable=args.observable,
        band=args.band,
        snrs=args.snrs,
        threshold_fracs=args.threshold_fracs,
        n_directions=args.n_directions,
        top_k=args.top_k,
        rcond=args.rcond,
        lead_field_provider="fsaverage-bem",
        lead_field_reference=args.lead_field_reference,
        lead_field_scale=args.bem_scale,
        bem_metadata_output=bem_metadata,
    )

    manifest: dict[str, Any] = {
        "created_at_utc": _utc_now(),
        "output_dir": str(output_dir),
        "args": vars(args) | {"config": str(args.config), "output_dir": str(output_dir)},
        "files": {
            "random_json": str(random_json),
            "bem_json": str(bem_json),
            "bem_metadata": str(bem_metadata),
            "random_stdout": str(output_dir / f"{random_json.stem}.stdout"),
            "bem_stdout": str(output_dir / f"{bem_json.stem}.stdout"),
        },
        "commands": {
            "random": random_command,
            "bem": bem_command,
        },
        "environment": collect_environment_metadata(
            cwd=cwd,
            python_executable=args.python,
            output_dir=output_dir,
        ),
        "runtime_env_defaults_applied": runtime_env_defaults,
        "stages": [],
    }
    _write_manifest(manifest_path, manifest)

    if args.dry_run:
        print(json.dumps(manifest["commands"], indent=2))
        print(f"wrote dry-run manifest: {manifest_path}")
        return 0

    failed = False
    if args.run in {"both", "random"}:
        if args.skip_existing and random_json.exists():
            stage = {"name": "random", "skipped": True, "reason": "output exists"}
        else:
            stage = run_and_tee(
                random_command,
                cwd=cwd,
                log_path=output_dir / f"{random_json.stem}.stdout",
            )
            stage["name"] = "random"
            failed = failed or int(stage["returncode"]) != 0
        manifest["stages"].append(stage)
        _write_manifest(manifest_path, manifest)

    if args.run in {"both", "bem"} and not failed:
        if args.skip_existing and bem_json.exists():
            stage = {"name": "bem", "skipped": True, "reason": "output exists"}
        else:
            stage = run_and_tee(
                bem_command,
                cwd=cwd,
                log_path=output_dir / f"{bem_json.stem}.stdout",
            )
            stage["name"] = "bem"
            failed = failed or int(stage["returncode"]) != 0
        manifest["stages"].append(stage)
        _write_manifest(manifest_path, manifest)

    if failed:
        manifest["completed_at_utc"] = _utc_now()
        manifest["status"] = "failed"
        _write_manifest(manifest_path, manifest)
        print(f"run failed; see {manifest_path}")
        return 1

    if not args.no_summary:
        summary = summarize_runs(
            random_json=random_json if random_json.exists() else None,
            bem_json=bem_json if bem_json.exists() else None,
            output_dir=output_dir,
        )
        manifest["summary"] = summary["outputs"]

    manifest["completed_at_utc"] = _utc_now()
    manifest["status"] = "complete"
    _write_manifest(manifest_path, manifest)
    print(f"wrote run manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
