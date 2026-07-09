"""Empirical proxy-vs-mechanism demonstration for CMC-EEG.

Goal
----
Convert the "opposite E/I -> same spectrum -> same 1/f slope" claim from a
schematic assertion into a demonstrated, quantified result.

Construction
------------
The mechanistic E/I contrast we probe is `global_H_e_minus_H_i` (raise H_e,
lower H_i), the exact quantity the Fisher certificate flags as not
data-supported at plausible EEG SNR. Non-identifiability of a *contrast* does
NOT mean the naive physical (+1 H_e, -1 H_i) ray leaves the observable
unchanged -- H_e and H_i are individually observable. It means there exists a
*confound direction* in full parameter space along which the contrast changes
but the observable does not, reached by trading off against confounder
parameters (other gains, tau, other regions).

That confound direction solves  min ||J.dtheta||  s.t.  c^T dtheta = 1, i.e.
    d_confound proportional to (F + lambda I)^-1 c,
where F = J^T J is the CSD Fisher information and c is the raw-coordinate
gradient of the H_e-H_i contrast. We compare it against the NAIVE physical
(+1,-1) template move on a shared physical Delta(H_e-H_i) axis.

At each excursion we evaluate the TRUE nonlinear CSD observable g(theta) (the
same flattened cross-spectral-density object the certificate and B3 use), plus
a channel-averaged power spectrum and its aperiodic 1/f slope (the
phenomenological proxy of Gao/Voytek/Martinez-Canada).

Honesty gate
------------
Because the CMC->CSD map is nonlinear, the linear confound direction will drift
off the iso-observable manifold for large excursions. We do NOT assert
iso-spectrality; we MEASURE it. For each excursion we compare
RMS(g(theta) - g(theta*)) against the observable noise level at a plausible SNR
(default 40), and report how large an E/I shift the confound direction sustains
below the noise floor vs the naive move, and what the 1/f slope does.

Scope caveats (printed into the summary):
- Synthetic setup only. The default is the sample lead field from the chosen
  config; use `--config cmc_inverse/configs/bem_ladder_synthetic.yaml` plus
  `--lead-field-provider fsaverage-bem --lead-field-reference common-average`
  for the 64-channel BEM hardening run.
- Local, single-anatomy demonstration unless you loop over `--sample-index`.
  Not real EEG.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("cmc_inverse/configs/small_synthetic.yaml")
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--n-steps",
        type=int,
        default=300,
        help="Forward-sim steps for the FIM/observable/PSD. Longer => finer "
        "frequency resolution but a slower Jacobian.",
    )
    parser.add_argument("--snr", type=float, default=40.0)
    parser.add_argument("--band", type=str, default="1,45")
    parser.add_argument(
        "--target-dphi",
        type=float,
        default=4.0,
        help="Target physical Delta(H_e - H_i) span in mV for the sweep.",
    )
    parser.add_argument("--n-alpha", type=int, default=17)
    parser.add_argument(
        "--rcond",
        type=float,
        default=1e-6,
        help="Tikhonov ridge as a fraction of lambda_max when building the "
        "confound direction (F + rcond*lambda_max I)^-1 c.",
    )
    parser.add_argument(
        "--slope-band",
        type=str,
        default="2,40",
        help="Frequency window (Hz) for the log-log 1/f aperiodic slope fit.",
    )
    parser.add_argument("--gamma-band", type=str, default="30,45")
    parser.add_argument(
        "--burn-in-frac",
        type=float,
        default=0.2,
        help="Fraction of the time series discarded before the PSD/slope fit.",
    )
    parser.add_argument(
        "--lead-field-provider",
        choices=["sample", "fsaverage-bem"],
        default="sample",
        help="Use the simulated sample lead field or the deterministic fsaverage BEM lead field.",
    )
    parser.add_argument(
        "--lead-field-reference",
        choices=["none", "common-average"],
        default="none",
        help="Channel-space reference applied to the lead field before the forward run.",
    )
    parser.add_argument(
        "--lead-field-scale",
        choices=["none", "match-random-median-frobenius"],
        default="none",
        help=(
            "Optional global scale for fsaverage-bem. This is only a readability "
            "normalization; SNR-defined noise is the scale-invariant comparison."
        ),
    )
    parser.add_argument(
        "--bem-metadata-output",
        type=Path,
        default=None,
        help="Optional JSON path for BEM lead-field construction metadata.",
    )
    return parser.parse_args(argv)


def _parse_band(value: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in value.split(","))
    return lo, hi


def _json_default(value: object) -> object:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _git_status() -> str:
    try:
        return subprocess.check_output(
            ["git", "status", "--short"], text=True, stderr=subprocess.STDOUT
        )
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"git status unavailable: {exc}\n"


def write_environment_logs(output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "environment.log").write_text(
        "\n".join(
            [
                f"python={sys.version}",
                f"platform={platform.platform()}",
                f"executable={sys.executable}",
            ]
        )
        + "\n"
    )
    (output_dir / "git_status_short.log").write_text(_git_status())
    manifest = {
        "script": "cmc_inverse.scripts.run_proxy_vs_mechanism",
        "started_unix": time.time(),
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default)
    )


def _lead_field_numpy(lead_field: "torch.Tensor") -> "np.ndarray":
    arr = lead_field.detach().cpu().numpy().astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"lead field must be 2-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lead field contains non-finite values")
    return arr


def _apply_lead_field_reference(
    lead_field: "np.ndarray",
    *,
    reference: str,
) -> "np.ndarray":
    from cmc_inverse.eeg.leadfield_ops import apply_common_average_reference

    if reference == "none":
        return np.asarray(lead_field, dtype=np.float64)
    if reference == "common-average":
        return apply_common_average_reference(lead_field)
    raise ValueError(f"unknown lead-field reference {reference!r}")


def _resolve_lead_field(
    *,
    args: argparse.Namespace,
    samples: list,
    sample_index: int,
    n_regions: int,
) -> tuple["np.ndarray", dict[str, object] | None]:
    """Return the final lead field and optional BEM metadata.

    BEM runs are deliberately strict about channel count. The old 16-channel
    random vs 64-channel BEM comparison was confounded; this helper refuses to
    recreate that mistake. Use `bem_ladder_synthetic.yaml` for 64-channel runs.
    """

    from cmc_inverse.eeg.leadfield_ops import scale_to_frobenius_value

    if args.lead_field_provider == "sample" and args.lead_field_scale != "none":
        raise ValueError("lead-field scaling is only defined for fsaverage-bem")
    if args.lead_field_provider == "sample" and args.bem_metadata_output is not None:
        raise ValueError("--bem-metadata-output requires --lead-field-provider fsaverage-bem")

    sample_lead_fields = [
        _apply_lead_field_reference(
            _lead_field_numpy(sample.lead_field),
            reference=str(args.lead_field_reference),
        )
        for sample in samples
    ]
    sample_norms = [float(np.linalg.norm(lead_field)) for lead_field in sample_lead_fields]
    random_reference_frobenius_norm = float(np.median(sample_norms))

    if args.lead_field_provider == "sample":
        lead_field = sample_lead_fields[int(sample_index)]
        metadata = {
            "lead_field_provider": "sample",
            "lead_field_reference": str(args.lead_field_reference),
            "lead_field_scale": "none",
            "n_channels": int(lead_field.shape[0]),
            "n_regions": int(lead_field.shape[1]),
            "frobenius_norm": float(np.linalg.norm(lead_field)),
            "column_norms": np.linalg.norm(lead_field, axis=0).tolist(),
        }
        return lead_field, metadata

    from cmc_inverse.eeg.bem_leadfield import (
        BemLeadFieldSpec,
        build_fsaverage_bem_lead_field,
    )

    default_spec = BemLeadFieldSpec()
    if n_regions > len(default_spec.label_names):
        raise ValueError(
            f"fsaverage-bem default label set has {len(default_spec.label_names)} "
            f"regions, but this simulation has {n_regions}"
        )
    spec = replace(default_spec, label_names=default_spec.label_names[:n_regions])
    bem_lead_field_raw, bem_metadata = build_fsaverage_bem_lead_field(spec)
    bem_metadata["unreferenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field_raw))
    bem_lead_field = _apply_lead_field_reference(
        bem_lead_field_raw,
        reference=str(args.lead_field_reference),
    )
    bem_metadata["lead_field_provider"] = "fsaverage-bem"
    bem_metadata["lead_field_reference"] = str(args.lead_field_reference)
    bem_metadata["common_average_reference"] = args.lead_field_reference == "common-average"
    bem_metadata["referenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    if args.lead_field_scale == "match-random-median-frobenius":
        bem_metadata["scale_target"] = "random_median_frobenius"
        bem_metadata["random_reference_frobenius_norm"] = random_reference_frobenius_norm
        bem_lead_field = scale_to_frobenius_value(
            bem_lead_field,
            target_norm=random_reference_frobenius_norm,
        )
    else:
        bem_metadata["scale_target"] = "none"
    bem_metadata["lead_field_scale"] = str(args.lead_field_scale)
    bem_metadata["final_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    bem_metadata["final_column_norms"] = np.linalg.norm(bem_lead_field, axis=0).tolist()
    bem_metadata["n_channels"] = int(bem_lead_field.shape[0])
    bem_metadata["n_regions"] = int(bem_lead_field.shape[1])

    if bem_lead_field.shape[1] != n_regions:
        raise ValueError(
            f"BEM lead field has {bem_lead_field.shape[1]} regions, expected {n_regions}"
        )
    expected_n_channels = int(sample_lead_fields[int(sample_index)].shape[0])
    if bem_lead_field.shape[0] != expected_n_channels:
        raise ValueError(
            "BEM/random proxy hardening changed the number of EEG channels: "
            f"BEM has {bem_lead_field.shape[0]} channels, but the simulation "
            f"config generated {expected_n_channels}. Use "
            "cmc_inverse/configs/bem_ladder_synthetic.yaml or another config "
            "with simulation.n_channels=64."
        )
    if args.bem_metadata_output is not None:
        args.bem_metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.bem_metadata_output.write_text(json.dumps(bem_metadata, indent=2, allow_nan=False))
    return bem_lead_field, bem_metadata


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    write_environment_logs(args.output_dir, args)

    import numpy as np
    import torch

    from cmc_inverse.cmc.node_torch import (
        _P_H_E,
        _P_H_I,
        constrain_params,
    )
    from cmc_inverse.evaluation.estimable_directions import (
        PARAM_NAMES,
        physical_template_vectors,
        raw_contrast_from_physical_template,
    )
    from cmc_inverse.evaluation.fisher_information import (
        _eeg_to_observable,
        _run_eeg_forward,
        compute_theta_fim_at_raw,
        theta_raw_from_physical,
    )
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    band = _parse_band(args.band)
    slope_band = _parse_band(args.slope_band)
    gamma_band = _parse_band(args.gamma_band)

    cfg = load_config(str(args.config))
    sim_cfg = make_simulation_config(cfg)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    samples = simulate_batch(sim_cfg, n_samples=int(args.n_samples), rng=rng)
    sample = samples[int(args.sample_index)]
    n_regions = int(sample.sc.shape[0])

    lead_field_np, lead_field_metadata = _resolve_lead_field(
        args=args,
        samples=samples,
        sample_index=int(args.sample_index),
        n_regions=n_regions,
    )
    sample = replace(
        sample,
        lead_field=torch.as_tensor(lead_field_np, dtype=sample.lead_field.dtype),
    )

    model = InverseModel.from_config(
        cfg,
        lead_field=sample.lead_field,
        n_sim_steps=int(args.n_steps),
        dt=sim_cfg.dt,
    )
    fs = 1000.0 / float(model.simulator.dt)
    n_channels = int(sample.lead_field.shape[0])
    distances = sample.distances if model.use_delays else None

    # Canonical operating point in raw coords (this IS the reference; round-trip
    # through constrain_params keeps everything self-consistent so that s=0
    # reproduces g_star exactly).
    params_star = sample.params.float().clone()  # [R, N_PARAMS]
    raw_star = theta_raw_from_physical(params_star).reshape(-1)  # [R*N_PARAMS]
    params_star_c = constrain_params(raw_star.reshape(n_regions, -1))
    he_star = float(params_star_c[:, _P_H_E].mean())
    hi_star = float(params_star_c[:, _P_H_I].mean())
    phi_star = he_star - hi_star  # the H_e - H_i contrast at the operating point

    def forward_eeg_raw(raw_vec: "torch.Tensor") -> "torch.Tensor":
        params_c = constrain_params(raw_vec.reshape(n_regions, -1))
        return _run_eeg_forward(
            sample.g_ff.float(),
            sample.g_fb.float(),
            sample.trajectory[0].float(),
            params_c.float(),
            model.simulator,
            model.forward_model,
            int(args.n_steps),
            distances,
        )

    def observable(eeg: "torch.Tensor") -> "torch.Tensor":
        return _eeg_to_observable(eeg, "csd", band=band, fs=fs).detach()

    def channel_avg_psd(eeg: "torch.Tensor") -> tuple["np.ndarray", "np.ndarray"]:
        x = eeg.detach().cpu().numpy()  # [T+1, C]
        start = int(args.burn_in_frac * x.shape[0])
        x = x[start:]
        x = x - x.mean(axis=0, keepdims=True)
        freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / fs)
        power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(axis=1)
        return freqs, power

    def aperiodic_slope(freqs: "np.ndarray", power: "np.ndarray") -> float:
        lo, hi = slope_band
        mask = (freqs >= lo) & (freqs <= hi) & (power > 0)
        if mask.sum() < 3:
            return float("nan")
        slope, _ = np.polyfit(np.log10(freqs[mask]), np.log10(power[mask]), 1)
        return float(slope)

    def band_power(freqs: "np.ndarray", power: "np.ndarray", b: tuple) -> float:
        mask = (freqs >= b[0]) & (freqs <= b[1])
        return float(power[mask].sum())

    # Reference observable + spectrum.
    eeg_star = forward_eeg_raw(raw_star)
    g_star = observable(eeg_star)
    g_star_centered = g_star - g_star.mean()
    signal_std = float(torch.sqrt(torch.mean(g_star_centered * g_star_centered)))
    obs_dim = int(g_star.numel())
    noise_std = signal_std / float(args.snr)  # per-element iid observable noise
    l2_noise = noise_std * (obs_dim ** 0.5)
    freqs0, power0 = channel_avg_psd(eeg_star)
    slope0 = aperiodic_slope(freqs0, power0)
    gamma0 = band_power(freqs0, power0, gamma_band)

    # H_e - H_i contrast covector in raw coords (delta-method Jacobian).
    template = physical_template_vectors(n_regions)["global_H_e_minus_H_i"]
    c = raw_contrast_from_physical_template(
        raw_star.reshape(n_regions, -1).detach().cpu().numpy(), template
    ).astype(np.float64)  # [R*N_PARAMS]

    # CSD Fisher information at the operating point, then the confound direction
    # d_confound proportional to (F + rcond*lambda_max I)^-1 c.
    print(f"[proxy] building CSD FIM at n_steps={args.n_steps} (this is the slow step)...")
    F = compute_theta_fim_at_raw(
        model=model,
        sample=sample,
        theta_raw=raw_star,
        observable="csd",
        n_steps=int(args.n_steps),
        band=band,
        fs=fs,
        vectorize=True,
    ).detach().cpu().numpy().astype(np.float64)
    F = 0.5 * (F + F.T)
    evals = np.linalg.eigvalsh(F)
    lam_max = float(evals[-1])
    lam_reg = float(args.rcond) * lam_max
    d_conf = np.linalg.solve(F + lam_reg * np.eye(F.shape[0]), c)
    d_conf /= np.linalg.norm(d_conf)

    # Naive physical (+1 H_e, -1 H_i) move, mapped to a raw-space direction.
    eps = 1e-2
    params_eps = params_star_c.clone()
    params_eps[:, _P_H_E] = params_eps[:, _P_H_E] + eps
    params_eps[:, _P_H_I] = params_eps[:, _P_H_I] - eps
    d_naive = (
        theta_raw_from_physical(params_eps).reshape(-1) - raw_star
    ).detach().cpu().numpy().astype(np.float64)
    d_naive /= np.linalg.norm(d_naive)

    # Orient both so increasing s increases the contrast phi.
    if float(c @ d_conf) < 0:
        d_conf = -d_conf
    if float(c @ d_naive) < 0:
        d_naive = -d_naive

    # FIM directional sensitivity per unit raw norm (ties the figure to the
    # certificate: confound should be orders of magnitude flatter than naive).
    sens_conf = float(np.sqrt(max(d_conf @ F @ d_conf, 0.0)))
    sens_naive = float(np.sqrt(max(d_naive @ F @ d_naive, 0.0)))

    def measure(raw_vec: "torch.Tensor") -> dict:
        eeg = forward_eeg_raw(raw_vec)
        g = observable(eeg)
        dg = g - g_star
        rms_dg = float(torch.sqrt(torch.mean(dg * dg)))
        params_c = constrain_params(raw_vec.reshape(n_regions, -1))
        he = float(params_c[:, _P_H_E].mean())
        hi = float(params_c[:, _P_H_I].mean())
        freqs, power = channel_avg_psd(eeg)
        l2_dg = float(torch.linalg.norm(dg))
        return {
            "H_e": he,
            "H_i": hi,
            "d_phi": (he - hi) - phi_star,
            "EI_amplitude_ratio": he / hi,
            "rms_delta_g": rms_dg,
            "l2_delta_g": l2_dg,
            # Per-element visibility: is the offset in each observable coefficient
            # below its own noise std? (<1 => no single channel-pair/freq sees it)
            "rms_over_sigma_elem": rms_dg / noise_std,
            "below_per_element_noise": bool(rms_dg < noise_std),
            # Joint matched-filter detectability under isotropic noise: the
            # non-centrality of the optimal likelihood-ratio test = ||dg||/sigma.
            # THIS is the honest full-likelihood detectability (>~a few => visible).
            "matched_filter_noncentrality": l2_dg / noise_std,
            "aperiodic_slope": aperiodic_slope(freqs, power),
            "gamma_power": band_power(freqs, power, gamma_band),
            "_freqs": freqs,
            "_power": power,
        }

    directions = {
        "confound": (d_conf, sens_conf),
        "naive": (d_naive, sens_naive),
    }
    rows: list[dict[str, object]] = []
    psd_store: dict[tuple, tuple] = {}
    n_pts = int(args.n_alpha)
    for name, (d, _sens) in directions.items():
        cd = float(c @ d)  # linear d(phi)/ds; used only to set the s-range
        s_scale = (args.target_dphi / cd) if abs(cd) > 1e-12 else 1.0
        svals = np.linspace(-1.2 * s_scale, 1.2 * s_scale, n_pts)
        for s in svals:
            raw_vec = raw_star + torch.tensor(s * d, dtype=torch.float32)
            m = measure(raw_vec)
            freqs = m.pop("_freqs")
            power = m.pop("_power")
            m["direction"] = name
            m["s"] = float(s)
            m["delta_slope"] = float(m["aperiodic_slope"] - slope0)
            rows.append(m)
            psd_store[(name, float(s))] = (freqs, power)

    def _dir_rows(name: str) -> list[dict]:
        return [r for r in rows if r["direction"] == name]

    # Per-element gate (NOT a full-likelihood invisibility claim): largest
    # |d_phi| with per-element RMS(dg) < sigma_elem.
    conf_below = [r for r in _dir_rows("confound") if r["below_per_element_noise"]]
    max_conf_below = (
        max(conf_below, key=lambda r: abs(r["d_phi"])) if conf_below else None
    )

    # Honest scale-free headline: nonlinear observable footprint (matched-filter
    # non-centrality) per unit d_phi, confound vs naive.
    def _footprint_per_mV(name: str) -> float:
        vals = [
            r["matched_filter_noncentrality"] / abs(r["d_phi"])
            for r in _dir_rows(name)
            if abs(r["d_phi"]) > 1e-6
        ]
        return float(np.median(vals)) if vals else float("nan")

    footprint_conf = _footprint_per_mV("confound")
    footprint_naive = _footprint_per_mV("naive")

    # Confounder recruitment at the confound extremum: which physical params move.
    ext = max(_dir_rows("confound"), key=lambda r: abs(r["s"]))
    raw_ext = raw_star + torch.tensor(ext["s"] * d_conf, dtype=torch.float32)
    dparams = (
        constrain_params(raw_ext.reshape(n_regions, -1)) - params_star_c
    ).detach().cpu().numpy()
    confounder_moves = {
        PARAM_NAMES[i]: float(np.abs(dparams[:, i]).mean())
        for i in range(dparams.shape[1])
    }

    summary = {
        "config": str(args.config),
        "sample_index": int(args.sample_index),
        "seed": int(args.seed),
        "n_regions": n_regions,
        "n_channels": n_channels,
        "lead_field_provider": str(args.lead_field_provider),
        "lead_field_reference": str(args.lead_field_reference),
        "lead_field_scale": str(args.lead_field_scale),
        "lead_field_metadata": lead_field_metadata,
        "n_steps": int(args.n_steps),
        "fs_hz": fs,
        "band_hz": list(band),
        "slope_band_hz": list(slope_band),
        "gamma_band_hz": list(gamma_band),
        "snr": float(args.snr),
        "rcond": float(args.rcond),
        "observable_dim": obs_dim,
        "signal_std": signal_std,
        "noise_std_per_element": noise_std,
        "l2_noise": l2_noise,
        "fim_lambda_max": lam_max,
        "H_e_star": he_star,
        "H_i_star": hi_star,
        "phi_star_H_e_minus_H_i": phi_star,
        "EI_ratio_star": float(he_star / hi_star),
        "reference_slope": slope0,
        "reference_gamma_power": gamma0,
        "fim_sensitivity_confound": sens_conf,
        "fim_sensitivity_naive": sens_naive,
        "fim_sensitivity_ratio_naive_over_confound": (
            sens_naive / sens_conf if sens_conf > 0 else float("inf")
        ),
        "max_confound_below_per_element_noise": max_conf_below,
        "matched_filter_footprint_per_mV_confound": footprint_conf,
        "matched_filter_footprint_per_mV_naive": footprint_naive,
        "footprint_ratio_naive_over_confound": (
            footprint_naive / footprint_conf if footprint_conf > 0 else float("inf")
        ),
        "confounder_moves_mean_abs_at_extremum": confounder_moves,
        "claim_scope": (
            "DEFENSIBLE: relative footprint (confound << naive per unit E/I change) "
            "and 1/f-slope invariance along the confound. NOT DEFENSIBLE from this "
            "artifact: absolute 'invisible to the full CSD likelihood at SNR X' -- "
            "the joint matched-filter non-centrality is O(10s of sigma), and the "
            "absolute noise anchor is an open item (PROJECT_STATUS_FINDINGS section 6)."
        ),
        "scope_caveats": [
            (
                f"synthetic config={args.config}, R={n_regions}, "
                f"C={n_channels}, lead_field_provider={args.lead_field_provider}"
            ),
            "single anatomy; not real EEG; local linear confound direction (no "
            "Gauss-Newton reprojection) so large-|d_phi| drift is expected",
            "per-element noise gate is NOT full-likelihood invisibility (off by "
            "sqrt(obs_dim)); report matched_filter_noncentrality for detectability",
        ],
        "rows": rows,
    }
    (args.output_dir / "proxy_mechanism_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )

    import csv

    csv_path = args.output_dir / "proxy_mechanism_rows.csv"
    field_order = [
        "direction", "s", "d_phi", "H_e", "H_i", "EI_amplitude_ratio",
        "rms_delta_g", "l2_delta_g", "rms_over_sigma_elem",
        "matched_filter_noncentrality", "below_per_element_noise",
        "aperiodic_slope", "delta_slope", "gamma_power",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_order)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in field_order})

    # ---- Figure ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    conf_rows = sorted(_dir_rows("confound"), key=lambda r: r["s"])
    naive_rows = sorted(_dir_rows("naive"), key=lambda r: r["s"])
    conf_s = [r["s"] for r in conf_rows]
    naive_s = [r["s"] for r in naive_rows]
    s_conf_lo, s_conf_hi = conf_s[0], conf_s[-1]
    s_naive_hi = naive_s[-1]

    # Panel A: spectra — reference vs confound extremes (should overlap) vs naive.
    axA = axes[0]
    fr, pw = psd_store[("confound", s_conf_hi)]
    m = (fr >= band[0]) & (fr <= band[1]) & (pw > 0)
    axA.loglog(freqs0[(freqs0 >= band[0]) & (freqs0 <= band[1]) & (power0 > 0)],
               power0[(freqs0 >= band[0]) & (freqs0 <= band[1]) & (power0 > 0)],
               color="black", lw=2.4, label="reference", alpha=0.9)
    for s_val, color, ls, lab in [
        (s_conf_hi, "tab:green", "-", "confound +"),
        (s_conf_lo, "tab:green", "--", "confound -"),
        (s_naive_hi, "tab:red", "-", "naive +"),
    ]:
        fr, pw = psd_store[("confound" if "confound" in lab else "naive", s_val)]
        mm = (fr >= band[0]) & (fr <= band[1]) & (pw > 0)
        axA.loglog(fr[mm], pw[mm], color=color, ls=ls, lw=1.6, label=lab, alpha=0.85)
    axA.set_xlabel("Frequency (Hz)")
    axA.set_ylabel("Channel-averaged power")
    axA.set_title("Spectra: confound overlaps ref, naive departs")
    axA.legend(fontsize=8)
    axA.grid(True, which="both", alpha=0.2)

    # Panel B: joint matched-filter detectability vs measured d(H_e-H_i).
    axB = axes[1]
    for name, color in [("confound", "tab:green"), ("naive", "tab:red")]:
        rr = sorted(_dir_rows(name), key=lambda r: r["d_phi"])
        axB.semilogy([r["d_phi"] for r in rr],
                     [max(r["matched_filter_noncentrality"], 1e-3) for r in rr],
                     "o-", color=color, label=name, lw=1.7, ms=4)
    axB.axhline(1.0, color="gray", ls="--", label="detection floor (1 sigma)")
    axB.set_xlabel("measured d(H_e - H_i) (mV)")
    axB.set_ylabel("matched-filter non-centrality  ||dg||/sigma")
    _fp_ratio = footprint_naive / max(footprint_conf, 1e-9)
    axB.set_title(f"Observable footprint (confound ~{_fp_ratio:.0f}x smaller)")
    axB.legend(fontsize=8)
    axB.grid(True, which="both", alpha=0.2)

    # Panel C: 1/f slope vs measured d(H_e-H_i).
    axC = axes[2]
    for name, color in [("confound", "tab:green"), ("naive", "tab:red")]:
        rr = sorted(_dir_rows(name), key=lambda r: r["d_phi"])
        axC.plot([r["d_phi"] for r in rr], [r["aperiodic_slope"] for r in rr],
                 "o-", color=color, label=name, lw=1.7, ms=4)
    axC.axhline(slope0, color="black", ls=":", alpha=0.6, label="reference slope")
    axC.set_xlabel("measured d(H_e - H_i) (mV)")
    axC.set_ylabel("Aperiodic 1/f slope (proxy)")
    axC.set_title("Proxy readout of the E/I move")
    axC.legend(fontsize=8)
    axC.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(args.output_dir / "proxy_vs_mechanism.png", dpi=150)
    plt.close(fig)

    # ---- Console summary ----
    print("=" * 74)
    print("PROXY-vs-MECHANISM empirical demonstration (confound vs naive move)")
    print("=" * 74)
    print(
        f"config={args.config.name} sample={args.sample_index} R={n_regions} "
        f"C={n_channels} n_steps={args.n_steps} fs={fs:g}Hz band={band} SNR={args.snr:g}"
    )
    print(
        f"reference: H_e={he_star:.3f} H_i={hi_star:.3f} phi=H_e-H_i={phi_star:.3f} "
        f"E/I ratio={he_star / hi_star:.4f} slope={slope0:.4f}"
    )
    print(
        f"obs dim={obs_dim} signal_std={signal_std:.3e} "
        f"noise_std(SNR={args.snr:g})={noise_std:.3e} lambda_max(F)={lam_max:.3e}"
    )
    print(
        f"FIM sensitivity per unit raw norm: confound={sens_conf:.3e} "
        f"naive={sens_naive:.3e} (naive/confound={sens_naive / max(sens_conf, 1e-30):.1f}x)"
    )
    print(
        f"nonlinear footprint per mV of E/I: confound={footprint_conf:.2f} sigma "
        f"naive={footprint_naive:.2f} sigma (naive/confound="
        f"{footprint_naive / max(footprint_conf, 1e-30):.1f}x)"
    )
    print("-" * 74)
    hdr = (f"{'dir':>9} {'d_phi':>7} {'H_e':>6} {'H_i':>6} "
           f"{'||dg||/sig':>11} {'perElem':>7} {'slope':>8}")
    print(hdr)
    for name in ("confound", "naive"):
        for r in sorted(_dir_rows(name), key=lambda r: r["s"]):
            print(
                f"{name:>9} {r['d_phi']:>7.3f} {r['H_e']:>6.3f} {r['H_i']:>6.3f} "
                f"{r['matched_filter_noncentrality']:>11.2f} "
                f"{r['rms_over_sigma_elem']:>7.3f} {r['aperiodic_slope']:>8.4f}"
            )
    print("-" * 74)
    if max_conf_below is not None:
        mb = max_conf_below
        print(
            f"CONFOUND max PER-ELEMENT-invisible E/I move: d(H_e-H_i)="
            f"{mb['d_phi']:+.3f} mV (H_e={mb['H_e']:.3f} H_i={mb['H_i']:.3f}) "
            f"slope change={mb['delta_slope']:+.4f}  [joint ||dg||/sig="
            f"{mb['matched_filter_noncentrality']:.1f} -> NOT full-likelihood invisible]"
        )
    else:
        print("CONFOUND: no point stayed below the per-element noise (see rows).")
    top_conf = sorted(confounder_moves.items(), key=lambda kv: -kv[1])[:5]
    print("Confounders recruited (mean |dparam| at confound extremum): "
          + ", ".join(f"{k}={v:.3f}" for k, v in top_conf))
    print("CLAIM: relative footprint + 1/f-slope invariance are the defensible "
          "results; absolute invisibility is NOT claimed (noise anchor open).")
    print(f"artifacts -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
