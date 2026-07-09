"""Global sensitivity analysis for CMC simulator parameters (Stage 4).

Implements one-at-a-time (OAT) sensitivity over the parameter groups listed in
cmc_inverse_coder_prompt.md:301-310. Each parameter is varied by ±delta_frac
around a base value drawn from its config range; the resulting EEG observables
are measured and a normalised effect size is reported.

Observables (per cmc_inverse_coder_prompt.md:312):
  - rms:               time-domain root-mean-square amplitude
  - bp_delta/theta/alpha/beta/gamma:  band power, mean across channels
  - csd_alpha_norm:    Frobenius norm of cross-spectral-density at 10 Hz
  - chan_cov_norm:     Frobenius norm of inter-channel covariance
  - plv_mean:          mean pairwise phase-locking value (Hilbert-based)

Output (per parameter × observable): mean |Δobs / (obs_base + eps)| over
n_samples random base draws — a unit-free sensitivity index.

This is deliberately simpler than Sobol or Morris-trajectory sensitivity:
it gates the inverse-training stage (rule 6/7 in the coder prompt) without
requiring an external dependency such as SALib.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.training.simulate import SimulationConfig, simulate_one

# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------

# (low_hz, high_hz) per band — standard EEG bands
_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}


def _bandpower(eeg: NDArray[np.float64], sfreq: float, low: float, high: float) -> float:
    """Mean band power across channels via Welch-like rectangular FFT integration."""
    T = eeg.shape[0]
    if T < 4:
        return 0.0
    # Detrend per channel
    x = eeg - eeg.mean(axis=0, keepdims=True)
    fft = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    psd = (np.abs(fft) ** 2) / (sfreq * T)  # [F, C]
    band = (freqs >= low) & (freqs < high)
    if not band.any():
        return 0.0
    return float(psd[band].mean())


def _csd_norm_at_freq(eeg: NDArray[np.float64], sfreq: float, target_hz: float) -> float:
    """Frobenius norm of the cross-spectral density matrix at the FFT bin nearest target_hz."""
    T, C = eeg.shape
    if T < 4 or C < 2:
        return 0.0
    x = eeg - eeg.mean(axis=0, keepdims=True)
    fft = np.fft.rfft(x, axis=0)  # [F, C]
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    k = int(np.argmin(np.abs(freqs - target_hz)))
    spec = fft[k][:, None]  # [C, 1]
    csd = spec @ spec.conj().T  # [C, C] complex
    return float(np.linalg.norm(csd))


def _channel_cov_norm(eeg: NDArray[np.float64]) -> float:
    """Frobenius norm of channel-by-channel covariance."""
    if eeg.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.cov(eeg.T)))


def _plv_mean(eeg: NDArray[np.float64]) -> float:
    """Mean pairwise phase-locking value across channels (Hilbert-derived).

    PLV(i, j) = | mean_t exp(i*(phi_i(t) - phi_j(t))) |
    """
    T, C = eeg.shape
    if T < 8 or C < 2:
        return 0.0
    # Analytic signal via FFT (avoids scipy.signal.hilbert dependency at runtime)
    x = eeg - eeg.mean(axis=0, keepdims=True)
    Xf = np.fft.fft(x, axis=0)
    h = np.zeros(T)
    if T % 2 == 0:
        h[0] = 1.0
        h[T // 2] = 1.0
        h[1 : T // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (T + 1) // 2] = 2.0
    analytic = np.fft.ifft(Xf * h[:, None], axis=0)
    phases = np.angle(analytic)  # [T, C]
    plv_total = 0.0
    n_pairs = 0
    for i in range(C):
        for j in range(i + 1, C):
            d = phases[:, i] - phases[:, j]
            plv = float(np.abs(np.mean(np.exp(1j * d))))
            plv_total += plv
            n_pairs += 1
    return plv_total / max(n_pairs, 1)


def compute_observables(
    eeg: NDArray[np.float64],
    sfreq: float,
    bands: Iterable[str] | None = None,
) -> dict[str, float]:
    """Compute the full observable dictionary from an EEG segment.

    Args:
        eeg:    [T, C] float64 array
        sfreq:  sampling frequency in Hz (e.g. 1000.0 for dt=1ms)
        bands:  subset of {"delta","theta","alpha","beta","gamma"} or None for all

    Returns:
        dict[name -> float]
    """
    if bands is None:
        bands_list = list(_BANDS.keys())
    else:
        bands_list = list(bands)

    obs: dict[str, float] = {
        "rms": float(np.sqrt(np.mean(eeg**2))),
        "chan_cov_norm": _channel_cov_norm(eeg),
        "csd_alpha_norm": _csd_norm_at_freq(eeg, sfreq, target_hz=10.0),
        "plv_mean": _plv_mean(eeg),
    }
    for b in bands_list:
        if b not in _BANDS:
            raise ValueError(f"unknown band {b!r}; expected one of {list(_BANDS)}")
        low, high = _BANDS[b]
        obs[f"bp_{b}"] = _bandpower(eeg, sfreq, low, high)
    return obs


# ---------------------------------------------------------------------------
# Parameter knobs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParameterKnob:
    """A single perturbable simulation parameter.

    Attributes:
        name:   short identifier used in reports.
        group:  one of {"time_constant", "gain", "coupling", "velocity", "noise"}.
        base:   reference value used as the centre of perturbation.
        apply:  callable(cfg, value) -> SimulationConfig (returns a modified copy).
    """

    name: str
    group: str
    base: float
    apply: Callable[[SimulationConfig, float], SimulationConfig]


def _set_tau_e(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, tau_e_range=(v, v))


def _set_tau_i(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, tau_i_range=(v, v))


def _set_H_e(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, H_e_range=(v, v))


def _set_H_i(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, H_i_range=(v, v))


def _set_g_ff(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, g_ff_range=(v, v))


def _set_g_fb(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, g_fb_range=(v, v))


def _set_v_cond(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, v_cond=v)


def _set_noise(cfg: SimulationConfig, v: float) -> SimulationConfig:
    return replace(cfg, noise_std=max(v, 0.0))


def default_knobs(cfg: SimulationConfig) -> list[ParameterKnob]:
    """Return the standard parameter-knob set spanning the spec's groups.

    Uses the midpoint of each range in `cfg` as the base value. Laminar-specific
    gains (superficial/deep/granular) are not exposed here because they would
    require simulator-internal changes; they are treated as Class-C-by-default
    and remain fixed in v0.2.
    """

    def mid(rng: tuple[float, float]) -> float:
        return 0.5 * (rng[0] + rng[1])

    return [
        ParameterKnob("tau_e", "time_constant", mid(cfg.tau_e_range), _set_tau_e),
        ParameterKnob("tau_i", "time_constant", mid(cfg.tau_i_range), _set_tau_i),
        ParameterKnob("H_e", "gain", mid(cfg.H_e_range), _set_H_e),
        ParameterKnob("H_i", "gain", mid(cfg.H_i_range), _set_H_i),
        ParameterKnob("g_ff", "coupling", mid(cfg.g_ff_range), _set_g_ff),
        ParameterKnob("g_fb", "coupling", mid(cfg.g_fb_range), _set_g_fb),
        ParameterKnob("v_cond", "velocity", cfg.v_cond, _set_v_cond),
        ParameterKnob("noise_std", "noise", max(cfg.noise_std, 1e-6), _set_noise),
    ]


# ---------------------------------------------------------------------------
# OAT sensitivity
# ---------------------------------------------------------------------------


@dataclass
class SensitivityRecord:
    """Sensitivity of one observable to one parameter."""

    parameter: str
    group: str
    observable: str
    effect: float  # mean |Δobs / (|obs_base| + eps) / Δparam_norm|
    n_samples: int
    parameter_class: str = "C"  # filled in by classify()


@dataclass
class SensitivityReport:
    """Aggregated sensitivity analysis result."""

    config: SimulationConfig
    delta_frac: float
    n_samples: int
    sfreq: float
    records: list[SensitivityRecord] = field(default_factory=list)

    def by_parameter(self) -> dict[str, list[SensitivityRecord]]:
        out: dict[str, list[SensitivityRecord]] = {}
        for r in self.records:
            out.setdefault(r.parameter, []).append(r)
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "delta_frac": self.delta_frac,
            "n_samples": self.n_samples,
            "sfreq": self.sfreq,
            "records": [
                {
                    "parameter": r.parameter,
                    "group": r.group,
                    "observable": r.observable,
                    "effect": r.effect,
                    "n_samples": r.n_samples,
                    "class": r.parameter_class,
                }
                for r in self.records
            ],
        }


def _simulate_eeg(cfg: SimulationConfig, rng: np.random.Generator) -> NDArray[np.float64]:
    sample = simulate_one(cfg, rng)
    return sample.eeg.numpy().astype(np.float64)


def run_oat_sensitivity(
    base_cfg: SimulationConfig,
    knobs: list[ParameterKnob] | None = None,
    n_samples: int = 4,
    delta_frac: float = 0.25,
    seed: int = 0,
) -> SensitivityReport:
    """Run one-at-a-time sensitivity over `knobs`.

    For each parameter k and sample s:
        eeg_minus = simulate(cfg with k = base_k * (1 - delta_frac))
        eeg_plus  = simulate(cfg with k = base_k * (1 + delta_frac))
        obs_minus = compute_observables(eeg_minus)
        obs_plus  = compute_observables(eeg_plus)
        for each observable o:
            effect_s_o = |obs_plus[o] - obs_minus[o]| / (|obs_base[o]| + eps)
                       / (2 * delta_frac)
    Final effect for (k, o) is the mean of effect_s_o over s.

    Args:
        base_cfg:    simulation config to perturb around.
        knobs:       parameter knobs; defaults to default_knobs(base_cfg).
        n_samples:   number of base random draws (each uses a different rng seed).
        delta_frac:  relative perturbation (e.g. 0.25 = ±25%).
        seed:        rng seed for reproducibility.

    Returns:
        SensitivityReport
    """
    if delta_frac <= 0:
        raise ValueError(f"delta_frac must be > 0, got {delta_frac!r}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples!r}")

    knobs_list = knobs if knobs is not None else default_knobs(base_cfg)

    sfreq = 1000.0 / base_cfg.dt  # dt in ms -> Hz
    eps = 1e-12
    report = SensitivityReport(
        config=base_cfg,
        delta_frac=delta_frac,
        n_samples=n_samples,
        sfreq=sfreq,
    )

    # Aggregate effect[parameter][observable] -> list[float]
    accum: dict[tuple[str, str], list[float]] = {}
    group_of: dict[str, str] = {k.name: k.group for k in knobs_list}

    for s in range(n_samples):
        # Each sample uses an independent rng seed so the geometry / SC differ
        sample_seed = seed + 1000 * s

        rng_base = np.random.default_rng(sample_seed)
        eeg_base = _simulate_eeg(base_cfg, rng_base)
        obs_base = compute_observables(eeg_base, sfreq)

        for knob in knobs_list:
            cfg_minus = knob.apply(base_cfg, max(knob.base * (1.0 - delta_frac), 1e-6))
            cfg_plus = knob.apply(base_cfg, knob.base * (1.0 + delta_frac))

            rng_minus = np.random.default_rng(sample_seed + 1)
            rng_plus = np.random.default_rng(sample_seed + 2)
            obs_minus = compute_observables(_simulate_eeg(cfg_minus, rng_minus), sfreq)
            obs_plus = compute_observables(_simulate_eeg(cfg_plus, rng_plus), sfreq)

            for obs_name, base_v in obs_base.items():
                effect = abs(obs_plus[obs_name] - obs_minus[obs_name]) / (
                    (abs(base_v) + eps) * 2.0 * delta_frac
                )
                accum.setdefault((knob.name, obs_name), []).append(float(effect))

    for (param, obs), vals in accum.items():
        report.records.append(
            SensitivityRecord(
                parameter=param,
                group=group_of[param],
                observable=obs,
                effect=float(np.mean(vals)),
                n_samples=len(vals),
            )
        )
    classify(report)
    return report


def classify(
    report: SensitivityReport,
    a_threshold: float = 0.5,
    b_threshold: float = 0.1,
) -> SensitivityReport:
    """Assign A/B/C classes per parameter using its strongest observable effect.

    Per cmc_inverse_coder_prompt.md:323-329:
      A: identifiable and suitable for inference   (max effect >= a_threshold)
      B: weakly identifiable, infer with prior     (b_threshold <= max < a_threshold)
      C: not identifiable, fix or tie              (max < b_threshold)
    """
    by_param = report.by_parameter()
    for param, recs in by_param.items():
        max_eff = max(r.effect for r in recs)
        if max_eff >= a_threshold:
            cls = "A"
        elif max_eff >= b_threshold:
            cls = "B"
        else:
            cls = "C"
        for r in recs:
            r.parameter_class = cls
    return report
