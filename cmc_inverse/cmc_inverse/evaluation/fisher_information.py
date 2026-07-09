"""Fisher Information Matrix analysis for CMC inverse model identifiability.

Computes the Fisher Information Matrix (FIM) for the EEG observable with
respect to a chosen parameter block — typically the FF/FB connectivity matrices
(g_ff_vec, g_fb_vec) or the CMC parameter vector (theta).

The FIM quantifies how much information the observable carries about the
parameters:
    FIM = J^T J,   where J = d(observable) / d(parameters)

Large FIM eigenvalues correspond to well-identified directions in parameter
space. Near-zero eigenvalues correspond to directions that are invisible to
the observable — the identifiability null space.

Choice of observable
--------------------
The plan's central scientific claim is that *spectral phase* information
improves the identifiability of laminar FF/FB connectivity. To test this, we
provide three observable modes:

    "time":      raw EEG time series, flattened [T*C]
    "magnitude": FFT magnitude only, flattened [F*C]  — phase-blind
    "complex":   FFT real + imag parts, flattened [2*F*C]  — phase-sensitive
    "csd":       cross-spectral-density real + imag, [2*F*C*(C+1)/2]
                 — captures cross-regional phase relationships

The "complex" and "csd" observables are the ones relevant to Direction 1's
claim. "magnitude" alone is phase-blind and will systematically underestimate
identifiability of phase-encoded parameters like FF/FB asymmetries.

By comparing FIM rank and condition number between "time"/"magnitude" and
"complex"/"csd" observables, the script directly tests whether spectral phase
adds identifiable information beyond what amplitude alone provides.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Literal, TypeAlias

import torch
import torch.nn.functional as F
from torch import Tensor

from cmc_inverse.cmc.node_torch import constrain_params
from cmc_inverse.eeg.observation_torch import EEGForwardModelTorch
from cmc_inverse.training.simulate import SimulationSample

__all__ = [
    "DEFAULT_EEG_BANDS",
    "compute_fim",
    "identifiability_spectrum",
    "marginal_crlb",
    "fim_sweep",
    "observable_signal_std",
    "ObservableMode",
    "BandSpec",
]

ObservableMode = Literal["time", "magnitude", "complex", "csd"]
BandSpec: TypeAlias = tuple[str, tuple[float, float] | None]

DEFAULT_EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}


# ---------------------------------------------------------------------------
# Observable construction
# ---------------------------------------------------------------------------


def _band_mask(n_time: int, fs: float, band: tuple[float, float], device: torch.device) -> Tensor:
    """Return an rFFT-bin mask for a frequency band in Hz."""
    if band[0] < 0.0 or band[1] <= band[0]:
        raise ValueError(f"invalid band {band!r}; expected 0 <= low < high")
    freqs = torch.fft.rfftfreq(n_time, d=1.0 / fs, device=device)
    return (freqs >= band[0]) & (freqs < band[1])


def _eeg_to_observable(
    eeg: Tensor,
    mode: ObservableMode,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
) -> Tensor:
    """Map an EEG time series [T, C] to a flat real-valued observable vector.

    Args:
        eeg:  [T, C] real-valued time-domain EEG (single sample).
        mode: ObservableMode literal.
        band: Optional (low_hz, high_hz) frequency window. This masks the
            observable side only; the differentiated parameter block remains
            the global single-matrix FF/FB coupling unless `wrt` says otherwise.
        fs: Sampling frequency in Hz, required when band is provided.

    Returns:
        observable: [obs_dim] real-valued flat tensor.
    """
    Y = torch.fft.rfft(eeg, dim=0)  # [F, C] complex
    if band is not None:
        if fs is None:
            raise ValueError("fs must be provided when band is given")
        mask = _band_mask(eeg.shape[0], fs=fs, band=band, device=eeg.device)
        if not mask.any():
            if mode == "time":
                return eeg.reshape(-1) * 0.0
            return (eeg.sum() * 0.0).reshape(1)
        if mode == "time":
            y_band = torch.zeros_like(Y)
            y_band[mask, :] = Y[mask, :]
            return torch.fft.irfft(y_band, n=eeg.shape[0], dim=0).reshape(-1)
        Y = Y[mask, :]

    if mode == "time":
        return eeg.reshape(-1)

    if mode == "magnitude":
        return Y.abs().reshape(-1)

    if mode == "complex":
        # Stack real and imag parts → carries full phase information.
        return torch.cat([Y.real.reshape(-1), Y.imag.reshape(-1)], dim=0)

    if mode == "csd":
        # Cross-spectral density between channel pairs at each frequency.
        # CSD[f, c1, c2] = Y[f, c1] * conj(Y[f, c2])
        # We keep the upper triangle (including diagonal) since CSD is Hermitian.
        _, C = Y.shape
        csd = Y.unsqueeze(2) * Y.unsqueeze(1).conj()  # [F, C, C]
        # Upper-triangle indices including diagonal
        iu = torch.triu_indices(C, C, offset=0, device=Y.device)
        csd_flat = csd[:, iu[0], iu[1]]  # [F, n_pairs] complex
        return torch.cat([csd_flat.real.reshape(-1), csd_flat.imag.reshape(-1)], dim=0)

    raise ValueError(f"unknown observable mode: {mode!r}")


def observable_signal_std(
    eeg: Tensor,
    *,
    observable: ObservableMode,
    band: tuple[float, float] | None,
    fs: float,
) -> float:
    """Return RMS-centered standard deviation of the exact FIM observable vector."""

    obs = _eeg_to_observable(eeg, observable, band=band, fs=fs)
    centered = obs - obs.mean()
    value = torch.sqrt(torch.mean(centered * centered))
    out = float(value.detach().cpu())
    if (not bool(torch.isfinite(value))) or out <= 0.0:
        raise ValueError("observable signal standard deviation must be positive")
    return out


# ---------------------------------------------------------------------------
# v_cond differentiation helper
# ---------------------------------------------------------------------------


@contextmanager
def _temporarily_swap_v_cond(simulator: object, v_eff: Tensor) -> Iterator[None]:
    """Replace simulator.v_cond (an nn.Parameter) with a non-leaf tensor.

    DelayedCMCSimulator.forward reads `self.v_cond` and uses it inside
    compute_tau(); for autograd to flow into a leaf η we have to substitute
    a tensor that depends on η for the duration of the forward call. We delete
    the Parameter entry and set a plain attribute, then restore on exit.
    """
    original = simulator.v_cond
    params_dict = getattr(simulator, "_parameters", None)
    if params_dict is not None and "v_cond" in params_dict:
        del params_dict["v_cond"]
    object.__setattr__(simulator, "v_cond", v_eff)
    try:
        yield
    finally:
        object.__delattr__(simulator, "v_cond")
        if params_dict is not None:
            params_dict["v_cond"] = original
        else:
            object.__setattr__(simulator, "v_cond", original)


# ---------------------------------------------------------------------------
# Core FIM computation
# ---------------------------------------------------------------------------


def _run_eeg_forward(
    g_ff_complete: Tensor,
    g_fb_complete: Tensor,
    x0: Tensor,
    params: Tensor,
    simulator: object,
    forward_model: EEGForwardModelTorch,
    n_steps: int,
    distances: Tensor | None,
) -> Tensor:
    """Run the differentiable forward model end-to-end.

    Args:
        g_ff_complete, g_fb_complete: [R, R] — the *complete* effective coupling
            matrices. The caller is responsible for any SC masking or
            polysynaptic mixing; this helper does NOT re-multiply by SC.
        x0:        [R, 12] initial state for one sample.
        params:    [R, N_PARAMS] constrained CMC parameters for one sample.
        simulator: CMCSimulator or DelayedCMCSimulator.
        forward_model: EEGForwardModelTorch.
        n_steps:   simulation steps.
        distances: [R, R] tract lengths or None.

    Returns:
        eeg: [T+1, C] time-domain EEG.
    """
    g_ff_b = g_ff_complete.unsqueeze(0)  # [1, R, R]
    g_fb_b = g_fb_complete.unsqueeze(0)
    traj = simulator(
        x0.float().unsqueeze(0),  # [1, R, 12]
        params.float().unsqueeze(0),  # [1, R, N_PARAMS]
        g_ff_b.float(),
        g_fb_b.float(),
        n_steps=n_steps,
        distances=distances,
    )  # [1, T+1, R, 12]
    return forward_model.observe(traj).squeeze(0)  # [T+1, C]


def compute_fim(
    model: object,
    sample: SimulationSample,
    wrt: str = "g_ff_g_fb",
    observable: ObservableMode = "complex",
    n_steps: int | None = None,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
    vectorize: bool = False,
) -> Tensor:
    """Compute the Fisher Information Matrix at a sample's ground-truth parameters.

    FIM = J^T J where J is the Jacobian of the EEG observable with respect
    to the specified parameter block, evaluated at the sample's true parameters.

    Args:
        model:      InverseModel (used for simulator and forward_model).
        sample:     SimulationSample whose true parameters define the operating
                    point for the FIM.
        wrt:        Parameter block to differentiate with respect to:
                    "g_ff_g_fb"        — raw FF/FB vectors [2*R^2].
                    "theta"            — CMC parameter vector [R * N_PARAMS].
                    "v_cond"           — scalar log-conduction-velocity η = log v
                                         [1]. Requires model.use_delays=True.
                    "g_ff_g_fb_vcond"  — concatenation of "g_ff_g_fb" and the
                                         η = log v scalar [2*R^2 + 1]. The
                                         v_cond entry is index 2*R^2 (last).
                                         Use this with `marginal_crlb` to
                                         compute the Schur-complement CRLB on
                                         v_cond after marginalising the FF/FB
                                         nuisance.
                    # TODO: "per_target_vcond" — per-target-region log-v_cond,
                    # adds R extra parameters. Only worth adding if the scalar
                    # case shows residual identifiability and we want to ask
                    # which region drives it. Not on the critical path.
        observable: One of "time", "magnitude", "complex", "csd".
                    "complex" and "csd" are phase-sensitive — required to test
                    the plan's spectral-phase identifiability claim.
        n_steps:    Simulation steps (default: sample trajectory length - 1).
        band:       Optional frequency band in Hz. This creates a per-band FIM
                    by masking the observable; it does not introduce per-band
                    FF/FB parameters into the current time-domain CMC model.
        fs:         Sampling rate in Hz. Defaults to 1000 / simulator.dt.

    Returns:
        fim: [n_params, n_params] symmetric positive-semidefinite tensor.

    Notes on v_cond:
        The FIM is evaluated at the simulator's current `v_cond` value (set on
        `model.simulator.v_cond.data` before this call), parameterised as
        η = log(v_cond / v0). At η = 0, dv/dη = v0, so converting an η-space
        standard deviation back to mm/ms uses std_v ≈ v0 * std_eta.
    """
    from cmc_inverse.inverse.model import InverseModel  # avoid circular at module level

    assert isinstance(model, InverseModel), "model must be an InverseModel"
    simulator = model.simulator
    forward_model = model.forward_model

    R = int(sample.sc.shape[0])
    sc = sample.sc.float()
    if n_steps is None:
        n_steps = int(sample.trajectory.shape[0]) - 1
    if fs is None:
        fs = 1000.0 / float(getattr(simulator, "dt", 1.0))

    distances: Tensor | None = sample.distances if model.use_delays else None

    x0 = sample.trajectory[0].float()
    params = sample.params.float()

    needs_vcond = wrt in ("v_cond", "g_ff_g_fb_vcond")
    if needs_vcond:
        if not model.use_delays:
            raise ValueError(
                f"wrt={wrt!r} requires model.use_delays=True so that conduction "
                "velocity actually affects the EEG observable."
            )
        if not hasattr(simulator, "v_cond"):
            raise ValueError(
                f"wrt={wrt!r} requires a simulator with a v_cond attribute "
                "(e.g. DelayedCMCSimulator)."
            )

    if wrt == "g_ff_g_fb":
        # Parameterise in the raw unconstrained space the inverse model uses.
        # The simulator receives the *complete* coupling = softplus(raw) * SC,
        # matching the predictive loop's convention (no double-SC). For the
        # sample's true coupling, invert: raw = softplus_inv(g_true / SC).
        g_ff_true = sample.g_ff.float()
        g_fb_true = sample.g_fb.float()
        sc_eps = sc.clamp(min=1e-6)
        g_ff_raw = torch.log(torch.expm1((g_ff_true / sc_eps).clamp(min=1e-6)))
        g_fb_raw = torch.log(torch.expm1((g_fb_true / sc_eps).clamp(min=1e-6)))
        param_vec = (
            torch.cat([g_ff_raw.reshape(-1), g_fb_raw.reshape(-1)])
            .detach()
            .clone()
            .requires_grad_(True)
        )

        def _obs(gv: Tensor) -> Tensor:
            g_ff_complete = F.softplus(gv[: R * R]).reshape(R, R) * sc
            g_fb_complete = F.softplus(gv[R * R :]).reshape(R, R) * sc
            eeg = _run_eeg_forward(
                g_ff_complete,
                g_fb_complete,
                x0,
                params,
                simulator,
                forward_model,
                n_steps,
                distances,
            )
            return _eeg_to_observable(eeg, observable, band=band, fs=fs)

    elif wrt == "theta":
        # Pass through the sample's true coupling AS-IS (no re-multiplication
        # by SC). sample.g_ff and sample.g_fb already encode SC structure.
        g_ff_complete_fixed = sample.g_ff.float()
        g_fb_complete_fixed = sample.g_fb.float()

        # Invert constrain_params to recover the unconstrained CMC param vector.
        from cmc_inverse.cmc.node_torch import _PARAM_LOW, _PARAM_RANGE

        low = _PARAM_LOW.to(params.device)
        rng_p = _PARAM_RANGE.to(params.device)
        u = ((params - low) / rng_p).clamp(1e-4, 1 - 1e-4)
        theta_raw = torch.log(u / (1 - u)).reshape(-1)
        param_vec = theta_raw.detach().clone().requires_grad_(True)

        n_params_per_region = params.shape[-1]

        def _obs(tv: Tensor) -> Tensor:
            p_phys = constrain_params(tv.reshape(R, n_params_per_region))
            eeg = _run_eeg_forward(
                g_ff_complete_fixed,
                g_fb_complete_fixed,
                x0,
                p_phys,
                simulator,
                forward_model,
                n_steps,
                distances,
            )
            return _eeg_to_observable(eeg, observable, band=band, fs=fs)

    elif wrt == "v_cond":
        g_ff_complete_fixed = sample.g_ff.float()
        g_fb_complete_fixed = sample.g_fb.float()
        v0 = float(simulator.v_cond.detach().item())
        param_vec = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)

        def _obs(ev: Tensor) -> Tensor:
            v_eff = v0 * torch.exp(ev)
            with _temporarily_swap_v_cond(simulator, v_eff):
                eeg = _run_eeg_forward(
                    g_ff_complete_fixed,
                    g_fb_complete_fixed,
                    x0,
                    params,
                    simulator,
                    forward_model,
                    n_steps,
                    distances,
                )
            return _eeg_to_observable(eeg, observable, band=band, fs=fs)

    elif wrt == "g_ff_g_fb_vcond":
        v0 = float(simulator.v_cond.detach().item())
        g_ff_true = sample.g_ff.float()
        g_fb_true = sample.g_fb.float()
        sc_eps = sc.clamp(min=1e-6)
        g_ff_raw = torch.log(torch.expm1((g_ff_true / sc_eps).clamp(min=1e-6)))
        g_fb_raw = torch.log(torch.expm1((g_fb_true / sc_eps).clamp(min=1e-6)))
        param_vec = (
            torch.cat(
                [g_ff_raw.reshape(-1), g_fb_raw.reshape(-1), torch.zeros(1, dtype=g_ff_raw.dtype)]
            )
            .detach()
            .clone()
            .requires_grad_(True)
        )

        def _obs(gv: Tensor) -> Tensor:
            g_ff_complete = F.softplus(gv[: R * R]).reshape(R, R) * sc
            g_fb_complete = F.softplus(gv[R * R : 2 * R * R]).reshape(R, R) * sc
            v_eff = v0 * torch.exp(gv[2 * R * R])
            with _temporarily_swap_v_cond(simulator, v_eff):
                eeg = _run_eeg_forward(
                    g_ff_complete,
                    g_fb_complete,
                    x0,
                    params,
                    simulator,
                    forward_model,
                    n_steps,
                    distances,
                )
            return _eeg_to_observable(eeg, observable, band=band, fs=fs)

    else:
        raise ValueError(
            "wrt must be one of 'g_ff_g_fb', 'theta', 'v_cond', " f"'g_ff_g_fb_vcond'; got {wrt!r}"
        )

    J = torch.autograd.functional.jacobian(_obs, param_vec, strict=False, vectorize=vectorize)
    if J is None:
        raise RuntimeError("Jacobian computation returned None — check differentiability")

    if param_vec.dim() == 0:
        J_mat = J.reshape(-1, 1)
    else:
        J_mat = J.reshape(-1, param_vec.shape[0])
    fim = J_mat.T @ J_mat
    return fim.detach()


def _global_ff_fb_diag_maps(fim: Tensor, n_regions: int) -> dict[str, Tensor]:
    """Return FIM diagonal maps for global FF and FB matrix parameters.

    The current model's identifiable parameter block is a pair of global
    single-matrix couplings, `g_ff [R, R]` and `g_fb [R, R]`. Per-band FIMs
    therefore describe which global edges affect a frequency-windowed
    observable, not a separate per-band generative parameter.
    """
    n_edges = n_regions * n_regions
    diag = fim.diagonal()
    if diag.numel() != 2 * n_edges:
        raise ValueError(
            f"expected FIM for 2*R^2 global FF/FB parameters, got diag len={diag.numel()}"
        )
    return {
        "g_ff_diag_map": diag[:n_edges].reshape(n_regions, n_regions),
        "g_fb_diag_map": diag[n_edges:].reshape(n_regions, n_regions),
    }


# ---------------------------------------------------------------------------
# Eigenspectrum analysis
# ---------------------------------------------------------------------------


def identifiability_spectrum(fim: Tensor, threshold_frac: float = 1e-4) -> dict:
    """Eigenspectrum analysis of the Fisher Information Matrix.

    Args:
        fim:             [n, n] symmetric PSD matrix from compute_fim.
        threshold_frac:  Eigenvalues below threshold_frac * max_eigenvalue are
                         treated as zero for rank estimation.

    Returns:
        dict with keys:
            eigenvalues:     [n] sorted descending
            rank:            number of eigenvalues above the threshold
            condition_number: max / min_nonzero eigenvalue
            identified_frac: rank / n
            log_det:         log-determinant of the non-zero subspace
            total_info:      sum of eigenvalues (trace of FIM)
    """
    eigenvalues = torch.linalg.eigvalsh(fim).flip(0)
    n = eigenvalues.shape[0]
    max_eig = eigenvalues[0].clamp(min=1e-30)
    threshold = threshold_frac * max_eig
    nonzero = eigenvalues > threshold
    rank = int(nonzero.sum().item())
    min_nonzero = eigenvalues[nonzero].min() if rank > 0 else torch.tensor(1e-30)
    condition = float((max_eig / min_nonzero.clamp(min=1e-30)).item())
    log_det = float(eigenvalues[nonzero].log().sum().item()) if rank > 0 else float("-inf")
    total_info = float(eigenvalues.sum().item())

    return {
        "eigenvalues": eigenvalues,
        "rank": rank,
        "n_params": n,
        "condition_number": condition,
        "identified_frac": rank / max(n, 1),
        "log_det": log_det,
        "total_info": total_info,
    }


# ---------------------------------------------------------------------------
# Marginal CRLB (Schur complement)
# ---------------------------------------------------------------------------


def marginal_crlb(
    fim: Tensor,
    target_indices: list[int],
    rcond: float = 1e-8,
) -> dict:
    """Schur-complement CRLB for a parameter block, marginalising nuisance.

    Partitions the FIM into a target block (parameters of interest) and a
    nuisance block (everything else), then reports three identifiability
    diagnostics for the target parameters:

        direct_fii        - diagonal of F at target_indices (raw self-information,
                            ignores coupling to nuisance; an upper bound on the
                            information actually available about the targets).
        conditional_info  - effective information about the targets after the
                            nuisance block is profiled out. The raw
                            Schur-complement diagonal is used when it is finite
                            and positive; if the nuisance block is too singular
                            and the pseudoinverse Schur diagonal becomes
                            negative, the reported value falls back to the
                            CRLB-implied marginal precision from pinv(F_full).
        conditional_info_schur
                          - raw F_tt - F_tn @ pinv(F_nn) @ F_nt diagonal.
        crlb_var          - diagonal of pinv(F_full) restricted to target_indices.
                            This is the Cramer-Rao lower bound on the variance
                            of each target parameter; equals 1 / conditional_info
                            for a single target.

    Because the FF/FB FIM block is known to be highly sloppy, pinv is used
    everywhere with a relative tolerance of `rcond`.

    Args:
        fim:            [n, n] symmetric PSD FIM from compute_fim.
        target_indices: positions in [0, n) that index the parameters of interest.
        rcond:          relative tolerance for pinv; eigenvalues below
                        rcond * max(eig) are treated as zero.

    Returns:
        dict with diagnostics. All tensors detached.
    """
    n = fim.shape[0]
    target = list(target_indices)
    nuisance = [i for i in range(n) if i not in set(target)]
    t = torch.tensor(target, dtype=torch.long)
    nui = torch.tensor(nuisance, dtype=torch.long)

    F_tt = fim.index_select(0, t).index_select(1, t)
    F_full_inv = torch.linalg.pinv(fim, rtol=rcond)
    target_cov = F_full_inv.index_select(0, t).index_select(1, t)
    crlb_var = target_cov.diagonal()
    marginal_precision = torch.linalg.pinv(target_cov, rtol=rcond).diagonal()

    if nui.numel() == 0:
        # No nuisance — conditional info equals the direct block.
        conditional_info_schur_diag = F_tt.diagonal()
        nuisance_rank_deficit = 0
        condition_number_nuisance = float("nan")
        pseudoinverse_used = False
    else:
        F_nn = fim.index_select(0, nui).index_select(1, nui)
        F_tn = fim.index_select(0, t).index_select(1, nui)
        F_nt = F_tn.transpose(0, 1)
        F_nn_pinv = torch.linalg.pinv(F_nn, rtol=rcond)
        cond = F_tt - F_tn @ F_nn_pinv @ F_nt
        conditional_info_schur_diag = cond.diagonal()
        eig_nn = torch.linalg.eigvalsh(F_nn)
        max_nn = float(eig_nn.max().clamp(min=1e-30).item())
        min_nn = float(eig_nn.clamp(min=1e-30).min().item())
        nuisance_rank_deficit = int((eig_nn < rcond * max_nn).sum().item())
        condition_number_nuisance = max_nn / max(min_nn, 1e-30)
        pseudoinverse_used = nuisance_rank_deficit > 0

    finite_positive = torch.isfinite(conditional_info_schur_diag) & (
        conditional_info_schur_diag > 0.0
    )
    conditional_info_diag = torch.where(
        finite_positive,
        conditional_info_schur_diag,
        marginal_precision,
    )

    return {
        "direct_fii": F_tt.diagonal().detach().clone(),
        "conditional_info": conditional_info_diag.detach().clone(),
        "conditional_info_schur": conditional_info_schur_diag.detach().clone(),
        "crlb_var": crlb_var.detach().clone(),
        "nuisance_rank_deficit": int(nuisance_rank_deficit),
        "condition_number_nuisance": float(condition_number_nuisance),
        "pseudoinverse_used": bool(pseudoinverse_used),
        "n_target": len(target),
        "n_nuisance": len(nuisance),
    }


# ---------------------------------------------------------------------------
# Sweep: compare delay scale and observable mode
# ---------------------------------------------------------------------------


def fim_sweep(
    model: object,
    samples: list[SimulationSample],
    delay_scales: list[float] | None = None,
    observables: list[ObservableMode] | None = None,
    bands: list[BandSpec] | None = None,
    wrt: str = "g_ff_g_fb",
    save_fim_matrix: bool = False,
    progress: bool = True,
) -> list[dict]:
    """Run FIM analysis at multiple distance scale factors and observable modes.

    The sweep over `observables` directly tests the central scientific claim:
    if FIM rank increases substantially when going from "magnitude" to "complex"
    or "csd", then spectral phase carries additional FF/FB connectivity
    information.

    The sweep over `delay_scales` tests whether stronger conduction delays
    (longer distances or slower v_cond) increase identifiability.

    Args:
        model:        InverseModel.
        samples:      List of SimulationSamples to average over.
        delay_scales: Distance multipliers (default [0.0, 0.5, 1.0, 2.0]).
                      0.0 disables delays even if the model has use_delays=True.
        observables:  Observable modes to compare (default ["time", "magnitude",
                      "complex", "csd"]).
        bands:        Frequency bands on the observable side. Default is one
                      broadband cell. Example: [("alpha", (8, 13))].
        wrt:          Parameter block ('g_ff_g_fb' or 'theta').
        save_fim_matrix: Include the mean FIM matrix for downstream
                      identifiable-subspace projection. This can make JSON
                      reports large for high-region-count simulations.

    Returns:
        List of dicts, one per (scale, band, observable). Each contains mean
        rank, condition, identified_frac, total_info, and n_samples.
    """
    import time as _time

    if delay_scales is None:
        delay_scales = [0.0, 0.5, 1.0, 2.0]
    if observables is None:
        observables = ["time", "magnitude", "complex", "csd"]
    if bands is None:
        bands = [("broadband", None)]

    total_cells = len(delay_scales) * len(bands) * len(observables)
    sweep_t0 = _time.time()
    cell_idx = 0

    results = []
    for scale in delay_scales:
        for band_name, band in bands:
            for obs in observables:
                cell_idx += 1
                scale_results = []
                cell_t0 = _time.time()
                if progress:
                    elapsed = _time.time() - sweep_t0
                    print(
                        f"[fim_sweep] cell {cell_idx}/{total_cells}  "
                        f"scale={scale:.2f}  band={band_name}  obs={obs}  "
                        f"(elapsed {elapsed/60:.1f}m)  samples:",
                        end="",
                        flush=True,
                    )
                for s_idx, sample in enumerate(samples):
                    sample_t0 = _time.time()
                    dist_scaled = (
                        sample.distances * scale
                        if scale > 0
                        else torch.zeros_like(sample.distances)
                    )
                    modified_sample = SimulationSample(
                        eeg=sample.eeg,
                        trajectory=sample.trajectory,
                        sc=sample.sc,
                        lead_field=sample.lead_field,
                        delay_steps=sample.delay_steps,
                        distances=dist_scaled,
                        params=sample.params,
                        g_ff=sample.g_ff,
                        g_fb=sample.g_fb,
                    )
                    try:
                        fim = compute_fim(
                            model,
                            modified_sample,
                            wrt=wrt,
                            observable=obs,
                            band=band,
                        )
                        info = identifiability_spectrum(fim)
                        if wrt == "g_ff_g_fb":
                            info.update(_global_ff_fb_diag_maps(fim, int(sample.sc.shape[0])))
                            if save_fim_matrix:
                                info["fim_matrix"] = fim.cpu()
                        scale_results.append(info)
                        if progress:
                            print(
                                f" {s_idx + 1}({_time.time() - sample_t0:.1f}s)",
                                end="",
                                flush=True,
                            )
                    except Exception as e:  # noqa: BLE001
                        # Surface the error in the result so the caller can debug.
                        scale_results.append({"error": str(e)})
                        if progress:
                            print(f" {s_idx + 1}(ERR)", end="", flush=True)
                        continue
                if progress:
                    cell_dt = _time.time() - cell_t0
                    # ETA assumes remaining cells take the average cell time so far.
                    avg_cell = (_time.time() - sweep_t0) / cell_idx
                    eta = avg_cell * (total_cells - cell_idx)
                    print(f"  [cell {cell_dt:.0f}s, ETA {eta/60:.1f}m]", flush=True)

                valid = [r for r in scale_results if "error" not in r]
                if not valid:
                    results.append(
                        {
                            "delay_scale": scale,
                            "band": band_name,
                            "band_hz": list(band) if band is not None else None,
                            "observable": obs,
                            "n_samples": 0,
                            "errors": [r["error"] for r in scale_results if "error" in r],
                        }
                    )
                    continue

                out = {
                    "delay_scale": scale,
                    "band": band_name,
                    "band_hz": list(band) if band is not None else None,
                    "observable": obs,
                    "n_samples": len(valid),
                    "mean_rank": sum(r["rank"] for r in valid) / len(valid),
                    "mean_condition": sum(r["condition_number"] for r in valid) / len(valid),
                    "mean_identified_frac": sum(r["identified_frac"] for r in valid) / len(valid),
                    "mean_total_info": sum(r["total_info"] for r in valid) / len(valid),
                    "mean_log_det": (
                        sum(r["log_det"] for r in valid if r["log_det"] != float("-inf"))
                        / max(sum(1 for r in valid if r["log_det"] != float("-inf")), 1)
                    ),
                }
                if wrt == "g_ff_g_fb" and "g_ff_diag_map" in valid[0]:
                    ff = torch.stack([r["g_ff_diag_map"] for r in valid], dim=0)
                    fb = torch.stack([r["g_fb_diag_map"] for r in valid], dim=0)
                    out["mean_g_ff_diag_map"] = ff.mean(dim=0).tolist()
                    out["mean_g_fb_diag_map"] = fb.mean(dim=0).tolist()
                    out["mean_g_ff_diag_total"] = float(ff.sum(dim=(1, 2)).mean().item())
                    out["mean_g_fb_diag_total"] = float(fb.sum(dim=(1, 2)).mean().item())
                if save_fim_matrix and "fim_matrix" in valid[0]:
                    fim_stack = torch.stack([r["fim_matrix"] for r in valid], dim=0)
                    out["mean_fim_matrix"] = fim_stack.mean(dim=0).tolist()
                results.append(out)

    return results


def theta_raw_from_physical(params: Tensor) -> Tensor:
    """Invert ``constrain_params`` for local CMC parameters.

    Args:
        params: Tensor shaped ``[..., N_PARAMS]`` in physical parameter units.

    Returns:
        Tensor with the same shape in raw unconstrained coordinates.
    """
    from cmc_inverse.cmc.node_torch import N_PARAMS, _PARAM_LOW, _PARAM_RANGE

    if params.shape[-1] != N_PARAMS:
        raise ValueError(f"last dimension must be N_PARAMS={N_PARAMS}, got {params.shape}")
    low = _PARAM_LOW.to(dtype=params.dtype, device=params.device)
    rng = _PARAM_RANGE.to(dtype=params.dtype, device=params.device)
    u = ((params - low) / rng).clamp(1e-4, 1.0 - 1e-4)
    return torch.log(u / (1.0 - u))


def theta_observable_at_raw(
    *,
    model: object,
    sample: SimulationSample,
    theta_raw: Tensor,
    observable: ObservableMode,
    n_steps: int,
    band: tuple[float, float] | None,
    fs: float,
) -> Tensor:
    """Evaluate the flattened observable at an arbitrary local raw-theta vector."""
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.cmc.node_torch import N_PARAMS

    assert isinstance(model, InverseModel), "model must be an InverseModel"
    r = int(sample.sc.shape[0])
    raw = theta_raw.reshape(r, N_PARAMS)
    params = constrain_params(raw)
    distances: Tensor | None = sample.distances if model.use_delays else None
    eeg = _run_eeg_forward(
        sample.g_ff.float(),
        sample.g_fb.float(),
        sample.trajectory[0].float(),
        params.float(),
        model.simulator,
        model.forward_model,
        n_steps,
        distances,
    )
    return _eeg_to_observable(eeg, observable, band=band, fs=fs)


def compute_theta_fim_at_raw(
    *,
    model: object,
    sample: SimulationSample,
    theta_raw: Tensor,
    observable: ObservableMode = "csd",
    n_steps: int | None = None,
    band: tuple[float, float] | None = None,
    fs: float | None = None,
    vectorize: bool = False,
) -> Tensor:
    """Compute ``J.T @ J`` for local CMC theta at an arbitrary raw-theta point."""
    from cmc_inverse.inverse.model import InverseModel

    assert isinstance(model, InverseModel), "model must be an InverseModel"
    if n_steps is None:
        n_steps = int(sample.trajectory.shape[0]) - 1
    if fs is None:
        fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    theta_vec = theta_raw.detach().clone().float().reshape(-1).requires_grad_(True)

    def _obs(tv: Tensor) -> Tensor:
        return theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=tv,
            observable=observable,
            n_steps=int(n_steps),
            band=band,
            fs=float(fs),
        )

    jac = torch.autograd.functional.jacobian(
        _obs,
        theta_vec,
        strict=False,
        vectorize=vectorize,
    )
    j_mat = jac.reshape(-1, theta_vec.shape[0])
    fim = j_mat.T @ j_mat
    return fim.detach()
