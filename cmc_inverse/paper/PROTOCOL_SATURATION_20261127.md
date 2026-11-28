# Protocol: does interneuron saturation hold back identification of the E/I ratios?

Written 2026-11-27, before the confirmation runs. Its SHA-256 and the time are recorded in
`results_estimability/sat_protocol_hash_20261127.txt`. The analysis code is
`cmc_inverse/scripts/analyse_saturation_experiment.py`, written in the same sitting.

## 1. Why

**Association.** Across the paper's 168 stationary points the full-prior variance ratio
falls with the number of responsive sources. Spearman −0.59 for the gain ratio and −0.80
for the drive ratio, p < 10⁻¹⁶; `stationary_test_a2_r10_20261123`. No point had all
eight sources responsive. The association is observational: responsiveness covaries with
each seed's own τ, H and connectome. Hence an intervention on the same seeds.

**Pilot.** Seeds 211–240, disjoint from the confirmation seeds. Only regime quantities were
computed, never κ. Source: `results_estimability/drive_saturation_pilot_20261127/`.
- **Drive alone cannot desaturate.** At self-gain 1.6875, interneurons at the 5 Hz ceiling
  were 75% at drive 0.5, 46% at 0.35 and 17% at 0.2. But plausible seeds (pyramidal rate
  ≥ 1 Hz) fell to 23 of 30 at 0.35 and 7 at 0.2. No plausible point had 8 of 8 responsive
  at any drive.
- **The canonical self-gain removes interneuron saturation.** At 33.75: 0% of interneurons
  at the ceiling at drives 0.2, 0.35 and 0.5. At drive 0.5, 30 of 30 seeds were plausible,
  with a median of 6 responsive sources, 2 with all 8 responsive, pyramidal rate 3.02 Hz
  and exponent 1.50.
- **The paper left 33.75 because it "fails the exponent criterion".** That was measured
  on the original observation. On the stationary observation it passes, with exponents
  from 1.45 to 1.62 in the pilot.
- **Definitional defect found.** The sigmoid caps firing at 5 Hz, so the plausibility
  window's upper end (10 Hz) cannot be reached. The gate below uses only its lower end.

**Disclosure.** During code verification, before this file existed, κ was computed at
self-gain 33.75 for one confirmation seed: seed 11, gain-ratio full-prior upper end 0.250
against 0.336 at baseline. No other κ at a new operating point has been seen.

## 2. Design

**Seeds.** 11–210, the paper's 200 draws. Every seed is run at every level, so each
comparison is paired: same τ, H, connectome and prior precision. The prior precision
depends on neither the drive nor the self-gain (`local_theta_prior_precision_diag`), so
κ compares like with like. The gain and drive ratios contain no self-connection
parameter, so changing the self-gain moves the operating point without changing what
those two targets mean.

**Levels.** Drive in ms⁻¹, self-gain dimensionless.

| Arm | Levels | Role |
|---|---|---|
| Baseline | drive 0.5, self-gain 1.6875 (the paper) | reference; rerun for the regime fields; reproduces the paper's records exactly (checked at seeds 11 and 203: difference 0.0) |
| **P1 (primary)** | drive 0.5, self-gain **33.75** (canonical) | the only primary comparison |
| S1 | self-gain 1.6875, drive 0.2, 0.35, 0.7 | drive-only dose response |
| S2 | self-gain 33.75, drive 0.2, 0.35 | more responsive sources |
| Sens. | P1 with each seed's baseline absolute σ (`--sigma-from`) | noise held in absolute terms, not renormalised to SNR 40 |

**Everything else** is exactly as in the paper's population run:
- stationary observation, 1–44 Hz;
- noise at the SPM prior means, neural part 10× the channel noise;
- σ = SD(prediction)/40;
- error budget 8.14 × 10⁻¹³ of ‖JW‖_F (ten times the largest measured total);
- κ\* = 0.05.

**Plausibility gate**, applied at every level, both sides of a pair:
- stable fixed point;
- mean pyramidal rate ≥ 1 Hz;
- stationary aperiodic exponent between 0.5 and 3.0.

The baseline's paper population was gated on the original observation. For the paired
analysis both sides use this gate, and the paper's 168 are reported alongside.

**Regime measures recorded:**
- responsive sources (relative gain ≥ 0.1 for both superficial populations; the paper's
  rule);
- the fraction of the 24 interneuron populations at or above 4.9 Hz;
- all 48 rates and relative gains.

## 3. Outcomes and decision rules (frozen)

**Primary outcome.** For the gain and drive ratios at P1 against baseline, on seeds
plausible at both:
- the paired change in the full-prior upper end;
- its median, with a bootstrap 95% interval (10,000 resamples, seed 20261127);
- the Wilcoxon signed-rank p, Holm-corrected over these two tests;
- the number of points at or below κ\*.

**Verdict per target, applied by the script as written:**
- **A, regime-dependent identification:** κ_full ≤ 0.05 at half or more of the paired
  plausible points.
- **B, partial:** a negative median change with Holm p < 0.05, but fewer than half reach
  κ\*.
- **C, no reliable change:** otherwise.
- **Descriptive only:** fewer than 20 paired plausible seeds.

**Secondary outcomes,** reported for all six targets at every level, with Holm applied
within S1 and S2 separately:
- the same quantities;
- the data-only lower end;
- γ\*, the posterior SD and the positive controls;
- the Spearman correlation between the change in responsiveness and the change in κ_full;
- the fixed-σ sensitivity row.

**The data-only lower end is expected to stay at 1.** Near-flat directions remain in this
problem whatever the regime. If it does stay at 1, that is reported as expected, not as a
finding.

## 4. Checks

- **Error budget.** It is measured in full, with no `--eps-relative`, at 10 P1 seeds.
  If any measured total exceeds 8.14 × 10⁻¹⁴, P1 is rerun at ten times the new maximum.
- **Linearisation.** `validate_stationary_vs_simulation.py` at 3 P1 seeds, because a
  different regime may change how far fluctuations stay in the linear range.
- **Profiles.** Optional, only if verdict A occurs: data-only profiles at 2 P1 points.
- **Choices made after seeing results** go in a dated section appended below, never
  edited into §2–3.

## 5. What each outcome means for the paper

- **A:** the paper's negative full-prior result partly reflects a non-canonical
  self-inhibition that saturates the interneurons. The headline becomes
  regime-dependent identifiability, and every main result is rerun at the canonical value.
- **B:** saturation explains part of the prior-assisted imprecision; the negative verdict
  stands, with a regime caveat.
- **C:** saturation is not the driver, which closes reviewer 2's concern 4.
- **In every case,** the paper must state that 1.6875 was chosen on the original
  observation, and why it is or is not kept.

## Amendment 1 (2026-11-27, before any confirmation run), after an outside review

1. **The θ-space prior is not the same physical prior at both self-gains.** Measured at
   pilot seeds 211, 225 and 240, with the same width in every source and seed: the six
   self-connections have prior SD 0.046289574774 in log-physical units at 1.6875, and
   0.0331 at 33.75. That is 29% narrower, and every other parameter is unchanged. A
   narrower prior on compensating parameters can lower κ_full by itself.
   - **The primary comparison is now P1M:** drive 0.5, self-gain 33.75, with the
     self-connection prior held at 0.046289574774 log units
     (`--selfconn-relative-sd`).
   - **P1** (the θ-space prior) becomes secondary.
   - **S2 is likewise run matched (S2M).**
   - The SPM-width row, of equal physical width at every operating value, is reported
     for every arm.
   - Checked: at 1.6875 the matched option reproduces the paper's record to 1e-13 (seed
     11).
2. **Unconditional rows.** Plausibility is an outcome of the intervention, so every level
   also reports pairs that are stable on both sides, and plausible counts per arm.
3. **Minimum effect for verdict B:** the median paired relative change in κ_full must be
   at most −0.19 (posterior SD down by at least 10%), as well as Holm p < 0.05.
4. **Seed 11,** seen before freezing, is also left out in a separate row of every level.
5. **Realism.** The aperiodic exponent of the 16 cleaned HBN recordings, fitted as the
   model's (2–40 Hz, median over channels), has a median of 1.92, range 1.66–2.26
   (`results_estimability/hbn_exponents_20261128.json`).
   - In the pilot, plausible points inside that range had 42–92% of interneurons at the
     ceiling.
   - At self-gain 33.75 only 6 of 69 plausible points were inside it, all at drive 0.2.
   - At P1's drive 0.5, 0 of 30 were inside it (exponent 1.50).
   - The pre-specified descriptive subset "realistic and unsaturated" (exponent in range,
     ≤ 10% of interneurons at the ceiling) is reported for every level.
   - **If P1M reaches verdict A,** it holds in a regime flatter than every recording, and
     must be stated so.
6. **The baseline is checked automatically** against the paper's saved run for every
   common seed (`--paper-baseline`), not two.
7. **Wording.** At 33.75 the interneurons leave the ceiling, but not every source is
   responsive. The term is "less saturated", not "unsaturated".
8. **Not an independent timestamp.** The hash file is local. Committing this protocol and
   the hash to a remote, or registering them on OSF, before the runs is the author's step.
9. **Machine:** 12 cores. Three tabs at 4 threads each use all of them; timings are
   measured under that load.
