# Runbook: saturation experiment

Protocol: `paper/PROTOCOL_SATURATION_20261127.md`, including Amendment 1. Hashes:
`results_estimability/sat_protocol_hash_20261127.txt`.

1,800 points at about 6 s each. Three Terminal tabs at 4 threads each use all 12 cores:
about 1 h wall time. Finished seeds are skipped, so a killed tab reruns its own command.

## Step 0 (optional, your call): an independent timestamp

The hash file is local, so it proves nothing to a reviewer. Pushing the protocol before
the runs does. This publishes these files to the public repository's `main` branch.

```bash
cd /Users/ronicksaraswat/Inference_RS && git add -f cmc_inverse/paper/PROTOCOL_SATURATION_20261127.md cmc_inverse/paper/RUNBOOK_SATURATION_20261127.md cmc_inverse/results_estimability/sat_protocol_hash_20261127.txt cmc_inverse/results_estimability/hbn_exponents_20261128.json && git commit -m "Freeze saturation-experiment protocol before confirmation runs" && git push
```

## Step 1: the three tabs

**Tab 1: baseline, then fixed-σ sensitivity, then S2M at drive 0.2** (600 points)

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 caffeinate -i sh -c 'python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.5 --self-gain 1.6875 --out results_estimability/sat_base_d0.50_g1.6875_20261127 && python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.5 --self-gain 33.75 --selfconn-relative-sd 0.046289574774 --sigma-from results_estimability/sat_base_d0.50_g1.6875_20261127 --out results_estimability/sat_SENS_d0.50_g33.75_20261127 && python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.2 --self-gain 33.75 --selfconn-relative-sd 0.046289574774 --out results_estimability/sat_S2M_d0.20_g33.75_20261127' 2>&1 | tee results_estimability/sat_tab1_20261127.log
```

**Tab 2: P1M (primary), then P1, then S2M at drive 0.35** (600 points)

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 caffeinate -i sh -c 'python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.5 --self-gain 33.75 --selfconn-relative-sd 0.046289574774 --out results_estimability/sat_P1M_d0.50_g33.75_20261127 && python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.5 --self-gain 33.75 --out results_estimability/sat_P1_d0.50_g33.75_20261127 && python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive 0.35 --self-gain 33.75 --selfconn-relative-sd 0.046289574774 --out results_estimability/sat_S2M_d0.35_g33.75_20261127' 2>&1 | tee results_estimability/sat_tab2_20261127.log
```

**Tab 3: S1, drive only, at the paper's self-gain** (600 points)

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 caffeinate -i sh -c 'for d in 0.20 0.35 0.70; do python -m cmc_inverse.scripts.run_stationary_test --seeds 11-210 --eps-relative 8.14e-13 --background-drive $d --self-gain 1.6875 --out results_estimability/sat_S1_d${d}_g1.6875_20261127 || exit 1; done' 2>&1 | tee results_estimability/sat_tab3_20261127.log
```

## Step 2: checks, after all three tabs (one tab, about 15–30 min)

Full error budget, all three A3 terms, at 10 P1 seeds (finite differences off):

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && caffeinate -i python -m cmc_inverse.scripts.run_error_budget_audit --seeds 11,30,52,77,101,123,150,161,188,203 --background-drive 0.5 --self-gain 33.75 --no-fd --out results_estimability/sat_epscheck_d0.50_g33.75_20261127 2>&1 | tee results_estimability/sat_epscheck_20261127.log
```

Linearisation against full simulation, at 3 P1 seeds:

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && caffeinate -i python -m cmc_inverse.scripts.validate_stationary_vs_simulation --seeds 11,30,161 --self-gain 33.75 --out results_estimability/sat_linearisation_g33.75_20261127 2>&1 | tee results_estimability/sat_linearisation_20261127.log
```

## Step 3: analysis (under a minute)

```bash
cd /Users/ronicksaraswat/Inference_RS/cmc_inverse && python -m cmc_inverse.scripts.analyse_saturation_experiment --baseline base=results_estimability/sat_base_d0.50_g1.6875_20261127 --paper-baseline results_estimability/stationary_test_a3_eps10xtotal_r10_20261124 --levels P1M_d0.50=results_estimability/sat_P1M_d0.50_g33.75_20261127 P1_d0.50=results_estimability/sat_P1_d0.50_g33.75_20261127 S2M_d0.35=results_estimability/sat_S2M_d0.35_g33.75_20261127 S2M_d0.20=results_estimability/sat_S2M_d0.20_g33.75_20261127 S1_d0.20=results_estimability/sat_S1_d0.20_g1.6875_20261127 S1_d0.35=results_estimability/sat_S1_d0.35_g1.6875_20261127 S1_d0.70=results_estimability/sat_S1_d0.70_g1.6875_20261127 SENS_d0.50=results_estimability/sat_SENS_d0.50_g33.75_20261127 --out results_estimability/sat_analysis_20261127 2>&1 | tee results_estimability/sat_analysis_20261127.log
```

## Bring back

- `sat_analysis_20261127.log` in full. Its first line must read "Baseline rerun vs the
  paper's saved run: … max difference 0" (or about 1e-13).
- The last 5 lines of each tab log.
- The epscheck log. Each line prints `total/uniform`, the measured total over 1.461e-14;
  it must be at most 5.57 at every seed, which is a total of 8.14e-14.
- The linearisation log.
