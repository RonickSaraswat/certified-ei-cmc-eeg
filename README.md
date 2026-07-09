# Certified CMC-EEG E/I Identifiability

This repository contains reproducibility code for certificate-based
identifiability and inference-calibration experiments on a synthetic
Canonical Microcircuit (CMC) EEG model.

The central object is an **EIC certificate**: an E/I identifiability certificate
that checks, before posterior inference, whether a named mechanistic
excitatory/inhibitory (E/I) contrast is supported by the EEG observation model
at a specified signal-to-noise ratio.

The code is intentionally synthetic-first. It does not include raw EEG data,
private local paths, generated result folders, manuscript drafts, slides, or
agent/prompt files.

## What The Certificate Does

The CMC simulator maps raw model parameters to an EEG observable such as a
cross-spectral density (CSD) feature vector. Around a chosen parameter point,
the certificate computes a local Fisher information matrix:

```text
F = J(theta)^T Sigma_y^{-1} J(theta)
```

where `J(theta)` is the observable Jacobian with respect to raw CMC parameters
and `Sigma_y` is the observable-space noise covariance. In the default synthetic
runs, the noise is diagonal and parameterized by observable-space SNR.

The certificate then compares two kinds of directions:

- **Algebraic Fisher directions:** directions that the observable can constrain.
- **Named biological contrasts:** interpretable CMC quantities such as
  excitatory minus inhibitory synaptic gains, time constants, and E-to-I versus
  I-to-E coupling contrasts.

This distinction is the scientific point. The data can constrain some Fisher
directions while still failing to identify a named mechanistic E/I contrast.
The certificate is therefore a pre-inference gate: it checks what the data can
support before a posterior distribution is interpreted biologically.

The certificate is local and model-conditional. It does not claim that EEG can
never measure E/I. It asks a narrower question:

> Given this CMC model, this observation operator, this prior/noise scale, and
> this contrast, is the contrast data-supported or prior-dominated?

## Repository Layout

```text
cmc_inverse/
  pyproject.toml                    Python package metadata
  cmc_inverse/
    cmc/                            CMC node dynamics
    eeg/                            EEG/CSD observation and lead-field utilities
    evaluation/                     Fisher, estimability, calibration, Laplace MAP
    inverse/                        Neural inverse-model components
    training/                       Synthetic training utilities
    wholebrain/                     Whole-brain simulator utilities
    configs/                        YAML configs used by the scripts
    scripts/                        Reproducibility entry points
  tests/                            Unit and smoke tests
```

Generated outputs are intentionally ignored by Git. Re-running the commands
below recreates local `results_*` directories.

## Installation

Use Python 3.11 or newer.

```bash
git clone https://github.com/RonickSaraswat/certified-ei-cmc-eeg.git
cd certified-ei-cmc-eeg/cmc_inverse

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
```

For BEM lead-field experiments, install the optional MNE dependencies:

```bash
python -m pip install -e '.[dev,bem]'
```

## Smoke Tests

Run the public smoke suite:

```bash
cd cmc_inverse

python -m pytest \
  tests/test_b3_linear_gaussian_anchor.py \
  tests/test_estimable_directions.py \
  tests/test_bem_snr_ladder.py \
  tests/test_compare_b3_certificate.py \
  tests/test_b3_laplace_map_contrasts.py \
  tests/test_fisher_information.py \
  tests/test_prior_collapse.py \
  -q
```

These tests cover the analytic linear-Gaussian anchor, estimable-direction
classification, BEM-ladder command construction, B3 Laplace/MAP contrast
plumbing, Fisher calculations, and prior-collapse diagnostics.

## Reproduce The Synthetic EIC Certificate

Run the synthetic random-lead-field certificate:

```bash
cd cmc_inverse

mkdir -p results_estimability/public_repro

python -m cmc_inverse.scripts.run_estimable_direction_naming \
  --config cmc_inverse/configs/small_synthetic.yaml \
  --output results_estimability/public_repro/eic_random_seed0_n3_top104.json \
  --n-anatomies 3 \
  --n-steps 160 \
  --seed 0 \
  --observable csd \
  --band 1,45 \
  --snrs 3,10,20,40,100,300,1000 \
  --threshold-fracs 0.01,0.001,0.0001 \
  --n-directions 104 \
  --top-k 104 \
  --rcond 1e-08
```

The output JSON contains:

- Fisher eigen-direction summaries;
- named contrast summaries;
- contraction ratios by SNR;
- branch/classification diagnostics for estimability decisions.

The key reading pattern is:

1. Check whether Fisher eigen-directions contract at the target SNR.
2. Check whether named E/I contrasts contract at the same SNR.
3. Treat a mismatch as evidence that the observable is information-rich but
   biologically misaligned for that named contrast.

## Reproduce The Random-vs-BEM Ladder

The BEM ladder compares synthetic random lead fields against an fsaverage
three-shell BEM operator on the same SNR axis. This requires the optional
`bem` dependencies and may download MNE fsaverage assets if they are not already
available in the local MNE cache.

```bash
cd cmc_inverse

python -m cmc_inverse.scripts.run_bem_snr_ladder \
  --output-dir results_estimability/public_repro/bem_ladder_n3 \
  --run both \
  --skip-existing \
  --n-anatomies 3 \
  --n-steps 160 \
  --n-directions 104 \
  --top-k 104 \
  --snrs 3,10,20,40,100,300,1000 \
  --observable csd \
  --band 1,45 \
  --lead-field-reference common-average \
  --bem-scale match-random-median-frobenius
```

This writes JSON outputs, logs, metadata, and summary CSV/JSON files under the
chosen output directory. The comparison is on the SNR axis so that absolute
lead-field scale does not drive the result.

## Reproduce The B3 Laplace/MAP Calibration Check

B3 is a deterministic Laplace-around-MAP check. It fits raw parameters by MAP,
builds a Gauss-Newton posterior precision at the MAP, and reports contrast-level
posterior contraction for named biological contrasts and a same-SNR Fisher
eigenmode positive control.

```bash
cd cmc_inverse

python -m cmc_inverse.scripts.run_b3_laplace_map_contrasts \
  --config cmc_inverse/configs/small_synthetic.yaml \
  --output-dir results_inference_calibration/public_repro/b3_n1_snr40 \
  --n-samples 1 \
  --n-steps 160 \
  --snrs 40 \
  --observable csd \
  --band 1,45 \
  --seed 11 \
  --max-iters 120 \
  --gradient-tol 1.0 \
  --line-search-shrink 0.5 \
  --noise-floor-min-fraction 0.05 \
  --target-noise-mode noisy \
  --target-noise-seed 11 \
  --prior-regimes matched_simulator
```

Main outputs:

```text
b3_laplace_map_summary.json
b3_laplace_map_contrast_rows.csv
map_diagnostics.jsonl
```

Use the CSV to compare contraction on named biological contrasts against the
eigenmode positive control at the same SNR.

## Public-Safety Release Audit

Before committing or pushing, audit the staged tree:

```bash
cd ..

git diff --cached --name-only | sort > /tmp/cmc_public_staged_files.txt
sed -n '1,260p' /tmp/cmc_public_staged_files.txt

if grep -E '(^|/)(\.codex|\.claude|\.agents|collab|paper|docs|reports|results|exports|archive|build|dist|tmp|R11_mini|LEMON)|([^/]+\.(tex|bib|docx|pptx|pdf|png|jpg|jpeg|svg|bdf|edf|set|fif|npy|npz|pt|pth|pkl|joblib|h5|hdf5|zip|tar|gz|pyc))$|(^|/)[^/]+\.md$' /tmp/cmc_public_staged_files.txt | grep -v '^README\.md$'
then
  echo "BLOCKED: staged tree contains non-code, data, generated, private, or non-root Markdown paths"
  exit 1
else
  echo "Staged path audit passed"
fi

if git grep -n -I --cached -E '(/U[s]ers/|/h[o]me/[^[:space:]/]+|TOKE[N]|API[_-]?KE[Y]|SECRE[T]|PASSWOR[D]|BEGIN RS[A]|BEGIN OPENSS[H]|github_pat[_]|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9_-]{20,})' -- ':!.gitignore'
then
  echo "BLOCKED: staged content contains personal paths or possible secrets"
  exit 1
else
  echo "Staged content audit passed"
fi

git diff --cached --check
```

The audit allows this root `README.md` and blocks other Markdown, manuscripts,
slides, raw data, generated outputs, local paths, and likely secrets.

## Scope And Limitations

- The public code release is synthetic-first.
- Raw EEG/BIDS data are not included.
- Generated result folders are not included.
- The certificate is local and model-conditional.
- BEM runs depend on MNE/fsaverage assets available through MNE.
- A narrow posterior is not automatically data-driven; contrast-level
  contraction and prior-sensitivity checks are part of the workflow.

## Citation

If you use this code, cite the associated report/manuscript when available. For
now, cite the repository URL and the commit hash used for reproduction.
