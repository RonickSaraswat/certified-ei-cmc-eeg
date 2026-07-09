"""cmc_inverse: connectome-conditioned CMC inverse architecture for whole-brain EEG.

Subpackages:
  cmc/         — single-region Canonical Microcircuit dynamics
  wholebrain/  — region-coupled simulator, connectome priors, conduction delays
  eeg/         — lead-field observation model, sensor noise, preprocessing
  inverse/     — graph + temporal + predictive-error inverse architecture
  training/    — losses, synthetic data, training loops
  evaluation/  — sensitivity, identifiability, calibration, posterior predictive
  scripts/     — CLI entry points
  utils/       — shape and value guards, config loader
"""
