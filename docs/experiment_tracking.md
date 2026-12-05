# Experiment Tracking and Reproducibility

## Overview

Weights & Biases is used to track and compare JobAI model training and evaluation experiments across repository iterations.

## Experiment Organization

All experiment runs are stored in the team's shared W&B project:

- Entity: `adasari28-georgia-state-university`
- Project: `jobai-fraud`

Repository iterations are distinguished using the following tags:

| Repository | Experiment tag |
|---|---|
| Job-Application-AI_test1 | test1 |
| Job-Application-AI_test2 | test2 |
| Job-Application-AI | test3 |

## Authentication

Activate the project environment and authenticate:

```bash
conda activate jobai
wandb login
```

API keys must not be committed to the repository.

## Synchronizing Offline Runs

```bash
wandb sync \
  --entity adasari28-georgia-state-university \
  --project jobai-fraud \
  reports/wandb/offline-run-*
```

Tag uploaded runs according to their repository iteration.

## Evaluation Metrics

Fraud and ghost-job classifiers are evaluated separately using precision, recall, F1, PR-AUC and ROC-AUC.

Comparisons should account for differences in dataset construction, model configuration, software dependencies and classification thresholds.

## Reproducibility

The dataset validation utility generates SHA-256 fingerprints of processed datasets, allowing researchers to determine whether separate training experiments used identical input files.

```bash
python src/data/validate_datasets.py
```

Results are written to `reports/data_validation.json`.

## Limitations

Repository folder names alone do not establish the exact Git revision used during training. Future experiments should also record the commit SHA, dependency versions and dataset fingerprints.