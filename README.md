# Within-person prediction of depressive symptom change using year-long Screenome data and CES-D assessments

Companion code for the manuscript.

## Requirements

Python 3.12+. Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository structure

```
configs/                    Label severity thresholds
best_params/                Grid-searched hyperparameters (3 labels x 4 models)
src/
  training/                 Hyperparameter grid search
    grid_search_sev_crossing.py
    grid_search_personalized_threshold.py
    grid_search_balanced_tercile.py
  evaluation/
    bootstrap_ci.py
    deployment_scenarios.py
    compute_baselines.py
    feature_importance.py
    holm_correction.py
    worsening_subgroups.py
    two_feature_comparison.py
    within_person_correlations.py
    trajectory_selection.py
    variance_decomposition.py
```

## Reproducing the results

### 1. Obtain data

Place the processed data files in `data/processed/`:

```
data/processed/
  X_train.npy, X_val.npy, X_test.npy
  y_train.npy, y_val.npy, y_test.npy
  pid_train.npy, pid_val.npy, pid_test.npy
  train_scaled.csv, val_scaled.csv, test_scaled.csv
```

### 2. Grid search (optional; best_params provided)

```bash
python src/training/grid_search_sev_crossing.py
python src/training/grid_search_personalized_threshold.py
python src/training/grid_search_balanced_tercile.py
```

### 3. Evaluation

```bash
python src/evaluation/bootstrap_ci.py
python src/evaluation/deployment_scenarios.py
python src/evaluation/compute_baselines.py
python src/evaluation/feature_importance.py
python src/evaluation/holm_correction.py
python src/evaluation/worsening_subgroups.py
python src/evaluation/two_feature_comparison.py
python src/evaluation/within_person_correlations.py
python src/evaluation/trajectory_selection.py
python src/evaluation/variance_decomposition.py
```

All scripts should be run from the repository root. They read from `data/processed/` and write to `models/`.

## Notes

- Grid-searched hyperparameters are provided in `best_params/` so the evaluation scripts can be run without repeating the grid search.
- All bootstrap confidence intervals use seed = 42 with 1,000 observation-level percentile resamples.
