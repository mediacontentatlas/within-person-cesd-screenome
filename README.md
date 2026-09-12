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
  data/                     Feature construction pipeline
    schema.py               Column definitions and validation
    ingest.py               Raw data loader
    modeling_table.py       Per-period feature aggregation
    delta_table.py          Behavioral deltas, derived features, train/val/test split
    prepare_features.py     VIF screening, standardization, feature matrices
    build_features.py       Orchestrator: raw CSV -> model-ready feature matrices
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

Data were collected as part of the Human Screenome Project. Access requires institutional approval. Place raw data as `data/raw/data_clean.csv`.

### 2. Build features

```bash
python -m src.data.build_features --input data/raw/data_clean.csv
```

This produces `data/processed/{X,y,pid}_{train,val,test}.npy` and the scaled CSVs used for lag construction.

**Train/validation/test split.** Splits are assigned in `src/data/delta_table.py` (`_assign_splits`). Within each participant, periods are ordered temporally and allocated to train/validation/test in approximately a 60/20/20 ratio; sizes are rounded per participant, so realized proportions are 59.7 / 19.7 / 20.5%. The procedure is deterministic and requires no random seed. Participants with fewer than 10 periods are excluded.

**Preprocessing.** VIF screening (`prepare_features.py`) computes Variance Inflation Factors once on the training split and removes the single highest-VIF feature exceeding 10; the set is not re-screened. In the published analysis this removed one feature, `active_day_ratio` (level, VIF = 12.20).

No values are imputed. Only consecutive assessment pairs are retained, since each observation is a period-over-period change; rows missing `cesd_score` or `active_day_ratio` are dropped. The 10% metadata-missingness criterion described in the manuscript is applied upstream when `data_clean.csv` is assembled, not by `build_features`. `period_qc_binary` is present in the feature set but is not used as a filter.

Lag features are computed on each participant's full temporally ordered series before split assignment, so a first test observation draws its lag from the final validation period — past behavioral data only. A participant's true first observation receives a zero-filled lag.

**Expected output.** This yields 2,002 observations from 96 participants, split 1,196 / 395 / 411 across train / validation / test.

If you already have processed matrices, you may skip this step and place them directly in `data/processed/`.

### 3. Grid search (optional; best_params provided)

```bash
python src/training/grid_search_sev_crossing.py
python src/training/grid_search_personalized_threshold.py
python src/training/grid_search_balanced_tercile.py
```

### 4. Evaluation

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
