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
    modeling_table.py       Selection of prealigned per-period inputs
    delta_table.py          Behavioral deltas, derived features, train/val/test split
    prepare_features.py     VIF screening, standardization, feature matrices
    build_features.py       Orchestrator: prepared CSV -> model-ready feature matrices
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

Data were collected as part of the Human Screenome Project. Access requires institutional approval. Place the prepared input table, containing behavioral aggregates and survey records, at `data/raw/data_clean.csv`.

#### Temporal alignment and prediction horizon

The forecasting question is whether a person's depressive symptoms will improve, remain stable, or worsen over the next approximately two weeks, given their recent behavior and available symptom history. Temporal alignment must be established upstream when preparing `data_clean.csv`.

At each prediction point, inputs comprise behavior from the preceding two-week interval, the most recently completed CES-D assessment, and earlier history. The outcome is change from that assessment to the subsequent assessment approximately two weeks later. Behavioral data from the future outcome interval must not enter the predictors.

For example, a prediction made after the June 15 assessment uses behavior collected before that assessment and the June 15 CES-D score to predict change by the June 29 assessment.

The scripts index rows by the outcome assessment. Their input contract is:

| Field for outcome row `t` | Temporal meaning |
| --- | --- |
| `period_number = t` | Index of the future outcome assessment; it does not identify the dates of the behavioral window. |
| `cesd_score` in row `t` | CES-D at the future outcome assessment, used to construct the target and excluded from predictors. |
| `prior_cesd` | CES-D from the preceding consecutive assessment, available at prediction time. |
| Behavioral columns in row `t` | Aggregates aligned upstream to a window ending by the preceding assessment, before the future outcome interval. |
| `target_cesd_delta` | Outcome CES-D minus `prior_cesd`. |

`modeling_table.py` and `delta_table.py` preserve the behavioral columns supplied in each row; they do not shift those columns to an earlier calendar window or verify their source timestamps. That alignment must therefore be present in the prepared input table. Additional behavioral lags refer to earlier prealigned windows.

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

