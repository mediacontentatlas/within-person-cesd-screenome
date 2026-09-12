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

**Train/validation/test split.** Splits are assigned in `src/data/delta_table.py` (`_assign_splits`). Within each participant, periods are ordered temporally and allocated to training, validation, and test in approximately a 60/20/20 ratio. Split sizes are rounded per participant (`max(1, round(n * ratio))`), with at least one observation allocated to each non-empty split, so the realized overall proportions are 59.7 / 19.7 / 20.5% rather than exactly 60/20/20. The procedure is deterministic and requires no random seed: the same input data always yields identical splits. Participants with fewer than 10 periods are excluded.

**Preprocessing.** VIF screening (`prepare_features.py`) computes Variance Inflation Factors once on the training split and removes the single highest-VIF feature exceeding 10; the set is not re-screened after removal. In the published analysis this removed exactly one feature, `active_day_ratio` (level, VIF = 12.20); its period-over-period change was retained.

No imputation is performed at any stage. Missing data are handled by exclusion only, at three points:

1. **Upstream of this pipeline**, when the analysis input (`data_clean.csv`) is assembled: periods with metadata log missingness above 10%, and periods with no metadata coverage, are excluded from feature construction. This is an inclusion criterion described in the manuscript Methods; it is *not* re-applied by `build_features`, so the input file is expected to already satisfy it.
2. **In `delta_table.py`**: because each observation represents a period-over-period change, only consecutive assessment pairs are retained. Non-consecutive transitions are dropped rather than interpolated across the gap.
3. **In `modeling_table.py` / `delta_table.py`**: rows with a missing `cesd_score` or `active_day_ratio` are dropped, as is each participant's first period, for which no prior period exists.

Within the periods that are retained, residual metadata gaps are not filled. Behavioral features are expressed as per-active-day rates — period totals divided by the number of days with any recorded screen activity — so incomplete coverage reduces the number of days contributing to a period estimate rather than deflating the estimate itself. The 10% ceiling bounds how much coverage any retained period can be missing.

Note that `period_qc_binary` is present in the feature set but is **not** used to exclude periods; the published analysis applies no QC filter.

Lag features are computed on each participant's full temporally ordered series before split assignment, so a participant's first test observation draws its lag from their final validation period; this carries only past behavioral data relative to the predicted outcome. Only a participant's true first observation, having no prior period, receives a zero-filled lag.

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
