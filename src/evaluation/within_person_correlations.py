"""Within-person correlations between behavioral feature deltas and CES-D change.

Within-person correlations between behavioral feature deltas and CES-D change.

For each participant and each
behavioral feature, computes the Pearson correlation between that feature's
period-over-period change and CES-D change across all of the participant's
observations (pooled train + val + test). Participants are excluded for a
given feature if their within-person variance for that feature is zero.

Writes a long-format CSV with one row per (pid, feature). A summary printout
reports the mean, SD, absolute mean, and percent positive across participants
for each feature.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

DATA_DIR = Path("data/processed")
OUTPUT_LONG = Path("models/bootstrap_ci/within_person_correlations_long.csv")
OUTPUT_SUMMARY = Path("models/bootstrap_ci/within_person_correlations_summary.csv")

DELTA_FEATURES = [
    "mean_daily_social_screens_delta",
    "mean_daily_social_ratio_delta",
    "mean_daily_overnight_ratio_delta",
    "mean_daily_overnight_screens_delta",   # if present (else skipped)
    "mean_daily_switches_delta",
    "switches_per_screen_delta",
    "mean_daily_unique_apps_delta",
    "mean_daily_screens_delta",
    "active_day_ratio_delta",
    "clip_dispersion_delta",
]

# Load pooled observations
frames = [pd.read_csv(DATA_DIR / f"{split}_scaled.csv")
          for split in ["train", "val", "test"]]
df = pd.concat(frames).sort_values(["pid", "period_number"]).reset_index(drop=True)

available = [f for f in DELTA_FEATURES if f in df.columns]
missing = [f for f in DELTA_FEATURES if f not in df.columns]
if missing:
    print(f"Note: features not in data (skipped): {missing}")

rows = []
for feat in available:
    for pid, g in df.groupby("pid"):
        g = g.sort_values("period_number")
        x = g[feat].values
        y = g["target_cesd_delta"].values
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3 or x[mask].std() == 0 or y[mask].std() == 0:
            continue
        r, _ = pearsonr(x[mask], y[mask])
        rows.append({"pid": pid, "feature": feat, "r": r, "n": int(mask.sum())})

long_df = pd.DataFrame(rows)
long_df.to_csv(OUTPUT_LONG, index=False)

summary = (long_df.groupby("feature")
           .agg(n_pids=("r", "size"),
                mean_r=("r", "mean"),
                sd_r=("r", "std"),
                mean_abs_r=("r", lambda x: np.abs(x).mean()),
                pct_positive=("r", lambda x: (x > 0).mean()))
           .round(3)
           .reindex([f for f in available if f in long_df["feature"].unique()]))
print(summary.to_string())
summary.to_csv(OUTPUT_SUMMARY)
print(f"\nSaved: {OUTPUT_LONG}")
print(f"Saved: {OUTPUT_SUMMARY}")
