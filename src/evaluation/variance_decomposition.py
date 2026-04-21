"""ICC variance decomposition and descriptive trajectory statistics.
  - ICC(CES-D level)  = between-person variance / total variance
  - ICC(CES-D change) = between-person variance of period-to-period delta / total
  - Proportion of participants scoring >= 16 at least once
  - Proportion crossing the clinical threshold >= 2 times (either direction)
  - Proportion with >= 5-point change between consecutive assessments
  - Mean / range of within-person CES-D SD

ICC is computed from a one-way random-effects decomposition fit via
statsmodels.MixedLM. This matches the Shrout-Fleiss ICC(1,1) definition:
sigma_b^2 / (sigma_b^2 + sigma_w^2).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA_DIR = Path("data/processed")
CLINICAL_THRESHOLD = 16
MIN_CONSECUTIVE_CHANGE = 5

# ---------------------------------------------------------------------------
# Load pooled CES-D observations across train+val+test
# ---------------------------------------------------------------------------
frames = [pd.read_csv(DATA_DIR / f"{split}_scaled.csv")
          for split in ["train", "val", "test"]]
df = pd.concat(frames).sort_values(["pid", "period_number"]).reset_index(drop=True)
df = df[["pid", "period_number", "prior_cesd", "target_cesd_delta"]].copy()
df["post_cesd"] = np.clip(df["prior_cesd"] + df["target_cesd_delta"], 0, 60)

n_participants = df["pid"].nunique()
n_obs = len(df)
print(f"Pooled observations: n = {n_obs}, participants = {n_participants}")

# ---------------------------------------------------------------------------
# ICC(level): CES-D score across all available assessments per participant
# ---------------------------------------------------------------------------
# Each row has a prior_cesd observation; append the final post_cesd so that
# the last observation per participant is not lost.
last_rows = df.sort_values(["pid", "period_number"]).groupby("pid").tail(1)
level_df = pd.concat([
    df[["pid", "period_number", "prior_cesd"]].rename(columns={"prior_cesd": "cesd"}),
    last_rows[["pid", "period_number", "post_cesd"]].rename(columns={"post_cesd": "cesd"}),
]).sort_values(["pid", "period_number"]).reset_index(drop=True)

model_level = smf.mixedlm("cesd ~ 1", level_df, groups=level_df["pid"]).fit(reml=True)
sigma_b2 = float(model_level.cov_re.iloc[0, 0])
sigma_w2 = float(model_level.scale)
icc_level = sigma_b2 / (sigma_b2 + sigma_w2)
print(f"\nICC (CES-D level):  between={sigma_b2:.3f}  within={sigma_w2:.3f}  ICC={icc_level:.3f}")

# ---------------------------------------------------------------------------
# ICC(change): period-to-period delta
# ---------------------------------------------------------------------------
change_df = df[["pid", "period_number", "target_cesd_delta"]].dropna()
model_change = smf.mixedlm("target_cesd_delta ~ 1", change_df,
                           groups=change_df["pid"]).fit(reml=True)
sigma_b2_c = float(model_change.cov_re.iloc[0, 0])
sigma_w2_c = float(model_change.scale)
icc_change = sigma_b2_c / (sigma_b2_c + sigma_w2_c)
print(f"ICC (CES-D change): between={sigma_b2_c:.3f}  within={sigma_w2_c:.3f}  ICC={icc_change:.3f}")

# ---------------------------------------------------------------------------
# Descriptive trajectory statistics
# ---------------------------------------------------------------------------
pid_stats = level_df.groupby("pid").agg(
    n=("cesd", "size"),
    cesd_mean=("cesd", "mean"),
    cesd_sd=("cesd", lambda x: x.std(ddof=1) if len(x) > 1 else 0.0),
    cesd_max=("cesd", "max"),
)

# Proportion scoring >= 16 at least once
ever_above = (pid_stats["cesd_max"] >= CLINICAL_THRESHOLD).mean()
print(f"\n% scoring >= {CLINICAL_THRESHOLD} at least once: {ever_above * 100:.1f}% "
      f"(N = {int((pid_stats['cesd_max'] >= CLINICAL_THRESHOLD).sum())})")

# Proportion crossing the clinical threshold >= 2 times (either direction)
def threshold_crossings(g):
    seq = g.sort_values("period_number")["cesd"].values
    above = seq >= CLINICAL_THRESHOLD
    return int(np.sum(np.diff(above.astype(int)) != 0))

crossings = level_df.groupby("pid").apply(threshold_crossings, include_groups=False)
twice_or_more = (crossings >= 2).mean()
print(f"% crossing threshold >= 2 times:               {twice_or_more * 100:.1f}% "
      f"(N = {int((crossings >= 2).sum())})")

# Proportion with >= 5-point change between consecutive assessments
df["abs_delta"] = df["target_cesd_delta"].abs()
ever_big_change = (df.groupby("pid")["abs_delta"].max() >= MIN_CONSECUTIVE_CHANGE).mean()
print(f"% with >= {MIN_CONSECUTIVE_CHANGE}-point change between assessments: "
      f"{ever_big_change * 100:.1f}% "
      f"(N = {int((df.groupby('pid')['abs_delta'].max() >= MIN_CONSECUTIVE_CHANGE).sum())})")

# Within-person SD: mean and range
sd_by_pid = pid_stats[pid_stats["n"] >= 2]["cesd_sd"]
print(f"Within-person CES-D SD:  mean = {sd_by_pid.mean():.2f}  "
      f"range = [{sd_by_pid.min():.2f}, {sd_by_pid.max():.2f}]")
