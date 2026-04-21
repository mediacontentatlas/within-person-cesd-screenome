"""Select participants with best and worst worsening detection for trajectory display.

Uses the 39-feature XGBoost predictions for severity crossing.
Per-participant metrics are computed on the held-out test set only:

  worsening sensitivity = |TP| / |true worsening| within this participant's
                          test-set rows. Undefined for participants with zero
                          true worsening periods (excluded from both top and
                          bottom candidates).

Top 5: participants with perfect worsening sensitivity (1.0), ranked by the
  ratio of mean P(worsening) at true worsening periods to mean P(worsening) at
  non-worsening periods. Highest ratios = clearest contrast between correct
  high-confidence worsening predictions and low-confidence non-worsening
  predictions.

Bottom 5: participants with zero worsening sensitivity (0.0), ranked by mean
  P(worsening) at true worsening periods, ascending. Lowest mean = least
  model confidence on episodes that were missed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed")
PRED_DIR = Path("models/bootstrap_ci/predictions")
OUTPUT_PATH = Path("models/bootstrap_ci/trajectory_selection.csv")

ts = (pd.read_csv(DATA_DIR / "test_scaled.csv")
        .sort_values(["pid", "period_number"])
        .reset_index(drop=True))
y_true = np.load(PRED_DIR / "sev_crossing_y_true.npy")
y_pred = np.load(PRED_DIR / "sev_crossing__base39__XGBoost_y_pred.npy")
y_proba = np.load(PRED_DIR / "sev_crossing__base39__XGBoost_y_proba.npy")
p_worsening = y_proba[:, 2]

ts["y_true"] = y_true
ts["y_pred"] = y_pred
ts["p_worsening"] = p_worsening

rows = []
for pid, g in ts.groupby("pid"):
    n_wrs_true = int((g["y_true"] == 2).sum())
    n_non_wrs = int((g["y_true"] != 2).sum())
    if n_wrs_true == 0:
        continue  # no true worsening period, excluded from both lists
    n_tp = int(((g["y_pred"] == 2) & (g["y_true"] == 2)).sum())
    sens_w = n_tp / n_wrs_true
    p_w_at_wrs = float(g.loc[g["y_true"] == 2, "p_worsening"].mean())
    p_w_at_non = (float(g.loc[g["y_true"] != 2, "p_worsening"].mean())
                  if n_non_wrs > 0 else float("nan"))
    ratio = p_w_at_wrs / p_w_at_non if p_w_at_non and p_w_at_non > 0 else float("nan")
    rows.append({
        "pid": pid, "n_obs": len(g),
        "n_true_worsening": n_wrs_true, "n_true_non_worsening": n_non_wrs,
        "n_tp": n_tp, "sens_w": round(sens_w, 3),
        "p_worsening_at_worsening": round(p_w_at_wrs, 3),
        "p_worsening_at_non_worsening": round(p_w_at_non, 3)
            if not np.isnan(p_w_at_non) else None,
        "contrast_ratio": round(ratio, 3) if not np.isnan(ratio) else None,
    })

per_pid = pd.DataFrame(rows)

# Top 5: sens_w == 1.0, ranked by descending contrast_ratio
top = (per_pid[per_pid["sens_w"] == 1.0]
       .sort_values("contrast_ratio", ascending=False, na_position="last")
       .head(5)
       .assign(group="top"))

# Bottom 5: sens_w == 0.0, ranked by ascending p_worsening_at_worsening
bottom = (per_pid[per_pid["sens_w"] == 0.0]
          .sort_values("p_worsening_at_worsening", ascending=True)
          .head(5)
          .assign(group="bottom"))

selected = pd.concat([top, bottom]).reset_index(drop=True)
print("Top 5 (perfect worsening sensitivity, highest contrast ratio):")
print(top.to_string(index=False))
print("\nBottom 5 (zero worsening sensitivity, lowest model confidence at worsening):")
print(bottom.to_string(index=False))

selected.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved: {OUTPUT_PATH}")
