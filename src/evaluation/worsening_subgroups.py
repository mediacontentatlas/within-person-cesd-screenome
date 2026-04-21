"""Detection rate by worsening subgroup for the severity crossing label.

Of the 37 worsening episodes in the held-out test set, 8
involved transitions from moderate (CES-D 16-23) to severe (CES-D >= 24); 9
from minimal (<16) directly to severe; 20 from minimal to moderate. Each row
reports the subgroup detection rate under the XGBoost model at each
of the four cumulative feature conditions.

Reads predictions from models/bootstrap_ci/predictions/; writes
worsening_subgroups.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed")
PRED_DIR = Path("models/bootstrap_ci/predictions")
OUTPUT_PATH = Path("models/bootstrap_ci/worsening_subgroups.csv")

SEV_MINOR = 16
SEV_MOD = 24
CONDITIONS = [
    ("prior", "prior CES-D only (1)"),
    ("base21", "base features (21)"),
    ("base38", "base + behavioral lag (38)"),
    ("base39", "base + behavioral lag + person-mean CES-D (39)"),
]

# Align test_scaled ordering with the predictions (same sort applied at training)
ts = (pd.read_csv(DATA_DIR / "test_scaled.csv")
        .sort_values(["pid", "period_number"])
        .reset_index(drop=True))
prior = ts["prior_cesd"].values
delta = ts["target_cesd_delta"].values
post = np.clip(prior + delta, 0, 60)

y_true = np.load(PRED_DIR / "sev_crossing_y_true.npy")
assert len(y_true) == len(ts)

subgroups = {
    "Minimal -> moderate (<16 -> 16-23)":
        (prior < SEV_MINOR) & (post >= SEV_MINOR) & (post < SEV_MOD),
    "Minimal -> severe (<16 -> 24+)":
        (prior < SEV_MINOR) & (post >= SEV_MOD),
    "Moderate -> severe (16-23 -> 24+)":
        (prior >= SEV_MINOR) & (prior < SEV_MOD) & (post >= SEV_MOD),
    "All worsening (overall)": (y_true == 2),
}

rows = []
header = f"{'subgroup':42s}  N  | " + "  ".join(f"{c[0]:>7s}" for c in CONDITIONS)
print(header)
print("-" * len(header))

for name, mask in subgroups.items():
    n = int(mask.sum())
    cells = []
    for slug, label in CONDITIONS:
        y_pred = np.load(PRED_DIR / f"sev_crossing__{slug}__XGBoost_y_pred.npy")
        k = int((y_pred[mask] == 2).sum())
        cells.append(f"{k}/{n}" if n else "-")
        rows.append({
            "subgroup": name, "condition": label,
            "n_subgroup": n, "n_detected": k,
            "detection_rate": round(k / n, 3) if n else None,
        })
    print(f"{name:42s}  {n:>2d} | " + "  ".join(f"{c:>7s}" for c in cells))

pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved: {OUTPUT_PATH}")
