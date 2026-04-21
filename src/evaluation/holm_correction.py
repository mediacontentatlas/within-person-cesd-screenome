"""Apply Holm-Bonferroni correction to paired-bootstrap p-values. paired-bootstrap ΔAUC p-values from bootstrap_ci.py output and applies
Holm correction over the three-test family comprising the step-(4) transition
(base + behavioral lag -> base + behavioral lag + pmcesd) for the best-performing
model per label operationalization:

  severity crossing       -> XGBoost
  personalized threshold  -> ElasticNet
  balanced tercile        -> LightGBM

"""

from pathlib import Path

import numpy as np
import pandas as pd

PAIRED_PATH = Path("models/bootstrap_ci/paired_tests.csv")
OUTPUT_PATH = Path("models/bootstrap_ci/holm_corrected_step4.csv")

BEST_MODEL = {
    "sev_crossing": "XGBoost",
    "personal_sd": "ElasticNet",
    "balanced_tercile": "LightGBM",
}
STEP4_FROM = "base + behavioral lag (38)"
STEP4_TO = "base + behavioral lag + pmcesd (39)"


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Return Holm-Bonferroni corrected p-values (same order as input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        v = min(1.0, p[i] * (m - k))
        running = max(running, v)
        out[i] = running
    return out


pt = pd.read_csv(PAIRED_PATH)
mask = (
    (pt["cond_from"] == STEP4_FROM)
    & (pt["cond_to"] == STEP4_TO)
    & pt.apply(lambda r: r["model"] == BEST_MODEL.get(r["label"]), axis=1)
)
step4 = pt[mask].copy().reset_index(drop=True)

step4["AUC_pval_holm"] = holm_bonferroni(step4["AUC_pval"].values).round(4)
step4["significant_holm_05"] = step4["AUC_pval_holm"] < 0.05

cols = ["label", "model", "AUC_diff", "AUC_diff_lo", "AUC_diff_hi",
        "AUC_pval", "AUC_pval_holm", "significant_holm_05"]
print(step4[cols].to_string(index=False))

step4[cols].to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved: {OUTPUT_PATH}")
