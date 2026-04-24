"""Subgroup performance disaggregation for the severity crossing XGBoost model.

Computes AUC, balanced accuracy, worsening-class sensitivity, and worsening-class
PPV on the held-out test set within demographic subgroups. Bootstrap 95% CIs
(1,000 observation-level resamples, seed = 42, percentile method) are computed
within each subgroup independently. No refitting, subgroup-specific training,
or threshold tuning is performed; predictions are the canonical XGBoost output.

Subgroup axes:
  - Sex: Female, Male ("Other" gender excluded from between-group comparison)
  - Race: White-only vs Non-White (aggregates minority race/multiracial)
  - Ethnicity: Non-Hispanic vs Hispanic/Latinx
  - Age tercile: split at sample's 33rd and 67th percentiles
  - Household income: <$25k, $25k-99k, >=$100k ("Prefer not to answer" excluded)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

SEED = 42
N_BOOT = 1000

DATA_DIR = Path("data/processed")
DEMO_PATH = Path("data/demographics_anon.csv")
PRED_DIR = Path("models/bootstrap_ci/predictions")
OUT_PATH = Path("models/bootstrap_ci/subgroup_performance.csv")

RACE_COLS = ["white_mode", "black_mode", "asian_mode",
             "nativeam_mode", "pacificis_mode", "other_mode"]
INCOME_MAP = {
    1: "<$25k", 2: "<$25k",
    3: "$25k-99k", 4: "$25k-99k", 5: "$25k-99k", 6: "$25k-99k", 7: "$25k-99k",
    8: ">=$100k", 9: ">=$100k", 10: ">=$100k",
    11: None, 12: None,  # Prefer not to answer / Don't know
}

# ---------------------------------------------------------------------------
# Load demographics and map to subgroup labels
# ---------------------------------------------------------------------------
demo = pd.read_csv(DEMO_PATH).rename(columns={"pid": "internal_id", "w5": "pid"})
demo = demo.drop_duplicates(subset="pid", keep="first")
demo[RACE_COLS] = demo[RACE_COLS].fillna(0)

demo["sex"] = demo["gender_mode"].map({1: "Male", 2: "Female", 3: "Other"})
demo["race"] = np.where(
    (demo["white_mode"] == 1) & (demo[RACE_COLS].sum(axis=1) == 1),
    "White", "Non-White",
)
demo["hispanic"] = demo["hispanic_mode"].map({1: "Hispanic", 2: "Non-Hispanic"})
demo["income"] = demo["income_mode"].map(INCOME_MAP)

# Age terciles from the study sample
pid_train = np.load(DATA_DIR / "pid_train.npy")
pid_val = np.load(DATA_DIR / "pid_val.npy")
pid_test = np.load(DATA_DIR / "pid_test.npy")
study_pids = set(np.concatenate([pid_train, pid_val, pid_test]).tolist())
age_in_study = demo.loc[demo["pid"].isin(study_pids), "age_mode"]
age_cuts = age_in_study.quantile([1/3, 2/3]).values.tolist()
demo["age_tercile"] = pd.cut(
    demo["age_mode"],
    bins=[0, age_cuts[0], age_cuts[1], 200],
    labels=[f"Younger (20-{int(age_cuts[0])})",
            f"Middle ({int(age_cuts[0])}-{int(age_cuts[1])})",
            f"Older ({int(age_cuts[1])}+)"],
    include_lowest=True,
)

# ---------------------------------------------------------------------------
# Load canonical test predictions and join demographics
# ---------------------------------------------------------------------------
y_true = np.load(PRED_DIR / "sev_crossing_y_true.npy")
y_pred = np.load(PRED_DIR / "sev_crossing__base39__XGBoost_y_pred.npy")
y_proba = np.load(PRED_DIR / "sev_crossing__base39__XGBoost_y_proba.npy")

test_df = pd.DataFrame({
    "pid": pid_test,
    "y_true": y_true,
    "y_pred": y_pred,
    "p0": y_proba[:, 0], "p1": y_proba[:, 1], "p2": y_proba[:, 2],
})
test_df = test_df.merge(
    demo[["pid", "sex", "race", "hispanic", "age_tercile", "income"]],
    on="pid", how="left",
)

print(f"Test observations: {len(test_df)} across {test_df['pid'].nunique()} participants")


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def compute_metrics(sub):
    yt = sub["y_true"].values
    yp = sub["y_pred"].values
    ypr = sub[["p0", "p1", "p2"]].values
    bacc = balanced_accuracy_score(yt, yp)
    try:
        auc = roc_auc_score(yt, ypr, multi_class="ovr", average="macro") \
            if len(np.unique(yt)) == 3 else float("nan")
    except Exception:
        auc = float("nan")
    n_w = (yt == 2).sum()
    n_pw = (yp == 2).sum()
    sensw = float((yp[yt == 2] == 2).sum()) / max(n_w, 1)
    ppv = (float(((yp == 2) & (yt == 2)).sum()) / max(n_pw, 1)
           if n_pw > 0 else float("nan"))
    return {
        "n_obs": len(sub),
        "n_pid": sub["pid"].nunique(),
        "n_worsening": int(n_w),
        "AUC": auc, "BalAcc": bacc, "SensW": sensw, "PPV": ppv,
    }


def bootstrap_ci(sub, rng, n_boot=N_BOOT):
    n = len(sub)
    boot_idx = rng.choice(n, size=(n_boot, n), replace=True)
    acc = {k: [] for k in ["AUC", "BalAcc", "SensW", "PPV"]}
    for idx in boot_idx:
        bsub = sub.iloc[idx]
        yt = bsub["y_true"].values
        yp = bsub["y_pred"].values
        ypr = bsub[["p0", "p1", "p2"]].values
        if len(np.unique(yt)) < 3:
            continue
        acc["BalAcc"].append(balanced_accuracy_score(yt, yp))
        try:
            acc["AUC"].append(roc_auc_score(yt, ypr, multi_class="ovr", average="macro"))
        except Exception:
            pass
        n_w = (yt == 2).sum()
        if n_w > 0:
            acc["SensW"].append(float((yp[yt == 2] == 2).sum()) / n_w)
        n_pw = (yp == 2).sum()
        if n_pw > 0:
            acc["PPV"].append(float(((yp == 2) & (yt == 2)).sum()) / n_pw)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            if len(v) >= 20 else (float("nan"), float("nan"))
            for k, v in acc.items()}


# ---------------------------------------------------------------------------
# Run for each subgroup
# ---------------------------------------------------------------------------
SUBGROUPS = [
    ("Overall", None, ["All"]),
    ("Sex", "sex", ["Female", "Male"]),
    ("Race", "race", ["White", "Non-White"]),
    ("Hispanic ethnicity", "hispanic", ["Non-Hispanic", "Hispanic"]),
    ("Age tercile", "age_tercile", list(demo["age_tercile"].cat.categories)),
    ("Household income", "income", ["<$25k", "$25k-99k", ">=$100k"]),
]

rng = np.random.RandomState(SEED)
rows = []
for axis_label, col, groups in SUBGROUPS:
    for grp in groups:
        sub = test_df if col is None else test_df[test_df[col] == grp].dropna(subset=["y_true"])
        if len(sub) == 0:
            continue
        m = compute_metrics(sub)
        ci = bootstrap_ci(sub, rng)
        rows.append({
            "subgroup_axis": axis_label, "group": grp,
            **m,
            "AUC_lo": ci["AUC"][0], "AUC_hi": ci["AUC"][1],
            "BalAcc_lo": ci["BalAcc"][0], "BalAcc_hi": ci["BalAcc"][1],
            "SensW_lo": ci["SensW"][0], "SensW_hi": ci["SensW"][1],
            "PPV_lo": ci["PPV"][0], "PPV_hi": ci["PPV"][1],
        })

out = pd.DataFrame(rows)
for col in ["AUC", "BalAcc", "SensW", "PPV"]:
    out[col] = out[col].round(3)
    out[f"{col}_lo"] = out[f"{col}_lo"].round(3)
    out[f"{col}_hi"] = out[f"{col}_hi"].round(3)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_PATH, index=False)

# Pretty print to console
print()
print(f"{'Axis':22s} {'Group':22s} {'N':>4s} {'n_obs':>6s} {'n_wrs':>6s}  "
      f"{'AUC':>19s}  {'BalAcc':>19s}  {'SensW':>19s}  {'PPV':>19s}")
for _, r in out.iterrows():
    print(f"{r['subgroup_axis']:22s} {str(r['group']):22s} {r['n_pid']:>4d} "
          f"{r['n_obs']:>6d} {r['n_worsening']:>6d}  "
          f"{r['AUC']:.3f} ({r['AUC_lo']:.3f}, {r['AUC_hi']:.3f})  "
          f"{r['BalAcc']:.3f} ({r['BalAcc_lo']:.3f}, {r['BalAcc_hi']:.3f})  "
          f"{r['SensW']:.3f} ({r['SensW_lo']:.3f}, {r['SensW_hi']:.3f})  "
          f"{r['PPV']:.3f} ({r['PPV_lo']:.3f}, {r['PPV_hi']:.3f})")
print(f"\nSaved: {OUT_PATH}")
