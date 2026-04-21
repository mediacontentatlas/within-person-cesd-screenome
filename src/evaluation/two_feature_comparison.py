"""Two-feature vs. full 39-feature XGBoost comparison under severity crossing.

The two-feature model uses only the most recently available
CES-D score and each person's typical symptom level (person-mean CES-D). Its
hyperparameters are grid-searched on the validation set using the same search
space as the full ablation. Results are compared against the
39-feature XGBoost predictions.
"""

import json
import warnings
from itertools import product as iproduct
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             roc_auc_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_DIR = Path("data/processed")
PRED_DIR = Path("models/bootstrap_ci/predictions")
OUTPUT_DIR = PRED_DIR
N_BOOT = 1000
SEED = 42

# ---------------------------------------------------------------------------
# Load data + labels + person-mean CES-D
# ---------------------------------------------------------------------------
X_train = np.load(DATA_DIR / "X_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
y_test = np.load(DATA_DIR / "y_test.npy")
pid_train = np.load(DATA_DIR / "pid_train.npy")
pid_val = np.load(DATA_DIR / "pid_val.npy")
pid_test = np.load(DATA_DIR / "pid_test.npy")

prior_tr = X_train[:, 0]
prior_va = X_val[:, 0]
prior_te = X_test[:, 0]

person_mean = {}
for pid in np.unique(pid_train):
    person_mean[pid] = float(prior_tr[pid_train == pid].mean())
pop_mean = float(np.mean(list(person_mean.values())))


def pm(pids):
    return np.array([
        person_mean.get(int(p) if hasattr(p, "item") else p, pop_mean)
        for p in pids
    ])


SEV_MINOR, SEV_MOD = 16, 24


def severity(c):
    return np.where(c < SEV_MINOR, 0, np.where(c < SEV_MOD, 1, 2))


def make_sev_crossing_labels(y_delta, prior):
    return np.where(severity(np.clip(prior + y_delta, 0, 60)) < severity(prior), 0,
                    np.where(severity(np.clip(prior + y_delta, 0, 60)) > severity(prior), 2, 1))


ytr = make_sev_crossing_labels(y_train, prior_tr)
yva = make_sev_crossing_labels(y_val, prior_va)
yte = make_sev_crossing_labels(y_test, prior_te)

X2_tr = np.column_stack([prior_tr, pm(pid_train)])
X2_va = np.column_stack([prior_va, pm(pid_val)])
X2_te = np.column_stack([prior_te, pm(pid_test)])

# ---------------------------------------------------------------------------
# Grid search on val, same grid as run_personal_sd_experiment.py
# ---------------------------------------------------------------------------
XGB_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.01, 0.05, 0.1],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

classes, counts = np.unique(ytr, return_counts=True)
cw = {c: len(ytr) / (len(classes) * k) for c, k in zip(classes, counts)}
sw = np.array([cw[y] for y in ytr])

xgb_keys = list(XGB_GRID.keys())
best_auc, best_p = -1.0, None
for vals in iproduct(*[XGB_GRID[k] for k in xgb_keys]):
    p = dict(zip(xgb_keys, vals))
    clf = XGBClassifier(**p, gamma=0, objective="multi:softprob", num_class=3,
                        eval_metric="mlogloss", use_label_encoder=False,
                        random_state=SEED, verbosity=0)
    clf.fit(X2_tr, ytr, sample_weight=sw, eval_set=[(X2_va, yva)], verbose=False)
    proba_va = clf.predict_proba(X2_va)
    try:
        auc = roc_auc_score(yva, proba_va, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    if auc > best_auc:
        best_auc, best_p = auc, p

print(f"2-feature best params (val AUC = {best_auc:.3f}): {best_p}")

# ---------------------------------------------------------------------------
# Refit with best params, score on test
# ---------------------------------------------------------------------------
clf = XGBClassifier(**best_p, gamma=0, objective="multi:softprob", num_class=3,
                    eval_metric="mlogloss", use_label_encoder=False,
                    random_state=SEED, verbosity=0)
clf.fit(X2_tr, ytr, sample_weight=sw, eval_set=[(X2_va, yva)], verbose=False)
y_pred_2 = clf.predict(X2_te)
y_proba_2 = clf.predict_proba(X2_te)

np.save(OUTPUT_DIR / "sev_crossing__2feat__XGBoost_y_pred.npy", y_pred_2)
np.save(OUTPUT_DIR / "sev_crossing__2feat__XGBoost_y_proba.npy", y_proba_2)
with open(OUTPUT_DIR / "sev_crossing__2feat__XGBoost_best_params.yaml", "w") as f:
    yaml.dump(best_p, f)

y_pred_39 = np.load(OUTPUT_DIR / "sev_crossing__base39__XGBoost_y_pred.npy")
y_proba_39 = np.load(OUTPUT_DIR / "sev_crossing__base39__XGBoost_y_proba.npy")

# ---------------------------------------------------------------------------
# Point estimates + bootstrap CIs (same seed=42 resample matrix)
# ---------------------------------------------------------------------------
rng = np.random.RandomState(SEED)
boot_idx = rng.choice(len(yte), size=(N_BOOT, len(yte)), replace=True)


def metrics(yt, yp, ypr):
    bacc = balanced_accuracy_score(yt, yp)
    try:
        auc = roc_auc_score(yt, ypr, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    n_w = (yt == 2).sum()
    n_pw = (yp == 2).sum()
    sw_ = float((yp[yt == 2] == 2).sum()) / max(n_w, 1)
    pv = float(((yp == 2) & (yt == 2)).sum()) / max(n_pw, 1)
    return auc, bacc, sw_, pv


def boot_cis(yt, yp, ypr):
    aucs, baccs, sws, ppvs = [], [], [], []
    for idx in boot_idx:
        ytb, ypb, yprb = yt[idx], yp[idx], ypr[idx]
        if len(np.unique(ytb)) < 3:
            continue
        baccs.append(balanced_accuracy_score(ytb, ypb))
        try:
            aucs.append(roc_auc_score(ytb, yprb, multi_class="ovr", average="macro"))
        except Exception:
            pass
        n_w = (ytb == 2).sum()
        if n_w > 0:
            sws.append(float((ypb[ytb == 2] == 2).sum()) / n_w)
        n_pw = (ypb == 2).sum()
        if n_pw > 0:
            ppvs.append(float(((ypb == 2) & (ytb == 2)).sum()) / n_pw)
    return {
        "AUC": np.percentile(aucs, [2.5, 97.5]),
        "BalAcc": np.percentile(baccs, [2.5, 97.5]),
        "SensW": np.percentile(sws, [2.5, 97.5]),
        "PPV": np.percentile(ppvs, [2.5, 97.5]),
    }


rows = []
for label, yp, ypr in [("2-feature", y_pred_2, y_proba_2),
                       ("39-feature", y_pred_39, y_proba_39)]:
    auc, bacc, sw_, pv = metrics(yte, yp, ypr)
    ci = boot_cis(yte, yp, ypr)
    rows.append({"model": label,
                 "AUC": round(auc, 3), "AUC_lo": round(ci["AUC"][0], 3), "AUC_hi": round(ci["AUC"][1], 3),
                 "BalAcc": round(bacc, 3), "BalAcc_lo": round(ci["BalAcc"][0], 3), "BalAcc_hi": round(ci["BalAcc"][1], 3),
                 "SensW": round(sw_, 3), "SensW_lo": round(ci["SensW"][0], 3), "SensW_hi": round(ci["SensW"][1], 3),
                 "PPV": round(pv, 3), "PPV_lo": round(ci["PPV"][0], 3), "PPV_hi": round(ci["PPV"][1], 3)})

# Agreement
agree = (y_pred_2 == y_pred_39).mean()
agree_boot = [(y_pred_2[idx] == y_pred_39[idx]).mean() for idx in boot_idx]
agree_ci = np.percentile(agree_boot, [2.5, 97.5])

print()
print(pd.DataFrame(rows).to_string(index=False))
print()
print(f"Overall prediction agreement: {agree:.3f}  "
      f"[{agree_ci[0]:.3f}, {agree_ci[1]:.3f}]  ({int((y_pred_2 == y_pred_39).sum())}/{len(yte)})")
for cl, nm in [(0, "improving"), (1, "stable"), (2, "worsening")]:
    m = yte == cl
    print(f"  agreement within true {nm:9s} (n={int(m.sum())}): "
          f"{(y_pred_2[m] == y_pred_39[m]).mean():.3f}")

cross = pd.crosstab(pd.Series(y_pred_2, name="2-feat"),
                    pd.Series(y_pred_39, name="39-feat"))
print("\nPrediction cross-tab (2-feat rows x 39-feat cols):")
print(cross)

pd.DataFrame(rows).to_csv(OUTPUT_DIR / "two_feature_comparison.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR / 'two_feature_comparison.csv'}")
