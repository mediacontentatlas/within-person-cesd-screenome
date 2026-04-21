"""Grid search over hyperparameters for the severity-crossing label.

Labels: worsening/stable/improving based on crossing absolute CES-D severity
thresholds (minimal < 16, moderate 16-23, severe >= 24).

Models: ElasticNet, XGBoost, LightGBM, SVM.
Feature conditions:
  1. prior_cesd only (1 feature)
  2. base: prior_cesd + behavioral + demographics (21 features)
  3. base + behavioral lag (38 features)
  4. base + behavioral lag + person_mean_cesd (39 features)

Grid spaces match run_personal_sd_experiment.py and run_balanced_label_experiment.py
for fair cross-label comparison. Selection criterion: balanced accuracy on the
validation set. Outputs best_params.yaml; no test-set evaluation (that happens in
bootstrap_ci.py).
"""

import json
import pickle
import warnings
from itertools import product as iproduct
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("models/bootstrap_ci")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = yaml.safe_load(open("configs/classifier.yaml"))
SEV_MINOR = CONFIG["label"].get("sev_minor", 16)
SEV_MOD = CONFIG["label"].get("sev_moderate", 24)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("[1] Loading data...")
X_train = np.load(DATA_DIR / "X_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
pid_train = np.load(DATA_DIR / "pid_train.npy")
pid_val = np.load(DATA_DIR / "pid_val.npy")

with open("models/feature_names.pkl", "rb") as f:
    base_feature_names = pickle.load(f)

prior_train = X_train[:, 0]
prior_val = X_val[:, 0]

# ---------------------------------------------------------------------------
# Severity-crossing labels
# ---------------------------------------------------------------------------
print(f"\n[2] Building severity-crossing labels (minor<{SEV_MINOR}, moderate<{SEV_MOD})...")


def severity(cesd):
    return np.where(cesd < SEV_MINOR, 0, np.where(cesd < SEV_MOD, 1, 2))


def make_sev_crossing_labels(y_delta, prior):
    sb = severity(prior)
    sa = severity(np.clip(prior + y_delta, 0, 60))
    return np.where(sa < sb, 0, np.where(sa > sb, 2, 1))


ytr = make_sev_crossing_labels(y_train, prior_train)
yva = make_sev_crossing_labels(y_val, prior_val)

for split_name, labels in [("Train", ytr), ("Val", yva)]:
    dist = " | ".join(
        f"{['imp','stb','wrs'][i]}={int((labels == i).sum())}" for i in range(3))
    print(f"  {split_name}: {dist}")

# ---------------------------------------------------------------------------
# Build lag features and person_mean_cesd (identical to bootstrap_ci.py)
# ---------------------------------------------------------------------------
print("\n[3] Building lag features and person_mean_cesd...")

feat_cols = base_feature_names
lag_cols_all = [f"lag_{c}" for c in feat_cols] + ["lag_cesd_delta"]

all_df = pd.concat([
    pd.read_csv(DATA_DIR / "train_scaled.csv"),
    pd.read_csv(DATA_DIR / "val_scaled.csv"),
    pd.read_csv(DATA_DIR / "test_scaled.csv"),
]).sort_values(["pid", "period_number"]).reset_index(drop=True)

for col in [c for c in feat_cols if c in all_df.columns]:
    all_df[f"lag_{col}"] = all_df.groupby("pid")[col].shift(1)
for col in feat_cols:
    if f"lag_{col}" not in all_df.columns:
        all_df[f"lag_{col}"] = 0.0
all_df["lag_cesd_delta"] = all_df.groupby("pid")["target_cesd_delta"].shift(1)
all_df[lag_cols_all] = all_df[lag_cols_all].fillna(0)

drop_lags = ["lag_age", "lag_gender_mode_1", "lag_gender_mode_2",
             "lag_prior_cesd", "lag_cesd_delta"]
keep_idx = [i for i, c in enumerate(lag_cols_all) if c not in drop_lags]

lag_tr = all_df[all_df["split"] == "train"][lag_cols_all].values[:, keep_idx]
lag_va = all_df[all_df["split"] == "val"][lag_cols_all].values[:, keep_idx]

# person_mean_cesd from training data only
person_mean_cesd = {}
for pid in np.unique(pid_train):
    person_mean_cesd[pid] = float(prior_train[pid_train == pid].mean())
pop_mean = float(np.mean(list(person_mean_cesd.values())))


def get_pmcesd(pids):
    return np.array([
        person_mean_cesd.get(int(p) if hasattr(p, "item") else p, pop_mean)
        for p in pids
    ]).reshape(-1, 1)


X38_tr = np.hstack([X_train, lag_tr])
X38_va = np.hstack([X_val, lag_va])
X39_tr = np.hstack([X38_tr, get_pmcesd(pid_train)])
X39_va = np.hstack([X38_va, get_pmcesd(pid_val)])

prior_idx = [0]
base_idx = list(range(X_train.shape[1]))

CONDITIONS = {
    "prior_cesd only": (X_train[:, prior_idx], X_val[:, prior_idx]),
    "base (21)": (X_train[:, base_idx], X_val[:, base_idx]),
    "base + behavioral lag (38)": (X38_tr, X38_va),
    "base + behavioral lag + pmcesd (39)": (X39_tr, X39_va),
}

# ---------------------------------------------------------------------------
# Grid search spaces (identical to run_personal_sd_experiment.py)
# ---------------------------------------------------------------------------
EN_CS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
EN_L1S = [0.1, 0.5, 0.9, 0.99]

XGB_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.01, 0.05, 0.1],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

LGB_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [10, 20, 30],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [0.0, 0.1, 1.0],
}
LGB_N_RANDOM = 300

SVM_CS = [0.1, 0.5, 1.0, 5.0, 10.0]
SVM_GAMMAS = [0.0001, 0.001, 0.01, 0.1]
SVM_KERNELS = ["rbf", "linear"]

# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------
print("\n[4] Grid search per model x feature condition...")
print("=" * 80)

classes, counts = np.unique(ytr, return_counts=True)
class_wt = {c: len(ytr) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
xgb_sample_wt = np.array([class_wt[y] for y in ytr])

xgb_keys = list(XGB_GRID.keys())
xgb_combos = list(iproduct(*[XGB_GRID[k] for k in xgb_keys]))

rng_lgb = np.random.RandomState(42)
lgb_keys = list(LGB_GRID.keys())
lgb_all_combos = list(iproduct(*[LGB_GRID[k] for k in lgb_keys]))
lgb_sample_idx = rng_lgb.choice(
    len(lgb_all_combos), size=min(LGB_N_RANDOM, len(lgb_all_combos)), replace=False)
lgb_combos = [lgb_all_combos[i] for i in lgb_sample_idx]

svm_combos = list(iproduct(SVM_CS, SVM_GAMMAS, SVM_KERNELS))

best_params = {}

for cond_name, (Xtr_c, Xva_c) in CONDITIONS.items():
    best_params[cond_name] = {}
    print(f"\n  --- {cond_name} ({Xtr_c.shape[1]} features) ---")

    # ElasticNet
    best_b, best_p = -1, None
    for C in EN_CS:
        for l1r in EN_L1S:
            clf = LogisticRegression(
                penalty="elasticnet", solver="saga", C=C, l1_ratio=l1r,
                class_weight="balanced", max_iter=2000, random_state=42)
            clf.fit(Xtr_c, ytr)
            bacc = balanced_accuracy_score(yva, clf.predict(Xva_c))
            if bacc > best_b:
                best_b, best_p = bacc, {"C": C, "l1_ratio": l1r}
    best_params[cond_name]["ElasticNet"] = best_p
    print(f"    ElasticNet  best={best_p}  val_bacc={best_b:.4f}")

    # XGBoost
    best_b, best_p = -1, None
    for vals in xgb_combos:
        p = dict(zip(xgb_keys, vals))
        clf = XGBClassifier(
            **p, gamma=0, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", use_label_encoder=False,
            random_state=42, verbosity=0)
        clf.fit(Xtr_c, ytr, sample_weight=xgb_sample_wt,
                eval_set=[(Xva_c, yva)], verbose=False)
        bacc = balanced_accuracy_score(yva, clf.predict(Xva_c))
        if bacc > best_b:
            best_b, best_p = bacc, p.copy()
    best_params[cond_name]["XGBoost"] = best_p
    print(f"    XGBoost     best={best_p}  val_bacc={best_b:.4f}")

    # LightGBM
    best_b, best_p = -1, None
    for vals in lgb_combos:
        p = dict(zip(lgb_keys, vals))
        clf = LGBMClassifier(**p, class_weight="balanced", random_state=42, verbose=-1)
        clf.fit(Xtr_c, ytr, eval_set=[(Xva_c, yva)])
        bacc = balanced_accuracy_score(yva, clf.predict(Xva_c))
        if bacc > best_b:
            best_b, best_p = bacc, p.copy()
    best_params[cond_name]["LightGBM"] = best_p
    print(f"    LightGBM    best={best_p}  val_bacc={best_b:.4f}")

    # SVM
    svm_scaler = StandardScaler()
    Xtr_s = svm_scaler.fit_transform(Xtr_c)
    Xva_s = svm_scaler.transform(Xva_c)
    best_b, best_p = -1, None
    for C, gamma, kernel in svm_combos:
        clf = SVC(C=C, gamma=gamma, kernel=kernel, class_weight="balanced",
                  probability=True, random_state=42)
        clf.fit(Xtr_s, ytr)
        bacc = balanced_accuracy_score(yva, clf.predict(Xva_s))
        if bacc > best_b:
            best_b, best_p = bacc, {"C": C, "gamma": gamma, "kernel": kernel}
    best_params[cond_name]["SVM"] = best_p
    print(f"    SVM         best={best_p}  val_bacc={best_b:.4f}")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_path = OUTPUT_DIR / "sev_crossing_best_params.yaml"
with open(out_path, "w") as f:
    yaml.dump(best_params, f, default_flow_style=False)

print(f"\n[5] Saved best_params to {out_path}")

