"""Deployment scenario evaluation — severity crossing label.

Evaluates the 39-feature model under four conditions that vary what
information is available at prediction time:

  1. Full model         — known person, current assessment
  2. Cold start         — new person (leave-group-out CV, 5×5 folds)
  3. Stale 4 weeks      — known person, 4-week-old CES-D
  4. Stale 8 weeks      — known person, 8-week-old CES-D

All scenarios use the severity-crossing label and the same 39-feature XGBoost
(+ LightGBM, SVM, ElasticNet) model trained on the full training set; rows
differ only in what test-time inputs are available. Cold start uses repeated
leave-group-out CV with person_mean_cesd set to the population mean for
held-out participants.

Outputs:
  - models/deployment_scenarios/deployment_results.csv
  - models/deployment_scenarios/deployment_bootstrap_ci.csv
  - models/deployment_scenarios/cold_start_fold_results.csv
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

SEED = 42
BOOTSTRAP_N = 1000
COLD_START_REPEATS = 5
COLD_START_FOLDS = 5
MODEL_NAMES = ["ElasticNet", "XGBoost", "LightGBM", "SVM"]

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("models/deployment_scenarios")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================================
# Load data + build 39-feature matrices (identical to bootstrap_ci.py)
# ======================================================================
print("[1] Loading data...")
X_train = np.load(DATA_DIR / "X_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
y_test = np.load(DATA_DIR / "y_test.npy")
pid_train = np.load(DATA_DIR / "pid_train.npy")
pid_val = np.load(DATA_DIR / "pid_val.npy")
pid_test = np.load(DATA_DIR / "pid_test.npy")

with open("models/feature_names.pkl", "rb") as f:
    base_feature_names = pickle.load(f)

prior_train = X_train[:, 0]
prior_val = X_val[:, 0]
prior_test = X_test[:, 0]
prior_cesd_idx = 0

print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ======================================================================
# Build lag features + person_mean_cesd
# ======================================================================
print("\n[2] Building lag features + person_mean_cesd...")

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
lag_te = all_df[all_df["split"] == "test"][lag_cols_all].values[:, keep_idx]

pmcesd_path = Path("models/sev_crossing/xgboost/person_mean_cesd.json")
if pmcesd_path.exists():
    with open(pmcesd_path) as f:
        pmcesd_raw = json.load(f)
    person_mean_cesd = {int(k) if k.isdigit() else k: v for k, v in pmcesd_raw.items()}
else:
    person_mean_cesd = {pid: float(prior_train[pid_train == pid].mean())
                        for pid in np.unique(pid_train)}

pop_mean_cesd = float(np.mean(list(person_mean_cesd.values())))


def get_pmcesd(pids):
    return np.array([
        person_mean_cesd.get(int(p) if hasattr(p, "item") else p, pop_mean_cesd)
        for p in pids
    ]).reshape(-1, 1)


X39_tr = np.hstack([X_train, lag_tr, get_pmcesd(pid_train)])
X39_va = np.hstack([X_val, lag_va, get_pmcesd(pid_val)])
X39_te = np.hstack([X_test, lag_te, get_pmcesd(pid_test)])

# ======================================================================
# Severity-crossing labels
# ======================================================================
print("\n[3] Building severity-crossing labels...")
CONFIG = yaml.safe_load(open("configs/classifier.yaml"))
SEV_MINOR = CONFIG["label"].get("sev_minor", 16)
SEV_MOD = CONFIG["label"].get("sev_moderate", 24)


def severity(cesd):
    return np.where(cesd < SEV_MINOR, 0, np.where(cesd < SEV_MOD, 1, 2))


def make_labels(y_delta, prior):
    sb = severity(prior)
    sa = severity(np.clip(prior + y_delta, 0, 60))
    return np.where(sa < sb, 0, np.where(sa > sb, 2, 1))


y_tr = make_labels(y_train, prior_train)
y_va = make_labels(y_val, prior_val)
y_te = make_labels(y_test, prior_test)

classes, counts = np.unique(y_tr, return_counts=True)
class_wt = {c: len(y_tr) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}

# ======================================================================
# Stale CES-D values for test set
# ======================================================================
print("\n[4] Computing stale CES-D values...")
full_sorted = all_df.sort_values(["pid", "period_number"]).copy()
full_sorted["stale_1"] = full_sorted.groupby("pid")["prior_cesd"].shift(1)
full_sorted["stale_2"] = full_sorted.groupby("pid")["prior_cesd"].shift(2)
test_stale = full_sorted[full_sorted["split"] == "test"].copy()
stale_1_test = test_stale["stale_1"].fillna(test_stale["prior_cesd"]).values
stale_2_test = test_stale["stale_2"].fillna(test_stale["prior_cesd"]).values

X39_te_stale4 = X39_te.copy()
X39_te_stale4[:, prior_cesd_idx] = stale_1_test
X39_te_stale8 = X39_te.copy()
X39_te_stale8[:, prior_cesd_idx] = stale_2_test

# ======================================================================
# Best params + helpers
# ======================================================================
with open("models/bootstrap_ci/sev_crossing_best_params.yaml") as f:
    all_params = yaml.safe_load(f)
params_39 = all_params["base + behavioral lag + pmcesd (39)"]


def train_and_predict(model_name, bp, Xtr, Xva, Xte, ytr, yva, cw):
    if model_name == "ElasticNet":
        clf = LogisticRegression(penalty="elasticnet", solver="saga", C=bp["C"],
                                 l1_ratio=bp["l1_ratio"], class_weight="balanced",
                                 max_iter=2000, random_state=42)
        clf.fit(Xtr, ytr)
        return clf.predict(Xte), clf.predict_proba(Xte)
    elif model_name == "XGBoost":
        sw = np.array([cw[y] for y in ytr])
        clf = XGBClassifier(**bp, gamma=0, objective="multi:softprob", num_class=3,
                            eval_metric="mlogloss", use_label_encoder=False,
                            random_state=42, verbosity=0)
        clf.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)], verbose=False)
        return clf.predict(Xte), clf.predict_proba(Xte)
    elif model_name == "LightGBM":
        clf = LGBMClassifier(**bp, class_weight="balanced", random_state=42, verbose=-1)
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)])
        return clf.predict(Xte), clf.predict_proba(Xte)
    elif model_name == "SVM":
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        clf = SVC(**bp, class_weight="balanced", probability=True, random_state=42)
        clf.fit(Xtr_s, ytr)
        return clf.predict(Xte_s), clf.predict_proba(Xte_s)


def evaluate(y_true, y_pred, y_proba):
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    n_w = (y_true == 2).sum()
    sensw = float((y_pred[y_true == 2] == 2).sum()) / max(n_w, 1)
    n_pw = (y_pred == 2).sum()
    ppvw = float(((y_pred == 2) & (y_true == 2)).sum()) / max(n_pw, 1)
    return {"AUC": round(auc, 3), "BalAcc": round(bacc, 3), "F1macro": round(f1m, 3),
            "SensW": round(sensw, 3), "PPVW": round(ppvw, 3)}


def bootstrap_evaluate(y_true, y_pred, y_proba, n_boot=BOOTSTRAP_N, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_idx = rng.choice(n, size=(n_boot, n), replace=True)
    metrics = {k: [] for k in ["AUC", "BalAcc", "SensW", "PPVW"]}
    for idx in boot_idx:
        ytb, ypb, yprb = y_true[idx], y_pred[idx], y_proba[idx]
        if len(np.unique(ytb)) < 3:
            continue
        metrics["BalAcc"].append(balanced_accuracy_score(ytb, ypb))
        try:
            metrics["AUC"].append(roc_auc_score(ytb, yprb, multi_class="ovr", average="macro"))
        except Exception:
            pass
        nw = (ytb == 2).sum()
        if nw > 0:
            metrics["SensW"].append(float((ypb[ytb == 2] == 2).sum()) / nw)
        npw = (ypb == 2).sum()
        if npw > 0:
            metrics["PPVW"].append(float(((ypb == 2) & (ytb == 2)).sum()) / npw)
    ci = {}
    for k, vals in metrics.items():
        if len(vals) >= 10:
            ci[f"{k}_lo"] = round(float(np.percentile(vals, 2.5)), 3)
            ci[f"{k}_hi"] = round(float(np.percentile(vals, 97.5)), 3)
    return ci


# ======================================================================
# Evaluate 4 scenarios
# ======================================================================
results = []
predictions = {}

# --- 1. Full model ---
print("\n[5] Full model...")
for model_name in MODEL_NAMES:
    bp = params_39[model_name]
    y_pred, y_proba = train_and_predict(
        model_name, bp, X39_tr, X39_va, X39_te, y_tr, y_va, class_wt)
    m = evaluate(y_te, y_pred, y_proba)
    m.update({"scenario": "Full model", "n_feat": 39, "n_test": len(y_te), "model": model_name})
    results.append(m)
    predictions[("Full model", model_name)] = (y_pred, y_proba)
    print(f"  {model_name}: AUC={m['AUC']:.3f}  BalAcc={m['BalAcc']:.3f}  SensW={m['SensW']:.3f}")

# --- 2. Stale 4 weeks ---
print("\n[6] Stale 4 weeks...")
for model_name in MODEL_NAMES:
    bp = params_39[model_name]
    y_pred, y_proba = train_and_predict(
        model_name, bp, X39_tr, X39_va, X39_te_stale4, y_tr, y_va, class_wt)
    m = evaluate(y_te, y_pred, y_proba)
    m.update({"scenario": "Stale 4 weeks", "n_feat": 39, "n_test": len(y_te), "model": model_name})
    results.append(m)
    predictions[("Stale 4 weeks", model_name)] = (y_pred, y_proba)
    print(f"  {model_name}: AUC={m['AUC']:.3f}  BalAcc={m['BalAcc']:.3f}  SensW={m['SensW']:.3f}")

# --- 3. Stale 8 weeks ---
print("\n[7] Stale 8 weeks...")
for model_name in MODEL_NAMES:
    bp = params_39[model_name]
    y_pred, y_proba = train_and_predict(
        model_name, bp, X39_tr, X39_va, X39_te_stale8, y_tr, y_va, class_wt)
    m = evaluate(y_te, y_pred, y_proba)
    m.update({"scenario": "Stale 8 weeks", "n_feat": 39, "n_test": len(y_te), "model": model_name})
    results.append(m)
    predictions[("Stale 8 weeks", model_name)] = (y_pred, y_proba)
    print(f"  {model_name}: AUC={m['AUC']:.3f}  BalAcc={m['BalAcc']:.3f}  SensW={m['SensW']:.3f}")

# --- 4. Cold start (repeated leave-group-out by PID) ---
print(f"\n[8] Cold start — {COLD_START_REPEATS}x{COLD_START_FOLDS}-fold "
      f"leave-group-out CV ({COLD_START_REPEATS * COLD_START_FOLDS} evaluations)...")

all_pids = np.unique(np.concatenate([pid_train, pid_val, pid_test]))
cold_start_fold_results = []

for model_name in MODEL_NAMES:
    bp = params_39[model_name]
    fold_aucs, fold_baccs, fold_sensws = [], [], []

    for repeat in range(COLD_START_REPEATS):
        rng = np.random.RandomState(SEED + repeat * 100)
        shuffled = all_pids.copy()
        rng.shuffle(shuffled)
        pid_to_fold = {int(p) if hasattr(p, "item") else p: i % COLD_START_FOLDS
                       for i, p in enumerate(shuffled)}

        for fold_i in range(COLD_START_FOLDS):
            held = {p for p, f in pid_to_fold.items() if f == fold_i}
            _int = lambda p: int(p) if hasattr(p, "item") else p

            tr_mask = np.array([_int(p) not in held for p in pid_train])
            va_mask = np.array([_int(p) not in held for p in pid_val])
            te_mask = np.array([_int(p) in held for p in pid_test])

            Xtr_f, ytr_f = X39_tr[tr_mask], y_tr[tr_mask]
            Xva_f, yva_f = X39_va[va_mask], y_va[va_mask]
            Xte_f, yte_f = X39_te[te_mask].copy(), y_te[te_mask]

            if len(yte_f) == 0:
                continue

            Xte_f[:, -1] = float(Xtr_f[:, prior_cesd_idx].mean())
            cls_f, cnt_f = np.unique(ytr_f, return_counts=True)
            cw_f = {c: len(ytr_f) / (len(cls_f) * n) for c, n in zip(cls_f, cnt_f)}

            y_pred_f, y_proba_f = train_and_predict(
                model_name, bp, Xtr_f, Xva_f, Xte_f, ytr_f, yva_f, cw_f)
            fold_m = evaluate(yte_f, y_pred_f, y_proba_f)

            cold_start_fold_results.append({
                "model": model_name, "repeat": repeat, "fold": fold_i,
                "n_held_pids": len({_int(p) for p in pid_test[te_mask]}),
                "n_obs": len(yte_f), "n_train": len(ytr_f), "n_val": len(yva_f),
                **{k: v for k, v in fold_m.items()}
            })
            fold_aucs.append(fold_m["AUC"])
            fold_baccs.append(fold_m["BalAcc"])
            fold_sensws.append(fold_m["SensW"])

    mean_ppvw = np.mean([r["PPVW"] for r in cold_start_fold_results if r["model"] == model_name])
    m = {"AUC": round(np.mean(fold_aucs), 3), "BalAcc": round(np.mean(fold_baccs), 3),
         "F1macro": round(np.mean([r["F1macro"] for r in cold_start_fold_results
                                   if r["model"] == model_name]), 3),
         "SensW": round(np.mean(fold_sensws), 3), "PPVW": round(mean_ppvw, 3),
         "scenario": "Cold start", "n_feat": 39, "n_test": len(pid_test), "model": model_name}
    results.append(m)
    print(f"  {model_name}: AUC={m['AUC']:.3f}  BalAcc={m['BalAcc']:.3f}  SensW={m['SensW']:.3f}")

pd.DataFrame(cold_start_fold_results).to_csv(OUTPUT_DIR / "cold_start_fold_results.csv", index=False)

# ======================================================================
# Bootstrap CIs for non-cold-start scenarios
# ======================================================================
print(f"\n[9] Bootstrap CIs ({BOOTSTRAP_N} resamples)...")
bootstrap_rows = []
for sc in ["Full model", "Stale 4 weeks", "Stale 8 weeks"]:
    for model_name in MODEL_NAMES:
        y_pred_b, y_proba_b = predictions[(sc, model_name)]
        ci = bootstrap_evaluate(y_te, y_pred_b, y_proba_b)
        ci.update({"scenario": sc, "model": model_name})
        bootstrap_rows.append(ci)

pd.DataFrame(bootstrap_rows).to_csv(OUTPUT_DIR / "deployment_bootstrap_ci.csv", index=False)

# ======================================================================
# Save results
# ======================================================================
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "deployment_results.csv", index=False)

print(f"\n{'='*60}")
print("DEPLOYMENT EVALUATION COMPLETE")
print(f"{'='*60}")
print(f"  Results:          {OUTPUT_DIR / 'deployment_results.csv'}")
print(f"  Bootstrap CIs:    {OUTPUT_DIR / 'deployment_bootstrap_ci.csv'}")
print(f"  Cold start folds: {OUTPUT_DIR / 'cold_start_fold_results.csv'}")
