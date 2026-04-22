"""Feature importance: XGBoost gain and ElasticNet odds ratios.

Computes XGBoost gain importance (severity crossing) and ElasticNet
worsening-class odds ratios (severity crossing and personalized threshold)
on z-score standardized features. ElasticNet configurations are loaded from
the grid-searched best_params YAML files. All models refit from scratch on
training data.
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TOP_N = 12

warnings.filterwarnings("ignore")

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("models/bootstrap_ci/feature_importance")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load data + build 39-feature matrices (identical to bootstrap_ci.py)
# ---------------------------------------------------------------------------
X_train = np.load(DATA_DIR / "X_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
pid_train = np.load(DATA_DIR / "pid_train.npy")
pid_val = np.load(DATA_DIR / "pid_val.npy")

with open("models/feature_names.pkl", "rb") as f:
    base_feature_names = pickle.load(f)

prior_train = X_train[:, 0]

feat_cols = base_feature_names
lag_cols_all = [f"lag_{c}" for c in feat_cols] + ["lag_cesd_delta"]
all_df = pd.concat([pd.read_csv(DATA_DIR / f"{s}_scaled.csv")
                    for s in ["train", "val", "test"]]) \
           .sort_values(["pid", "period_number"]).reset_index(drop=True)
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
kept_lag_names = [lag_cols_all[i] for i in keep_idx]

lag_tr = all_df[all_df["split"] == "train"][lag_cols_all].values[:, keep_idx]
lag_va = all_df[all_df["split"] == "val"][lag_cols_all].values[:, keep_idx]

person_mean = {pid: float(prior_train[pid_train == pid].mean())
               for pid in np.unique(pid_train)}
pop_mean = float(np.mean(list(person_mean.values())))


def pm(pids):
    return np.array([person_mean.get(int(p) if hasattr(p, "item") else p, pop_mean)
                     for p in pids]).reshape(-1, 1)


X39_tr = np.hstack([X_train, lag_tr, pm(pid_train)])
X39_va = np.hstack([X_val, lag_va, pm(pid_val)])
feature_names_39 = list(base_feature_names) + kept_lag_names + ["person_mean_cesd"]

# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
SEV_MINOR, SEV_MOD = 16, 24


def severity(c):
    return np.where(c < SEV_MINOR, 0, np.where(c < SEV_MOD, 1, 2))


def make_sev_crossing_labels(y_delta, prior):
    sb = severity(prior)
    sa = severity(np.clip(prior + y_delta, 0, 60))
    return np.where(sa < sb, 0, np.where(sa > sb, 2, 1))


prior_val = X_val[:, 0]
ytr_sev = make_sev_crossing_labels(y_train, prior_train)
yva_sev = make_sev_crossing_labels(y_val, prior_val)

pop_sd = float(y_train.std())
person_sd = {pid: max(float(y_train[pid_train == pid].std(ddof=1))
                      if (y_train[pid_train == pid].size > 1) else pop_sd, 3.0)
             for pid in np.unique(pid_train)}


def make_personal_sd_labels(y_delta, pids, k=1.0):
    labels = np.ones(len(y_delta), dtype=int)
    for i, (d, p) in enumerate(zip(y_delta, pids)):
        sd = person_sd.get(p, pop_sd)
        if d > k * sd:
            labels[i] = 2
        elif d < -k * sd:
            labels[i] = 0
    return labels


ytr_psd = make_personal_sd_labels(y_train, pid_train)
yva_psd = make_personal_sd_labels(y_val, pid_val)

# ---------------------------------------------------------------------------
# XGBoost gain importance, severity crossing
# ---------------------------------------------------------------------------
with open("models/bootstrap_ci/sev_crossing_best_params.yaml") as f:
    sev_best = yaml.safe_load(f)
xgb_bp = sev_best["base + behavioral lag + pmcesd (39)"]["XGBoost"]

classes, counts = np.unique(ytr_sev, return_counts=True)
cw_sev = {c: len(ytr_sev) / (len(classes) * k) for c, k in zip(classes, counts)}
sw_sev = np.array([cw_sev[y] for y in ytr_sev])

xgb = XGBClassifier(**xgb_bp, gamma=0, objective="multi:softprob", num_class=3,
                    eval_metric="mlogloss", use_label_encoder=False,
                    random_state=42, verbosity=0)
xgb.fit(X39_tr, ytr_sev, sample_weight=sw_sev,
        eval_set=[(X39_va, yva_sev)], verbose=False)

gain = xgb.get_booster().get_score(importance_type="gain")
gain_total = sum(gain.values())
fig3 = pd.DataFrame([
    {"feature": feature_names_39[int(k[1:])] if k.startswith("f") else k,
     "gain_absolute": v,
     "gain_relative": v / gain_total}
    for k, v in gain.items()
]).sort_values("gain_relative", ascending=False).reset_index(drop=True)
fig3.to_csv(OUTPUT_DIR / "xgb_gain_sev_crossing.csv", index=False)
print(fig3.head(10).to_string(index=False))

fig4_scaler = StandardScaler().fit(X39_tr)
X39_tr_z = fig4_scaler.transform(X39_tr)


def fit_fig4(y_train_labels, bp):
    en = LogisticRegression(
        penalty="elasticnet", solver="saga",
        C=bp["C"], l1_ratio=bp["l1_ratio"],
        class_weight="balanced", max_iter=2000, random_state=42)
    en.fit(X39_tr_z, y_train_labels)
    worsening_idx = list(en.classes_).index(2)
    return en.coef_[worsening_idx]


def top_n_table(coefs, n=TOP_N):
    df = pd.DataFrame({
        "feature": feature_names_39,
        "coefficient": coefs,
        "odds_ratio": np.exp(coefs),
        "abs_coef": np.abs(coefs),
    })
    df = df[df["abs_coef"] > 1e-10].sort_values("abs_coef", ascending=False).head(n)
    return df.sort_values("odds_ratio", ascending=False).drop(columns="abs_coef").reset_index(drop=True)


en_sev_bp = sev_best["base + behavioral lag + pmcesd (39)"]["ElasticNet"]
coefs_sev = fit_fig4(ytr_sev, en_sev_bp)
fig4a = top_n_table(coefs_sev)
fig4a.to_csv(OUTPUT_DIR / "en_odds_ratios_sev_crossing.csv", index=False)
print(f"\nElasticNet ORs, severity crossing ({en_sev_bp}, top {TOP_N}):")
print(fig4a.round(3).to_string(index=False))
print()

with open("models/personal_sd/best_params.yaml") as f:
    psd_best = yaml.safe_load(f)
en_psd_bp = psd_best["base + behavioral lag + pmcesd (39)"]["ElasticNet"]
coefs_psd = fit_fig4(ytr_psd, en_psd_bp)
fig4b = top_n_table(coefs_psd)
fig4b.to_csv(OUTPUT_DIR / "en_odds_ratios_personalized_threshold.csv", index=False)
print(f"\nElasticNet ORs, personalized threshold ({en_psd_bp}, top {TOP_N}):")
print(fig4b.round(3).to_string(index=False))

print(f"\nSaved to: {OUTPUT_DIR}/")
