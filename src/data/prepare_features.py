"""
Feature preparation for modeling + ratio diagnostics.

Loads delta table and:
1. Separates continuous (unscaled vs standardized) and categorical features
2. (Optional) prints VIF on TRAIN split (unscaled)
3. Prints ratio diagnostics on TRAIN split (unscaled):
   - summary stats for ratio columns
   - correlations: (count vs ratio) and among key variables
4. Standardizes selected continuous features (fit on train, transform train/val/test)
   - Unscaled features: prior_cesd (clinical scale) + ratios ([0,1] scale)
   - Standardized features: counts, age, deltas, dispersion
5. One-hot encodes categorical features (keeps all; then drops gender_mode_3)
6. Creates final feature matrices (X, y) for modeling
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor


# ---------------------------
# Diagnostics helpers
# ---------------------------

def _ratio_summary(train_df: pd.DataFrame, ratio_cols: list[str]) -> pd.DataFrame:
    """Summary stats + basic validity checks for ratio columns."""
    rows = []
    for c in ratio_cols:
        if c not in train_df.columns:
            continue
        s = train_df[c].dropna()
        if s.empty:
            continue
        rows.append({
            "feature": c,
            "n": int(s.shape[0]),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "p05": float(s.quantile(0.05)),
            "p25": float(s.quantile(0.25)),
            "median": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "pct_zero": float((s == 0).mean()),
            "pct_one": float((s == 1).mean()),
            "pct_outside_0_1": float(((s < 0) | (s > 1)).mean()),
        })
    return pd.DataFrame(rows).sort_values("feature")

def _corr(train_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in train_df.columns]
    if not cols:
        return pd.DataFrame()
    # numeric_only=True avoids issues if something slipped in as object
    return train_df[cols].corr(numeric_only=True)


def prepare_features(
    delta_table_path: str,
    output_dir: str = "data/processed",
) -> dict:
    """Prepare features for modeling."""
    # Load delta table
    if delta_table_path.endswith('.parquet'):
        df = pd.read_parquet(delta_table_path)
    else:
        df = pd.read_csv(delta_table_path)

    print(f"\nLoaded delta table: {len(df)} rows, {len(df.columns)} columns")

    # ===== DEFINE FEATURE TYPES =====

    EXCLUDE = [
        'pid',
        'period_number',
        'row_name',
        'split',
        'target_cesd_delta',  # Target
    ]

    # Unscaled features: ratios ([0,1] scale) + prior_cesd (clinical scale)
    CONTINUOUS_UNSCALED = [
        'prior_cesd',  # Keep on clinical scale for interpretability
        'active_day_ratio',
        'active_day_ratio_delta',
        'mean_daily_overnight_ratio',
        'mean_daily_overnight_ratio_delta',
        'mean_daily_social_ratio',
        'mean_daily_social_ratio_delta',
    ]

    # Features to be standardized
    CONTINUOUS_STANDARDIZED = [
        'age',
        'mean_daily_screens',
        'mean_daily_screens_delta',
        'mean_daily_unique_apps',
        'mean_daily_unique_apps_delta',
        'mean_daily_switches',
        'mean_daily_switches_delta',
        'switches_per_screen',  # Rate, not bounded ratio
        'switches_per_screen_delta',
        'mean_daily_social_screens',
        'mean_daily_social_screens_delta',
        'clip_dispersion',
        'clip_dispersion_delta',
    ]

    CONTINUOUS = CONTINUOUS_UNSCALED + CONTINUOUS_STANDARDIZED

    CATEGORICAL = [
        'gender_mode',
    ]

    # Verify all features exist
    missing_continuous = [f for f in CONTINUOUS if f not in df.columns]
    missing_categorical = [f for f in CATEGORICAL if f not in df.columns]

    if missing_continuous:
        print(f"\n⚠️  Missing continuous features: {missing_continuous}")
        CONTINUOUS_UNSCALED = [f for f in CONTINUOUS_UNSCALED if f in df.columns]
        CONTINUOUS_STANDARDIZED = [f for f in CONTINUOUS_STANDARDIZED if f in df.columns]
        CONTINUOUS = CONTINUOUS_UNSCALED + CONTINUOUS_STANDARDIZED

    if missing_categorical:
        print(f"\n⚠️  Missing categorical features: {missing_categorical}")
        CATEGORICAL = [f for f in CATEGORICAL if f in df.columns]

    print(f"\nFeature counts:")
    print(f"  Continuous (unscaled): {len(CONTINUOUS_UNSCALED)}")
    print(f"  Continuous (standardized): {len(CONTINUOUS_STANDARDIZED)}")
    print(f"  Categorical: {len(CATEGORICAL)}")

    # ===== SPLIT DATA =====

    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'val'].copy()
    test_df = df[df['split'] == 'test'].copy()

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_df)}")
    print(f"  Val:   {len(val_df)}")
    print(f"  Test:  {len(test_df)}")

    # ===== CHECK FOR MULTICOLLINEARITY (OPTIONAL, BEFORE SCALING) =====

    print(f"\nChecking for multicollinearity on ORIGINAL unscaled data (train split)...")

    # Drop rows with any NA in continuous features for stable VIF computation
    vif_train = train_df.dropna(subset=CONTINUOUS)
    if len(vif_train) < len(train_df):
        print(f"  Note: VIF computed on {len(vif_train)} train rows after dropping NA.")

    if len(CONTINUOUS) >= 2 and len(vif_train) > 10:
        vif_data = pd.DataFrame({
            "Feature": CONTINUOUS,
            "VIF": [
                variance_inflation_factor(vif_train[CONTINUOUS].values, i)
                for i in range(len(CONTINUOUS))
            ],
        }).sort_values("VIF", ascending=False)

        print(f"\nVariance Inflation Factor (VIF) for continuous features:")
        print(f"  (VIF > 10 indicates potential multicollinearity)")
        for _, row in vif_data.iterrows():
            flag = " ⚠️ HIGH" if row["VIF"] > 10 else ""
            print(f"  {row['Feature']:40s} VIF: {row['VIF']:8.2f}{flag}")

        # Keep your behavior: drop the single highest-VIF feature (if any)
        high_vif_features = vif_data[vif_data["VIF"] > 10]["Feature"].tolist()
        continuous_features_to_drop = []
        if high_vif_features:
            continuous_features_to_drop = [high_vif_features[0]]
            print(f"\nDropping high-multicollinearity feature:")
            for feat in continuous_features_to_drop:
                v = float(vif_data.loc[vif_data["Feature"] == feat, "VIF"].values[0])
                print(f"  - {feat} (VIF: {v:.2f})")

            # Remove from appropriate list
            CONTINUOUS_UNSCALED = [f for f in CONTINUOUS_UNSCALED if f not in continuous_features_to_drop]
            CONTINUOUS_STANDARDIZED = [f for f in CONTINUOUS_STANDARDIZED if f not in continuous_features_to_drop]
            CONTINUOUS = CONTINUOUS_UNSCALED + CONTINUOUS_STANDARDIZED
            print(f"\nContinuous features after filtering: {len(CONTINUOUS)}")
    else:
        print("  Skipping VIF (not enough data or features).")

    # ===== RATIO DIAGNOSTICS (BEFORE SCALING, TRAIN ONLY) =====

    ratio_cols = [
        "mean_daily_social_ratio",
        "mean_daily_social_ratio_delta",
        "mean_daily_overnight_ratio",
        "mean_daily_overnight_ratio_delta",
    ]
    count_cols = [
        "mean_daily_social_screens",
        "mean_daily_social_screens_delta",
        "mean_daily_overnight_screens",
        "mean_daily_overnight_screens_delta",
        "mean_daily_screens",
        "mean_daily_screens_delta",
    ]

    print("\n" + "=" * 60)
    print("RATIO DIAGNOSTICS (TRAIN ONLY, UNSCALED)")
    print("=" * 60)

    ratio_summary = _ratio_summary(train_df, ratio_cols)
    if ratio_summary.empty:
        print("No ratio columns found or all missing.")
    else:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 160)
        print("\n[Ratio summary]")
        print(ratio_summary.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

    corr_cols = ratio_cols + count_cols
    corr_df = _corr(train_df, corr_cols)
    if corr_df.empty:
        print("\nNo correlation diagnostics (columns missing).")
    else:
        print("\n[Correlations: ratios + counts + total screens]")
        print(corr_df.to_string(float_format=lambda x: f"{x:0.3f}"))

        # Paired correlations (count vs ratio) to make the decision easy
        paired = []
        pairs = [
            ("mean_daily_social_screens", "mean_daily_social_ratio"),
            ("mean_daily_social_screens_delta", "mean_daily_social_ratio_delta"),
            ("mean_daily_overnight_screens", "mean_daily_overnight_ratio"),
            ("mean_daily_overnight_screens_delta", "mean_daily_overnight_ratio_delta"),
        ]
        for c, r in pairs:
            if c in corr_df.index and r in corr_df.columns:
                paired.append({"count": c, "ratio": r, "corr": float(corr_df.loc[c, r])})
        if paired:
            paired_df = pd.DataFrame(paired).sort_values("corr", ascending=False)
            print("\n[Paired count↔ratio correlations]")
            print(paired_df.to_string(index=False, float_format=lambda x: f"{x:0.3f}"))

    # ===== STANDARDIZE CONTINUOUS FEATURES =====

    print(f"\nStandardizing continuous features...")
    print(f"  Unscaled features ({len(CONTINUOUS_UNSCALED)}) will remain unscaled")
    print(f"  Standardized features ({len(CONTINUOUS_STANDARDIZED)}) will be standardized")

    # Copy dataframes
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    # Keep unscaled features as-is (ratios on [0,1] scale, prior_cesd on clinical scale)
    # (they're already in the copied dataframes)

    # Standardize continuous features
    if CONTINUOUS_STANDARDIZED:
        scaler = StandardScaler()
        scaler.fit(train_df[CONTINUOUS_STANDARDIZED])

        train_scaled[CONTINUOUS_STANDARDIZED] = scaler.transform(train_df[CONTINUOUS_STANDARDIZED])
        val_scaled[CONTINUOUS_STANDARDIZED] = scaler.transform(val_df[CONTINUOUS_STANDARDIZED])
        test_scaled[CONTINUOUS_STANDARDIZED] = scaler.transform(test_df[CONTINUOUS_STANDARDIZED])

        print(f"  Standardized mean (first feature): {train_scaled[CONTINUOUS_STANDARDIZED[0]].mean():.6f}")
        print(f"  Standardized std (first feature):  {train_scaled[CONTINUOUS_STANDARDIZED[0]].std():.6f}")
    else:
        scaler = None
        print(f"  No features to standardize")

    if CONTINUOUS_UNSCALED:
        print(f"  Unscaled mean (first feature): {train_scaled[CONTINUOUS_UNSCALED[0]].mean():.6f}")
        print(f"  Unscaled range (first feature): [{train_scaled[CONTINUOUS_UNSCALED[0]].min():.3f}, {train_scaled[CONTINUOUS_UNSCALED[0]].max():.3f}]")

    # ===== ONE-HOT ENCODE CATEGORICAL =====

    if CATEGORICAL:
        print(f"\nOne-hot encoding categorical features...")

        encoder = OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore')
        encoder.fit(train_df[CATEGORICAL])

        encoded_cols = encoder.get_feature_names_out(CATEGORICAL)
        print(f"  Created columns: {list(encoded_cols)}")

        train_encoded = encoder.transform(train_df[CATEGORICAL])
        val_encoded = encoder.transform(val_df[CATEGORICAL])
        test_encoded = encoder.transform(test_df[CATEGORICAL])

        for i, col in enumerate(encoded_cols):
            train_scaled[col] = train_encoded[:, i]
            val_scaled[col] = val_encoded[:, i]
            test_scaled[col] = test_encoded[:, i]

        encoded_feature_list = list(encoded_cols)
    else:
        encoded_feature_list = []
        encoder = None

    # Keep your approach: drop the 3rd/ambiguous gender category
    if encoded_feature_list:
        gender_mode_cols = [f for f in encoded_feature_list if f.startswith('gender_mode')]
        if gender_mode_cols:
            max_gender_col = max(gender_mode_cols)  # gender_mode_3 > gender_mode_2 > gender_mode_1
            encoded_feature_list = [f for f in encoded_feature_list if f != max_gender_col]
            print(f"\nDropping ambiguous category: {max_gender_col}")
            print(f"  Keeping: {[f for f in gender_mode_cols if f != max_gender_col]}")

    # ===== CREATE FEATURE MATRICES =====

    print(f"\nCreating feature matrices...")

    # Combine: unscaled + standardized + categorical (one-hot)
    all_features = CONTINUOUS_UNSCALED + CONTINUOUS_STANDARDIZED + encoded_feature_list

    print(f"\nFinal feature set ({len(all_features)} features):")
    print(f"  Unscaled features: {len(CONTINUOUS_UNSCALED)}")
    for feat in CONTINUOUS_UNSCALED:
        print(f"    - {feat}")
    print(f"  Standardized features: {len(CONTINUOUS_STANDARDIZED)}")
    for feat in CONTINUOUS_STANDARDIZED:
        print(f"    - {feat}")
    if encoded_feature_list:
        print(f"  Categorical features (one-hot): {len(encoded_feature_list)}")
        for feat in encoded_feature_list:
            print(f"    - {feat}")

    X_train = train_scaled[all_features].values
    y_train = train_scaled['target_cesd_delta'].values

    X_val = val_scaled[all_features].values
    y_val = val_scaled['target_cesd_delta'].values

    X_test = test_scaled[all_features].values
    y_test = test_scaled['target_cesd_delta'].values

    print(f"\nMatrix shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}")
    print(f"  y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}")
    print(f"  y_test:  {y_test.shape}")

    # ===== SAVE EVERYTHING =====

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving processed data...")

    train_scaled.to_csv(output_dir / 'train_scaled.csv', index=False)
    val_scaled.to_csv(output_dir / 'val_scaled.csv', index=False)
    test_scaled.to_csv(output_dir / 'test_scaled.csv', index=False)
    print(f"  ✓ Saved scaled dataframes")

    np.save(output_dir / 'X_train.npy', X_train)
    np.save(output_dir / 'y_train.npy', y_train)
    np.save(output_dir / 'X_val.npy', X_val)
    np.save(output_dir / 'y_val.npy', y_val)
    np.save(output_dir / 'X_test.npy', X_test)
    np.save(output_dir / 'y_test.npy', y_test)
    print(f"  ✓ Saved numpy arrays")

    joblib.dump(scaler, models_dir / 'scaler.pkl')
    if encoder is not None:
        joblib.dump(encoder, models_dir / 'encoder.pkl')
    joblib.dump(all_features, models_dir / 'feature_names.pkl')
    print(f"  ✓ Saved preprocessors")

    with open(output_dir / 'features.txt', 'w') as f:
        f.write("# FEATURES FOR MODELING\n\n")
        f.write("## Continuous - Unscaled:\n")
        f.write("# (prior_cesd: clinical scale, ratios: [0,1] scale)\n")
        for feat in CONTINUOUS_UNSCALED:
            f.write(f"  - {feat}\n")
        f.write("\n## Continuous - Standardized (mean=0, std=1):\n")
        for feat in CONTINUOUS_STANDARDIZED:
            f.write(f"  - {feat}\n")
        f.write("\n## Categorical (one-hot encoded):\n")
        for feat in encoded_feature_list:
            f.write(f"  - {feat}\n")
        f.write(f"\n## Total: {len(all_features)} features\n")
        f.write(f"  - Unscaled: {len(CONTINUOUS_UNSCALED)}\n")
        f.write(f"  - Standardized: {len(CONTINUOUS_STANDARDIZED)}\n")
        f.write(f"  - Categorical (one-hot): {len(encoded_feature_list)}\n")
    print(f"  ✓ Saved feature list")

    # Save diagnostics tables
    if not ratio_summary.empty:
        ratio_summary.to_csv(output_dir / "ratio_diagnostics_summary_train.csv", index=False)
        print("  ✓ Saved ratio diagnostics summary (train)")
    if not corr_df.empty:
        corr_df.to_csv(output_dir / "ratio_count_correlations_train.csv")
        print("  ✓ Saved ratio/count correlation matrix (train)")

    print(f"\n{'='*60}")
    print("✅ FEATURE PREPARATION COMPLETE")
    print(f"{'='*60}")

    return {
        'output_dir': str(output_dir),
        'n_features': len(all_features),
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare features for modeling")
    parser.add_argument(
        "delta_table_path",
        help="Path to delta table (parquet or csv)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="data/processed",
        help="Output directory (default: data/processed)",
    )

    args = parser.parse_args()

    prepare_features(args.delta_table_path, args.output_dir)