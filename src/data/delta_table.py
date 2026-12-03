"""Delta-based modeling table builder with all features.

Creates a modeling table with:
- Delta features: differences between consecutive prealigned behavioral windows
- Delta target: CESD change from period t-1 to t
- Row names: "t-1_t" indicating the transition
- Train/val/test split: 60/20/20 per participant with no leakage
- Handles missing periods (non-consecutive surveys)
- Filters participants with insufficient data
- Creates raw categorical screen counts from ratios
- Drops unnecessary columns
- Renames columns for clarity
- Validates output

IMPORTANT: Each row represents a transition from period t-1 to period t
- period_number: t (the target period)
- prior_cesd: CES-D score at period t-1 (starting point, FEATURE)
- target_cesd_delta: change from t-1 to t (TARGET to predict)
- behavioral features: stored in row t and prealigned upstream to a window
  ending by assessment t-1 (FEATURES available at prediction time)
- current_cesd: NOT INCLUDED (would be leakage: current = prior + delta)

The t index identifies the outcome row, not the calendar dates of its behavioral
window. This module differences survey scores and preserves the behavioral
columns supplied in each row. It does not shift those columns into the past or
verify source timestamps; the forecasting alignment must be established upstream.
See README.md, "Temporal alignment and prediction horizon", for an example.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DeltaTableConfig:
    """Configuration for building the delta modeling table."""

    # Target column
    target_col: str = "cesd_score"

    # Split ratios (must sum to 1.0)
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2

    # Minimum rows per participant (for reliable modeling)
    min_rows_per_participant: int = 10

    # Behavioral feature columns (for delta computation)
    behavioral_cols: list[str] | None = None

    # Behavioral columns to KEEP in final output (subset of behavioral_cols)
    keep_behavioral_cols: list[str] | None = None

    # Demographic columns (constant per participant)
    demographic_cols: list[str] | None = None

    # Demographics to KEEP in final output
    keep_demographic_cols: list[str] | None = None

    # Random seed for reproducible splits
    random_seed: int = 42

    # Column names
    pid_col: str = "pid"
    period_col: str = "period_number"

    # Rename columns in output
    rename_cols: dict[str, str] | None = None

    def __post_init__(self) -> None:
        # All behavioral columns available in raw data
        if self.behavioral_cols is None:
            self.behavioral_cols = [
                "active_day_ratio",
                "mean_daily_screens",
                "mean_daily_unique_apps",
                "std_daily_unique_apps",
                "mean_daily_switches",
                "std_daily_switches",
                "mean_daily_overnight_ratio",
                "mean_daily_social_ratio",
                "switches_per_screen",
                "clip_n_screens",
                "clip_dispersion",
            ]

        # Behavioral columns to KEEP (core features only)
        if self.keep_behavioral_cols is None:
            self.keep_behavioral_cols = [
                "active_day_ratio",
                "mean_daily_screens",           # Total usage (not clip_n_screens)
                "mean_daily_unique_apps",
                "mean_daily_switches",
                "switches_per_screen",
                "mean_daily_overnight_ratio",   # Pattern
                "mean_daily_overnight_screens", # Dose (created from ratio × screens)
                "mean_daily_social_ratio",      # Pattern
                "mean_daily_social_screens",    # Dose (created from ratio × screens)
                "clip_dispersion",
            ]
            # Dropped:
            # - std_daily_unique_apps (noise)
            # - std_daily_switches (noise)
            # - clip_n_screens (redundant with mean_daily_screens)

        # All demographics
        if self.demographic_cols is None:
            self.demographic_cols = [
                "age",
                "gender_mode",
                "ethnicity",
                "income_category",
                "education_mode",
                "marital_status_mode",
                "political_affiliation_mode",
            ]

        # Demographics to KEEP
        if self.keep_demographic_cols is None:
            self.keep_demographic_cols = [
                "age",
                "gender_mode",
            ]

        # Column renaming for clarity
        # Note: We only rename prior_cesd, NOT current_cesd (which we don't keep)
        if self.rename_cols is None:
            self.rename_cols = {
                f"{self.target_col}_lag1": "prior_cesd",
            }

        # Validate split ratios
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


def _create_categorical_screen_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create raw categorical screen counts from ratios.
    
    Creates:
    - mean_daily_social_screens = mean_daily_screens × mean_daily_social_ratio
    - mean_daily_overnight_screens = mean_daily_screens × mean_daily_overnight_ratio
    
    These represent absolute screen events in each category.
    """
    df = df.copy()
    
    # Create social screen count
    if 'mean_daily_screens' in df.columns and 'mean_daily_social_ratio' in df.columns:
        df['mean_daily_social_screens'] = (
            df['mean_daily_screens'] * df['mean_daily_social_ratio']
        )
        print("  ✓ Created mean_daily_social_screens")
    
    # Create overnight screen count
    if 'mean_daily_screens' in df.columns and 'mean_daily_overnight_ratio' in df.columns:
        df['mean_daily_overnight_screens'] = (
            df['mean_daily_screens'] * df['mean_daily_overnight_ratio']
        )
        print("  ✓ Created mean_daily_overnight_screens")
    
    return df


def _check_consecutive_periods(
    df: pd.DataFrame,
    pid_col: str = "pid",
    period_col: str = "period_number",
) -> pd.DataFrame:
    """Check for gaps in periods and add a flag for consecutive periods.
    
    Args:
        df: DataFrame sorted by (pid, period_number)
        pid_col: Participant ID column
        period_col: Period column
    
    Returns:
        DataFrame with 'is_consecutive' column indicating if current row
        follows directly from the previous row (period diff == 1)
    """
    df = df.copy()
    df = df.sort_values([pid_col, period_col]).reset_index(drop=True)

    # Compute period difference within each participant
    df["prev_period"] = df.groupby(pid_col)[period_col].shift(1)
    df["period_diff"] = df[period_col] - df["prev_period"]

    # Flag consecutive periods (diff == 1)
    df["is_consecutive"] = df["period_diff"] == 1

    # First row per participant is not consecutive (no previous row)
    df.loc[df["prev_period"].isna(), "is_consecutive"] = False

    return df


def _compute_deltas(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    pid_col: str = "pid",
    period_col: str = "period_number",
) -> pd.DataFrame:
    """Compute delta features and target for consecutive periods.
    
    For each row at period t:
    - Behavioral features are prealigned inputs stored in row t, with their
      window ending by assessment t-1 (the prediction point)
    - Delta features = feature(row t) - feature(row t-1), comparing consecutive
      prealigned historical windows, not behavior from the future outcome interval
    - prior_cesd = cesd(t-1) [starting point]
    - target_cesd_delta = cesd(t) - cesd(t-1) [what we predict]
    
    IMPORTANT: We compute cesd(t) temporarily for delta calculation,
    but we do NOT include it in final output (it's leakage).
    
    Args:
        df: DataFrame with is_consecutive flag
        feature_cols: Columns to compute deltas for
        target_col: Target column (e.g., cesd_score)
        pid_col: Participant ID column
        period_col: Period column
    
    Returns:
        DataFrame with delta features and row names
    """
    df = df.sort_values([pid_col, period_col]).reset_index(drop=True)

    # Compute lagged features and deltas
    for col in feature_cols:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby(pid_col)[col].shift(1)
            df[f"{col}_delta"] = df[col] - df[f"{col}_lag1"]

    # Compute CESD lag and target delta
    df[f"{target_col}_lag1"] = df.groupby(pid_col)[target_col].shift(1)
    
    # target_cesd_delta is what we're predicting: cesd(t) - cesd(t-1)
    df["target_cesd_delta"] = df[target_col] - df[f"{target_col}_lag1"]
    
    # Note: We keep target_col (cesd_score at period t) temporarily for validation,
    # but will NOT include it in final output (it's leakage)

    # Create row name: "prev_period-current_period"
    df["row_name"] = df.apply(
        lambda row: f"{int(row['prev_period'])}-{int(row[period_col])}"
        if pd.notna(row["prev_period"])
        else None,
        axis=1,
    )

    return df


def _assign_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    pid_col: str = "pid",
    period_col: str = "period_number",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits per participant temporally.
    
    Within each participant's rows, assigns:
    - First ~60% to train
    - Next ~20% to val
    - Last ~20% to test
    
    Rows are ordered temporally, so earlier periods go to train,
    later periods to val/test. This prevents data leakage.
    
    Args:
        df: DataFrame with valid delta rows
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        pid_col: Participant ID column
        period_col: Period column
        random_seed: Random seed (not used since split is temporal)
    
    Returns:
        DataFrame with 'split' column ('train', 'val', 'test')
    """
    df = df.copy()
    df["split"] = None

    for pid, group in df.groupby(pid_col):
        # Sort by period within participant
        group_sorted = group.sort_values(period_col)
        n_rows = len(group_sorted)

        if n_rows == 0:
            continue

        # Compute split sizes
        n_train = max(1, int(np.round(n_rows * train_ratio)))
        remaining = n_rows - n_train

        if remaining <= 0:
            n_val = 0
            n_test = 0
        elif remaining == 1:
            n_val = 0
            n_test = 1
        else:
            val_proportion = val_ratio / (val_ratio + test_ratio)
            n_val = max(1, int(np.round(remaining * val_proportion)))
            n_test = remaining - n_val

            if n_test == 0 and remaining >= 2:
                n_test = 1
                n_val = remaining - 1

        # Assign splits
        indices = group_sorted.index.tolist()
        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]

        df.loc[train_idx, "split"] = "train"
        df.loc[val_idx, "split"] = "val"
        df.loc[test_idx, "split"] = "test"

    return df


def _filter_participants(
    df: pd.DataFrame,
    min_rows: int,
    pid_col: str = "pid",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter out participants with insufficient data.
    
    Args:
        df: DataFrame with all participants
        min_rows: Minimum number of rows required per participant
        pid_col: Participant ID column
    
    Returns:
        Tuple of (filtered_df, filter_stats)
    """
    rows_per_person = df.groupby(pid_col).size()
    
    keep_pids = rows_per_person[rows_per_person >= min_rows].index
    drop_pids = rows_per_person[rows_per_person < min_rows].index
    
    df_filtered = df[df[pid_col].isin(keep_pids)].copy()
    
    filter_stats = {
        "min_rows_threshold": min_rows,
        "participants_before": len(rows_per_person),
        "participants_after": len(keep_pids),
        "participants_dropped": len(drop_pids),
        "rows_before": len(df),
        "rows_after": len(df_filtered),
        "rows_dropped": len(df) - len(df_filtered),
        "dropped_pids": list(drop_pids),
        "dropped_row_counts": rows_per_person[drop_pids].to_dict() if len(drop_pids) > 0 else {},
    }
    
    return df_filtered, filter_stats


def _verify_split_coverage(
    df: pd.DataFrame,
    pid_col: str = "pid",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ensure all kept participants have ≥1 row in train AND test.
    
    Args:
        df: DataFrame with split assignments
        pid_col: Participant ID column
    
    Returns:
        Tuple of (filtered_df, coverage_stats)
    """
    train_pids = set(df[df['split'] == 'train'][pid_col])
    test_pids = set(df[df['split'] == 'test'][pid_col])
    all_pids = set(df[pid_col].unique())
    
    pids_no_train = all_pids - train_pids
    pids_no_test = all_pids - test_pids
    
    # Keep only participants with both train AND test
    valid_pids = train_pids & test_pids
    
    df_filtered = df[df[pid_col].isin(valid_pids)].copy()
    
    coverage_stats = {
        "participants_no_train": len(pids_no_train),
        "participants_no_test": len(pids_no_test),
        "participants_removed": len(all_pids) - len(valid_pids),
        "participants_final": len(valid_pids),
        "rows_removed": len(df) - len(df_filtered),
        "rows_final": len(df_filtered),
    }
    
    return df_filtered, coverage_stats


def build_delta_table(
    df: pd.DataFrame,
    config: DeltaTableConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the delta-based modeling table from raw data.
    
    Args:
        df: Raw data with columns: pid, period_number, cesd_score, behavioral features
        config: Configuration for table building
    
    Returns:
        Tuple of (delta_table DataFrame, build_stats dict)
    
    The delta table contains:
        - pid: participant ID
        - period_number: the target period (t)
        - row_name: name like "1-2" indicating transition from period 1 to 2
        - split: 'train', 'val', or 'test'
        - Demographics: age, gender_mode
        - prior_cesd: CES-D score at period t-1 (FEATURE)
        - target_cesd_delta: change from t-1 to t (TARGET)
        - Behavioral values: prealigned historical features stored in outcome row t
        - Behavioral deltas: feature(row t) - feature(row t-1)

    Behavioral windows must end by assessment t-1. Their upstream alignment is
    preserved, not established or timestamp-validated, by this function.
    
    IMPORTANT: current_cesd (score at period t) is NOT included
    because it would allow perfect prediction: target = current - prior
    """
    if config is None:
        config = DeltaTableConfig()

    stats: dict[str, Any] = {
        "input_rows": len(df),
        "input_participants": df[config.pid_col].nunique(),
    }
    
    print(f"\nBuilding delta table...")
    print(f"  Input: {stats['input_rows']} rows, {stats['input_participants']} participants")

    # Sort by (pid, period_number)
    df = df.sort_values([config.pid_col, config.period_col]).reset_index(drop=True)

    # Create categorical screen features
    print("\nCreating categorical screen features...")
    df = _create_categorical_screen_features(df)
    
    # Add new features to behavioral_cols for delta computation
    if 'mean_daily_social_screens' in df.columns:
        config.behavioral_cols.append('mean_daily_social_screens')
    if 'mean_daily_overnight_screens' in df.columns:
        config.behavioral_cols.append('mean_daily_overnight_screens')

    # Check for consecutive periods
    print("\nChecking for consecutive periods...")
    df = _check_consecutive_periods(df, config.pid_col, config.period_col)
    n_non_consecutive = (~df["is_consecutive"]).sum() - df[config.pid_col].nunique()
    stats["non_consecutive_transitions"] = int(n_non_consecutive)
    print(f"  Found {n_non_consecutive} non-consecutive transitions")

    # Compute deltas
    print("\nComputing delta features...")
    df = _compute_deltas(
        df,
        config.behavioral_cols,
        config.target_col,
        config.pid_col,
        config.period_col,
    )

    # Filter to consecutive periods only
    valid_mask = df["is_consecutive"]
    delta_df = df[valid_mask].copy()
    stats["after_consecutive_filter"] = len(delta_df)
    stats["dropped_non_consecutive"] = len(df) - len(delta_df)
    print(f"  After filtering: {len(delta_df)} rows")

    # Drop rows with missing target
    before_target = len(delta_df)
    delta_df = delta_df[delta_df["target_cesd_delta"].notna()].copy()
    stats["dropped_missing_target"] = before_target - len(delta_df)
    stats["after_target_filter"] = len(delta_df)
    print(f"  After dropping missing target: {len(delta_df)} rows")

    # Assign train/val/test splits
    print("\nAssigning train/val/test splits...")
    delta_df = _assign_splits(
        delta_df,
        config.train_ratio,
        config.val_ratio,
        config.test_ratio,
        config.pid_col,
        config.period_col,
        config.random_seed,
    )

    # Filter participants with insufficient data
    print(f"\nFiltering participants (min {config.min_rows_per_participant} rows)...")
    delta_df, filter_stats = _filter_participants(
        delta_df,
        config.min_rows_per_participant,
        config.pid_col,
    )
    stats["participant_filtering"] = filter_stats
    print(f"  Kept: {filter_stats['participants_after']} participants")
    print(f"  Dropped: {filter_stats['participants_dropped']} participants")
    
    if filter_stats['participants_dropped'] > 0:
        print(f"  Dropped details:")
        for pid, n_rows in list(filter_stats['dropped_row_counts'].items())[:5]:
            print(f"    PID {pid}: {n_rows} rows")
        if filter_stats['participants_dropped'] > 5:
            print(f"    ... and {filter_stats['participants_dropped'] - 5} more")

    # Ensure train and test coverage
    print("\nVerifying train/test coverage...")
    delta_df, coverage_stats = _verify_split_coverage(delta_df, config.pid_col)
    stats["split_coverage"] = coverage_stats
    
    if coverage_stats['participants_removed'] > 0:
        print(f"  Removed {coverage_stats['participants_removed']} participants (missing train or test)")

    # Select and order output columns
    output_cols = [
        config.pid_col,
        config.period_col,
        "row_name",
        "split",
    ]

    # Add demographics (only those we keep)
    for col in config.keep_demographic_cols:
        if col in delta_df.columns:
            output_cols.append(col)

    # Add target
    output_cols.append("target_cesd_delta")

    # Add ONLY prior CES-D (NOT current - that would be leakage!)
    output_cols.append(f"{config.target_col}_lag1")  # Will be renamed to prior_cesd
    
    # CRITICAL: We do NOT include config.target_col (current cesd at period t)
    # because current_cesd = prior_cesd + target_cesd_delta
    # Including it would allow computing the target perfectly (leakage)

    # Add behavioral features and their deltas (only those we keep)
    for col in config.keep_behavioral_cols:
        if col in delta_df.columns:
            output_cols.append(col)
        delta_col = f"{col}_delta"
        if delta_col in delta_df.columns:
            output_cols.append(delta_col)

    # Build output table
    delta_table = delta_df[output_cols].copy()

    # Apply column renaming
    if config.rename_cols:
        delta_table = delta_table.rename(columns=config.rename_cols)

    # Final sort
    delta_table = delta_table.sort_values(
        [config.pid_col, config.period_col]
    ).reset_index(drop=True)

    # Final stats
    stats["output_rows"] = len(delta_table)
    stats["output_participants"] = delta_table[config.pid_col].nunique()
    stats["output_columns"] = len(delta_table.columns)
    stats["split_counts"] = delta_table["split"].value_counts().to_dict()
    
    rows_per_participant = delta_table.groupby(config.pid_col).size()
    stats["rows_per_participant"] = {
        "mean": float(rows_per_participant.mean()),
        "median": float(rows_per_participant.median()),
        "min": int(rows_per_participant.min()),
        "max": int(rows_per_participant.max()),
        "std": float(rows_per_participant.std()),
    }
    
    for split in ["train", "val", "test"]:
        split_data = delta_table[delta_table["split"] == split]
        split_rows = split_data.groupby(config.pid_col).size()
        if len(split_rows) > 0:
            stats[f"rows_per_participant_{split}"] = {
                "mean": float(split_rows.mean()),
                "median": float(split_rows.median()),
                "min": int(split_rows.min()),
                "max": int(split_rows.max()),
            }

    print("\n" + "="*60)
    print("BUILD COMPLETE")
    print("="*60)
    print(f"Output: {stats['output_rows']} rows, {stats['output_participants']} participants")
    print(f"Columns: {stats['output_columns']}")
    print(f"Splits: {stats['split_counts']}")

    return delta_table, stats


def validate_delta_table(df: pd.DataFrame, verbose: bool = True) -> list[str]:
    """Validate a delta table for correctness.
    
    Args:
        df: Delta table to validate
        verbose: Whether to print validation progress
    
    Returns:
        List of validation errors (empty if valid)
    """
    errors: list[str] = []

    if verbose:
        print("\n" + "="*60)
        print("VALIDATING DELTA TABLE")
        print("="*60)

    # Check required columns
    required = ["pid", "period_number", "row_name", "split", "target_cesd_delta", "prior_cesd"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        if verbose:
            print(f"❌ Missing columns: {missing}")
        return errors

    # Check no missing values in critical columns
    if verbose:
        print("\n1. Checking for missing values...")
    for col in required:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            errors.append(f"Column '{col}' has {n_missing} missing values")
            if verbose:
                print(f"   ❌ {col}: {n_missing} missing")
        elif verbose:
            print(f"   ✓ {col}: no missing")

    # Check split values
    if verbose:
        print("\n2. Checking split values...")
    valid_splits = {"train", "val", "test"}
    invalid_splits = set(df["split"].unique()) - valid_splits
    if invalid_splits:
        errors.append(f"Invalid split values: {invalid_splits}")
        if verbose:
            print(f"   ❌ Invalid splits: {invalid_splits}")
    elif verbose:
        print(f"   ✓ All splits valid: {valid_splits}")

    # Check all participants have train AND test
    if verbose:
        print("\n3. Checking train/test coverage...")
    train_pids = set(df[df['split'] == 'train']['pid'])
    test_pids = set(df[df['split'] == 'test']['pid'])
    all_pids = set(df['pid'].unique())
    
    pids_no_train = all_pids - train_pids
    pids_no_test = all_pids - test_pids
    
    if pids_no_train:
        errors.append(f"{len(pids_no_train)} participants have no training data")
        if verbose:
            print(f"   ❌ {len(pids_no_train)} participants missing train data")
    elif verbose:
        print(f"   ✓ All participants have train data")
        
    if pids_no_test:
        errors.append(f"{len(pids_no_test)} participants have no test data")
        if verbose:
            print(f"   ❌ {len(pids_no_test)} participants missing test data")
    elif verbose:
        print(f"   ✓ All participants have test data")

    # Check split temporal ordering
    if verbose:
        print("\n4. Checking temporal ordering...")
    
    temporal_errors = 0
    for pid, group in df.groupby("pid"):
        group_sorted = group.sort_values("period_number")
        splits = group_sorted["split"].tolist()

        seen = set()
        for split in splits:
            if split == "val" and "test" in seen:
                errors.append(f"pid={pid}: val period appears after test period")
                temporal_errors += 1
            if split == "train" and ("val" in seen or "test" in seen):
                errors.append(f"pid={pid}: train period appears after val/test period")
                temporal_errors += 1
            seen.add(split)
    
    if temporal_errors > 0:
        if verbose:
            print(f"   ❌ {temporal_errors} temporal ordering violations")
    elif verbose:
        print(f"   ✓ Temporal ordering correct")

    # Verify no leakage (current_cesd should not be present)
    if verbose:
        print("\n5. Checking for data leakage...")
    
    if "current_cesd" in df.columns:
        errors.append("current_cesd found in dataset - this is leakage!")
        if verbose:
            print(f"   ❌ current_cesd present (LEAKAGE - allows computing target)")
    else:
        if verbose:
            print(f"   ✓ current_cesd not present (no leakage)")
    
    # Check for other potential leakage columns
    leakage_cols = [col for col in df.columns if 'cesd' in col.lower() 
                    and col not in ['prior_cesd', 'target_cesd_delta']]
    if leakage_cols:
        if verbose:
            print(f"   ⚠️  Warning: Found other CES-D columns: {leakage_cols}")

    # Summary
    if verbose:
        print("\n" + "="*60)
        if len(errors) == 0:
            print("✅ VALIDATION PASSED")
        else:
            print(f"❌ VALIDATION FAILED: {len(errors)} errors")
        print("="*60)

    return errors


def load_and_build_delta_table(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: DeltaTableConfig | None = None,
    validate: bool = True,
    save_stats: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw data and build delta table.
    
    Args:
        input_path: Path to raw data CSV or modeling_table parquet
        output_path: Optional path to save delta table as parquet
        config: Build configuration
        validate: Whether to validate the output
        save_stats: Whether to save build statistics
    
    Returns:
        Tuple of (delta_table, stats)
    """
    input_path = Path(input_path)

    print(f"\n{'='*60}")
    print(f"DELTA TABLE BUILDER")
    print(f"{'='*60}")
    print(f"Input: {input_path}")

    # Load raw data
    if input_path.suffix == ".csv":
        df = pd.read_csv(input_path)
    elif input_path.suffix == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")

    # Build delta table
    delta_table, stats = build_delta_table(df, config)

    # Validate
    if validate:
        errors = validate_delta_table(delta_table, verbose=True)
        if errors:
            print("\n⚠️  Validation warnings (non-fatal):")
            for error in errors[:5]:
                print(f"  - {error}")
            if len(errors) > 5:
                print(f"  ... and {len(errors) - 5} more")

    # Save if output path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving outputs...")
        
        # Save as parquet (efficient)
        delta_table.to_parquet(output_path, index=False)
        print(f"  ✓ {output_path}")
        
        # Also save as CSV (human-readable)
        csv_path = output_path.with_suffix('.csv')
        delta_table.to_csv(csv_path, index=False)
        print(f"  ✓ {csv_path}")
        
        stats["output_path"] = str(output_path)
        stats["output_path_csv"] = str(csv_path)

    # Save stats
    if save_stats and output_path is not None:
        import json
        stats_path = output_path.parent / f"{output_path.stem}_stats.json"
        with open(stats_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            json.dump(stats, f, indent=2, default=str)
        stats["stats_path"] = str(stats_path)
        print(f"  ✓ {stats_path}")

    return delta_table, stats


def main() -> None:
    """CLI entrypoint for building delta table."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Build delta-based modeling table from raw data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python build_delta_table.py data/modeling_table.parquet

  # Custom output path and settings
  python build_delta_table.py data/modeling_table.parquet \\
      --output data/delta_table_final.parquet \\
      --min-rows 10 \\
      --train-ratio 0.6 \\
      --val-ratio 0.2 \\
      --test-ratio 0.2

  # Different minimum rows threshold
  python build_delta_table.py data/modeling_table.parquet \\
      --min-rows 7 \\
      --output data/delta_table_min7.parquet
        """
    )
    parser.add_argument(
        "input_path",
        help="Path to input data (CSV or parquet)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="data/delta_table.parquet",
        help="Output path for delta table (default: data/delta_table.parquet)",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=10,
        help="Minimum rows per participant (default: 10)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Fraction for training (default: 0.6)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction for validation (default: 0.2)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction for testing (default: 0.2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation checks",
    )

    args = parser.parse_args()

    config = DeltaTableConfig(
        min_rows_per_participant=args.min_rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )

    delta_table, stats = load_and_build_delta_table(
        args.input_path,
        args.output,
        config,
        validate=not args.no_validate,
        save_stats=True,
    )

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"\nInput:")
    print(f"  Rows: {stats['input_rows']}")
    print(f"  Participants: {stats['input_participants']}")
    
    pf = stats['participant_filtering']
    print(f"\nFiltering:")
    print(f"  Min rows threshold: {pf['min_rows_threshold']}")
    print(f"  Participants dropped: {pf['participants_dropped']}")
    print(f"  Rows dropped: {pf['rows_dropped']}")
    
    sc = stats['split_coverage']
    if sc['participants_removed'] > 0:
        print(f"  Additional removed: {sc['participants_removed']} (missing train/test)")
    
    print(f"\nOutput:")
    print(f"  Rows: {stats['output_rows']}")
    print(f"  Participants: {stats['output_participants']}")
    print(f"  Features: {stats['output_columns']}")
    
    print(f"\nSplits:")
    for split in ['train', 'val', 'test']:
        count = stats['split_counts'].get(split, 0)
        pct = count / stats['output_rows'] * 100 if stats['output_rows'] > 0 else 0
        print(f"  {split:5s}: {count:4d} ({pct:5.1f}%)")
    
    rpp = stats['rows_per_participant']
    print(f"\nRows per participant:")
    print(f"  Mean: {rpp['mean']:.1f}")
    print(f"  Median: {rpp['median']:.1f}")
    print(f"  Range: {rpp['min']}-{rpp['max']}")
    
    print(f"\nFiles created:")
    if 'output_path' in stats:
        print(f"  {stats['output_path']}")
    if 'output_path_csv' in stats:
        print(f"  {stats['output_path_csv']}")
    if 'stats_path' in stats:
        print(f"  {stats['stats_path']}")
    
    print(f"\n{'='*60}")
    print("✅ COMPLETE")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
