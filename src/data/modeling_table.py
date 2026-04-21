"""Canonical modeling table builder.

Creates a clean modeling table with:
- One row per (pid, t) where t >= 2
- Target: cesd_score
- AR(1): cesd_score_lag1
- Behavioral features aggregated for (t-1, t) window
- Demographics
- QC filtering applied

This is THE source of truth for what constitutes a valid training example.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelingTableConfig:
    """Configuration for building the modeling table."""

    # Minimum period number to include (must have at least 1 lag period)
    min_period: int = 2

    # Target column
    target_col: str = "cesd_score"

    # QC filtering
    apply_qc_filter: bool = True
    qc_column: str = "period_qc_binary"
    qc_good_value: int = 0  # 0 = clean in period_qc_binary

    # Required columns that cannot be missing
    required_cols: list[str] | None = None

    # Behavioral feature columns (for aggregation)
    behavioral_cols: list[str] | None = None

    # Demographic columns (static per participant)
    demographic_cols: list[str] | None = None

    def __post_init__(self) -> None:
        if self.required_cols is None:
            self.required_cols = ["cesd_score", "active_day_ratio"]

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


def build_modeling_table(
    df: pd.DataFrame,
    config: ModelingTableConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the canonical modeling table from raw data.

    Args:
        df: Raw data with columns: pid, period_number, cesd_score, behavioral features, etc.
        config: Configuration for table building

    Returns:
        Tuple of (modeling_table DataFrame, build_stats dict)

    The modeling table contains:
        - pid: participant ID
        - period_number: the period being predicted (t)
        - cesd_score: target variable (y_t)
        - cesd_score_lag1: AR(1) term (y_{t-1})
        - behavioral features: from period t (the observation window before survey t)
        - demographics: static per participant
        - metadata: days_in_period, active_days, etc.
    """
    if config is None:
        config = ModelingTableConfig()

    stats: dict[str, Any] = {
        "input_rows": len(df),
        "input_participants": df["pid"].nunique(),
    }

    # Sort by (pid, period_number) - critical for correct lag computation
    df = df.sort_values(["pid", "period_number"]).reset_index(drop=True)

    # Create AR(1) feature: cesd_score from previous period
    df["cesd_score_lag1"] = df.groupby("pid")["cesd_score"].shift(1)

    # Filter to periods >= min_period (where we have at least 1 lag)
    df = df[df["period_number"] >= config.min_period].copy()
    stats["after_min_period_filter"] = len(df)

    # Drop rows where AR(1) is missing (first observation per participant)
    df = df[df["cesd_score_lag1"].notna()].copy()
    stats["after_lag_filter"] = len(df)

    # Apply QC filter if configured
    if config.apply_qc_filter and config.qc_column in df.columns:
        df = df[df[config.qc_column] == config.qc_good_value].copy()
        stats["after_qc_filter"] = len(df)
    else:
        stats["after_qc_filter"] = len(df)

    # Drop rows with missing required columns
    for col in config.required_cols:
        if col in df.columns:
            before = len(df)
            df = df[df[col].notna()].copy()
            stats[f"dropped_missing_{col}"] = before - len(df)

    # Select and order columns for the modeling table
    output_cols = ["pid", "period_number"]

    # Target
    output_cols.append(config.target_col)

    # AR(1)
    output_cols.append("cesd_score_lag1")

    # Behavioral features
    for col in config.behavioral_cols:
        if col in df.columns:
            output_cols.append(col)

    # Period metadata
    metadata_cols = ["days_in_period", "active_days", "period_qc_binary"]
    for col in metadata_cols:
        if col in df.columns:
            output_cols.append(col)

    # Demographics
    for col in config.demographic_cols:
        if col in df.columns:
            output_cols.append(col)

    # Build output table
    modeling_table = df[output_cols].copy()

    # Final sort (ensure strict ordering)
    modeling_table = modeling_table.sort_values(
        ["pid", "period_number"]
    ).reset_index(drop=True)

    # Final stats
    stats["output_rows"] = len(modeling_table)
    stats["output_participants"] = modeling_table["pid"].nunique()
    stats["periods_per_participant"] = (
        modeling_table.groupby("pid")["period_number"]
        .count()
        .describe()
        .to_dict()
    )
    stats["period_range"] = (
        int(modeling_table["period_number"].min()),
        int(modeling_table["period_number"].max()),
    )

    return modeling_table, stats


def validate_modeling_table(df: pd.DataFrame) -> list[str]:
    """Validate a modeling table for correctness.

    Args:
        df: Modeling table to validate

    Returns:
        List of validation errors (empty if valid)
    """
    errors: list[str] = []

    # Check required columns
    required = ["pid", "period_number", "cesd_score", "cesd_score_lag1"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return errors  # Can't proceed without required cols

    # Check no missing values in critical columns
    for col in required:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            errors.append(f"Column '{col}' has {n_missing} missing values")

    # Check AR(1) is correctly lagged
    df_sorted = df.sort_values(["pid", "period_number"])
    for pid, group in df_sorted.groupby("pid"):
        group = group.sort_values("period_number")
        if len(group) < 2:
            continue

        # Check that lag1 at period t equals score at period t-1
        for i in range(1, len(group)):
            current = group.iloc[i]
            prev = group.iloc[i - 1]

            # Only check if periods are consecutive
            if current["period_number"] == prev["period_number"] + 1:
                expected_lag = prev["cesd_score"]
                actual_lag = current["cesd_score_lag1"]

                if not np.isclose(expected_lag, actual_lag, rtol=1e-5):
                    errors.append(
                        f"AR(1) mismatch for pid={pid}, period={current['period_number']}: "
                        f"expected {expected_lag}, got {actual_lag}"
                    )

    # Check strict ordering
    if not df["period_number"].equals(df.sort_values(["pid", "period_number"])["period_number"]):
        errors.append("Table is not strictly ordered by (pid, period_number)")

    return errors


def load_and_build_modeling_table(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: ModelingTableConfig | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw data and build modeling table.

    Args:
        input_path: Path to raw data CSV
        output_path: Optional path to save modeling table as parquet
        config: Build configuration
        validate: Whether to validate the output

    Returns:
        Tuple of (modeling_table, stats)
    """
    input_path = Path(input_path)

    # Load raw data
    if input_path.suffix == ".csv":
        df = pd.read_csv(input_path)
    elif input_path.suffix == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")

    # Build modeling table
    modeling_table, stats = build_modeling_table(df, config)

    # Validate
    if validate:
        errors = validate_modeling_table(modeling_table)
        if errors:
            raise ValueError(f"Modeling table validation failed: {errors}")

    # Save if output path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        modeling_table.to_parquet(output_path, index=False)
        stats["output_path"] = str(output_path)

    return modeling_table, stats


# --- CLI for standalone execution ---

def main() -> None:
    """CLI entrypoint for building modeling table."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Build canonical modeling table from raw data"
    )
    parser.add_argument(
        "input_path",
        help="Path to input data (CSV or parquet)",
    )
    parser.add_argument(
        "-o", "--output",
        default="data/modeling_table.parquet",
        help="Output path for modeling table (default: data/modeling_table.parquet)",
    )
    parser.add_argument(
        "--min-period",
        type=int,
        default=2,
        help="Minimum period number to include (default: 2)",
    )
    parser.add_argument(
        "--no-qc-filter",
        action="store_true",
        help="Disable QC filtering",
    )
    parser.add_argument(
        "--stats-output",
        help="Path to save build statistics as JSON",
    )

    args = parser.parse_args()

    config = ModelingTableConfig(
        min_period=args.min_period,
        apply_qc_filter=not args.no_qc_filter,
    )

    print(f"Building modeling table from {args.input_path}...")
    modeling_table, stats = load_and_build_modeling_table(
        args.input_path,
        args.output,
        config,
    )

    print(f"\nBuild Statistics:")
    print(f"  Input rows: {stats['input_rows']}")
    print(f"  Input participants: {stats['input_participants']}")
    print(f"  Output rows: {stats['output_rows']}")
    print(f"  Output participants: {stats['output_participants']}")
    print(f"  Period range: {stats['period_range']}")
    print(f"\nSaved to: {args.output}")

    if args.stats_output:
        with open(args.stats_output, "w") as f:
            json.dump(stats, f, indent=2, default=str)
        print(f"Stats saved to: {args.stats_output}")


if __name__ == "__main__":
    main()
