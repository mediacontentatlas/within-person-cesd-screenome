"""Load raw tables and standardize IDs/timestamps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .schema import SCHEMA, validate_schema


def load_data(
    path: str | Path,
    validate: bool = True,
) -> pd.DataFrame:
    """Load and standardize the main dataset.

    Args:
        path: Path to CSV or parquet file
        validate: Whether to validate against schema

    Returns:
        Standardized DataFrame with canonical column names
    """
    path = Path(path)

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    df = standardize_ids(df)
    df = _standardize_timestamps(df)

    if validate:
        errors = validate_schema(df)
        if errors:
            raise ValueError(f"Schema validation failed: {errors}")

    return df


def standardize_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure participant IDs are standardized strings.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with standardized pid column
    """
    df = df.copy()

    if "pid" in df.columns:
        df["pid"] = df["pid"].astype(str).str.strip()

    if "period_number" in df.columns:
        df["period_number"] = df["period_number"].astype(int)

    return df


def _standardize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Convert timestamp columns to datetime.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with standardized timestamps
    """
    df = df.copy()

    timestamp_cols = ["survey_date", "period_start", "period_end"]
    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])

    return df


def load_raw_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all raw data tables from a directory.

    Args:
        data_dir: Directory containing raw data files

    Returns:
        Dictionary mapping table names to DataFrames
    """
    data_dir = Path(data_dir)
    tables: dict[str, pd.DataFrame] = {}

    for path in data_dir.glob("*.csv"):
        name = path.stem
        tables[name] = pd.read_csv(path)

    for path in data_dir.glob("*.parquet"):
        name = path.stem
        tables[name] = pd.read_parquet(path)

    return tables
