"""Canonical column names and types for the dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ColumnDef:
    """Definition of a single column."""

    name: str
    dtype: str
    nullable: bool = True
    description: str = ""


# Canonical schema definition
SCHEMA: dict[str, ColumnDef] = {
    # Identifiers
    "pid": ColumnDef("pid", "str", nullable=False, description="Participant ID"),
    "period_number": ColumnDef(
        "period_number", "int64", nullable=False, description="Survey period index"
    ),
    # Target
    "cesd_score": ColumnDef("cesd_score", "float64", description="CES-D depression score"),
    # Period metadata
    "days_in_period": ColumnDef("days_in_period", "int64", description="Days in observation period"),
    "active_days": ColumnDef("active_days", "int64", description="Days with active data"),
    "period_qc_label": ColumnDef("period_qc_label", "str", description="Quality control label"),
    "period_qc_binary": ColumnDef("period_qc_binary", "int64", description="QC binary flag"),
    # Demographics
    "age": ColumnDef("age", "float64", description="Participant age"),
    "gender_mode": ColumnDef("gender_mode", "str", description="Gender"),
    "ethnicity": ColumnDef("ethnicity", "str", description="Ethnicity"),
    "income_category": ColumnDef("income_category", "str", description="Income category"),
    "education_mode": ColumnDef("education_mode", "str", description="Education level"),
    # Behavioral features
    "active_day_ratio": ColumnDef("active_day_ratio", "float64", description="Ratio of active days"),
    "mean_daily_screens": ColumnDef("mean_daily_screens", "float64", description="Mean daily screens"),
    "mean_daily_unique_apps": ColumnDef(
        "mean_daily_unique_apps", "float64", description="Mean unique apps per day"
    ),
    "std_daily_unique_apps": ColumnDef(
        "std_daily_unique_apps", "float64", description="Std of unique apps per day"
    ),
    "mean_daily_switches": ColumnDef(
        "mean_daily_switches", "float64", description="Mean daily app switches"
    ),
    "std_daily_switches": ColumnDef(
        "std_daily_switches", "float64", description="Std of daily app switches"
    ),
    "mean_daily_overnight_ratio": ColumnDef(
        "mean_daily_overnight_ratio", "float64", description="Mean overnight usage ratio"
    ),
    "mean_daily_social_ratio": ColumnDef(
        "mean_daily_social_ratio", "float64", description="Mean social app ratio"
    ),
    "switches_per_screen": ColumnDef(
        "switches_per_screen", "float64", description="Switches per screen session"
    ),
    # Behavioral features (content-based)
    "clip_n_screens": ColumnDef("clip_n_screens", "int64", description="Number of screens/content pieces"),
    "clip_dispersion": ColumnDef("clip_dispersion", "float64", description="Content dispersion metric"),
}


def validate_schema(df: pd.DataFrame, required_cols: list[str] | None = None) -> list[str]:
    """Validate DataFrame against schema.

    Args:
        df: DataFrame to validate
        required_cols: Subset of columns to require. If None, only checks present columns.

    Returns:
        List of validation error messages (empty if valid)
    """
    errors: list[str] = []

    if required_cols:
        missing = set(required_cols) - set(df.columns)
        if missing:
            errors.append(f"Missing required columns: {missing}")

    for col in df.columns:
        if col in SCHEMA:
            col_def = SCHEMA[col]
            if not col_def.nullable and df[col].isna().any():
                errors.append(f"Column '{col}' has null values but is not nullable")

    return errors


def get_column_groups() -> dict[str, list[str]]:
    """Return column names grouped by category."""
    return {
        "identifiers": ["pid", "period_number"],
        "target": ["cesd_score"],
        "demographics": ["age", "gender_mode", "ethnicity", "income_category", "education_mode"],
        "behavioral": [
            "active_day_ratio",
            "mean_daily_screens",
            "mean_daily_unique_apps",
            "std_daily_unique_apps",
            "mean_daily_switches",
            "std_daily_switches",
            "mean_daily_overnight_ratio",
            "mean_daily_social_ratio",
            "switches_per_screen",
        ],
        "metadata": ["days_in_period", "active_days", "period_qc_label", "period_qc_binary"],
    }
