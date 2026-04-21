"""Data ingestion and schema definitions."""

from .ingest import load_data, standardize_ids
from .schema import SCHEMA, validate_schema
from .modeling_table import (
    ModelingTableConfig,
    build_modeling_table,
    validate_modeling_table,
    load_and_build_modeling_table,
)
from .delta_table import (
    DeltaTableConfig,
    build_delta_table,
    validate_delta_table,
    load_and_build_delta_table,
    get_split_data,
)

__all__ = [
    "load_data",
    "standardize_ids",
    "SCHEMA",
    "validate_schema",
    "ModelingTableConfig",
    "build_modeling_table",
    "validate_modeling_table",
    "load_and_build_modeling_table",
    "DeltaTableConfig",
    "build_delta_table",
    "validate_delta_table",
    "load_and_build_delta_table",
    "get_split_data",
]
