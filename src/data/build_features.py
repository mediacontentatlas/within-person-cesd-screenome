"""Build model-ready feature matrices from raw data.

Orchestrates the full preprocessing pipeline:
  1. Raw CSV -> modeling table (per-period behavioral aggregates + AR(1) lag)
  2. Modeling table -> delta table (behavioral deltas, train/val/test split)
  3. Delta table -> feature matrices (VIF screening, standardization, NPY output)

Usage:
    python -m src.data.build_features --input data/raw/data_clean.csv

Outputs (in data/processed/):
    X_{train,val,test}.npy        Feature matrices (21 base features)
    y_{train,val,test}.npy        Target vectors (CES-D delta)
    pid_{train,val,test}.npy      Participant IDs
    {train,val,test}_scaled.csv   Full scaled data (used for lag construction)
    features.txt                  Feature names
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.modeling_table import load_and_build_modeling_table, ModelingTableConfig
from src.data.delta_table import load_and_build_delta_table
from src.data.prepare_features import prepare_features


def main():
    parser = argparse.ArgumentParser(description="Build features from raw data")
    parser.add_argument("--input", default="data/raw/data_clean.csv",
                        help="Path to raw data CSV")
    parser.add_argument("--output-dir", default="data/processed",
                        help="Output directory for feature matrices")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir = Path("data")

    if not input_path.exists():
        print(f"Error: {input_path} not found")
        return 1

    # Step 1: Raw -> modeling table
    print("=" * 60)
    print("Step 1: Building modeling table")
    print("=" * 60)
    mt_path = intermediate_dir / "modeling_table.parquet"
    mt_config = ModelingTableConfig(apply_qc_filter=True)
    modeling_table, mt_stats = load_and_build_modeling_table(
        input_path, mt_path, mt_config, validate=True)
    print(f"  {mt_stats['output_rows']} rows, {mt_stats['output_participants']} participants")

    # Step 2: Modeling table -> delta table
    print("\n" + "=" * 60)
    print("Step 2: Building delta table")
    print("=" * 60)
    delta_path = intermediate_dir / "delta_table_final.parquet"
    load_and_build_delta_table(str(mt_path), str(delta_path))

    # Step 3: Delta table -> feature matrices
    print("\n" + "=" * 60)
    print("Step 3: Preparing features (VIF + standardization + split)")
    print("=" * 60)
    prepare_features(str(delta_path), str(output_dir))

    print("\n" + "=" * 60)
    print("FEATURE PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Output: {output_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
