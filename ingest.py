import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

# Allow running from any working directory 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    load_taxi_data,
    normalise_columns,
    engineer_features,
    RuleBasedValidator,
)

# CLI 

def parse_args():
    parser = argparse.ArgumentParser(
        description="Ingest and preprocess NYC TLC taxi parquet files."
    )
    parser.add_argument("--yellow", default="yellow_tripdata_2026-02.parquet",
                        help="Path to yellow taxi parquet")
    parser.add_argument("--green",  default="green_tripdata_2026-02.parquet",
                        help="Path to green taxi parquet")
    parser.add_argument("--out",    default="processed_taxi_data.parquet",
                        help="Output parquet path")
    parser.add_argument("--sample", type=int, default=0,
                        help="Row limit (0 = all rows)")
    parser.add_argument("--seed",   type=int, default=42)
    return parser.parse_args()


#  Steps 

def step_load(yellow_path: str, green_path: str) -> pd.DataFrame:
    print(f"\n[1/6] Loading data")
    print(f"      Yellow : {yellow_path}")
    print(f"      Green  : {green_path}")
    df = load_taxi_data(yellow_path, green_path)
    print(f"      Loaded {len(df):,} rows | {df.shape[1]} columns")
    return df


def step_sample(df: pd.DataFrame, sample: int, seed: int) -> pd.DataFrame:
    if sample > 0 and sample < len(df):
        print(f"\n[2/6] Sampling {sample:,} rows (seed={seed})")
        df = df.sample(sample, random_state=seed).reset_index(drop=True)
    else:
        print(f"\n[2/6] Using all {len(df):,} rows (no sampling)")
    return df


def step_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[3/6] Deduplication")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    print(f"      Removed {removed:,} duplicate rows → {len(df):,} remaining")
    return df


def step_null_report(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[4/6] Null value report")
    null_counts = df.isnull().sum()
    null_pct    = (null_counts / len(df) * 100).round(2)
    report = pd.DataFrame({"null_count": null_counts, "null_pct": null_pct})
    report = report[report["null_count"] > 0].sort_values("null_count", ascending=False)
    if report.empty:
        print("      No missing values detected.")
    else:
        print(report.to_string())

    # Impute numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
    print(f"      Numeric nulls imputed with column medians.")
    return df


def step_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[5/6] Feature engineering")
    df = engineer_features(df)

    new_cols = ["trip_duration_min", "pickup_hour", "pickup_dow",
                "speed_mph", "fare_per_mile"]
    added = [c for c in new_cols if c in df.columns]
    print(f"      Added columns: {added}")

    # Drop rows with negative trip durations
    if "trip_duration_min" in df.columns:
        before = len(df)
        df = df[df["trip_duration_min"].isna() | (df["trip_duration_min"] > 0)]
        print(f"      Dropped {before - len(df):,} rows with non-positive trip duration")

    # Clip extreme speed values
    if "speed_mph" in df.columns:
        df["speed_mph"] = df["speed_mph"].clip(upper=150)
        print(f"      speed_mph clipped at 150 mph")

    # Replace Inf values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df.reset_index(drop=True)


def step_export(df: pd.DataFrame, out_path: str) -> None:
    print(f"\n[6/6] Exporting preprocessed data")
    df.to_parquet(out_path, index=False)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"      Saved → {out_path}  ({len(df):,} rows | {size_mb:.1f} MB)")


#Summary report 
def print_summary(df: pd.DataFrame, elapsed: float) -> None:
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"  Final rows       : {len(df):,}")
    print(f"  Final columns    : {df.shape[1]}")
    print(f"  Yellow records   : {(df['taxi_type']=='yellow').sum():,}" if 'taxi_type' in df.columns else "")
    print(f"  Green  records   : {(df['taxi_type']=='green').sum():,}"  if 'taxi_type' in df.columns else "")
    print(f"  Remaining nulls  : {df.isnull().sum().sum():,}")
    print(f"  Elapsed time     : {elapsed:.1f}s")
    print("=" * 60)

    # Quick rule-based scan on the final output
    print("\nQuick rule-based validation on output:")
    validator = RuleBasedValidator()
    df_v = validator.validate(df)
    flagged = df_v["rule_flag"].sum()
    print(f"  Rule-flagged rows: {flagged:,} ({flagged/len(df)*100:.2f}%)")
    if validator.results_:
        top = sorted(validator.results_.items(), key=lambda x: -x[1])[:5]
        for rule, cnt in top:
            if cnt > 0:
                print(f"    {rule:<25}: {cnt:,}")


# Main 

def main():
    args = parse_args()
    t0   = time.time()

    # Validate input paths
    for path, label in [(args.yellow, "yellow"), (args.green, "green")]:
        if not os.path.exists(path):
            print(f"ERROR: {label} file not found: {path}")
            sys.exit(1)

    df = step_load(args.yellow, args.green)
    df = step_sample(df, args.sample, args.seed)
    df = step_deduplicate(df)
    df = step_null_report(df)
    df = step_feature_engineering(df)
    step_export(df, args.out)
    print_summary(df, time.time() - t0)


if __name__ == "__main__":
    main()
