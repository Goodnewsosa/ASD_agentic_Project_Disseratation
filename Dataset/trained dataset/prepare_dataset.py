"""
ASD Children Dataset Preparation Script
========================================
Run this AFTER placing your downloaded CSV in this folder.

It handles two possible raw file names:
  - Autism-Child-Data.arff   (from UCI)
  - autism_screening.csv     (from Kaggle)
  - autism_data.csv          (any renamed copy)

Usage:
  python data/prepare_dataset.py --input data/raw/Autism-Child-Data.arff
  python data/prepare_dataset.py --input data/raw/autism_screening.csv

Output:
  data/asd_children_raw.csv      — original data as clean CSV
  data/asd_train.csv             — 80% stratified training split
  data/asd_test.csv              — 20% stratified test split
  data/asd_feature_info.txt      — column names, dtypes, class balance report
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# ── Feature catalogue (matches UCI variable list) ──────────────────────────
AQ10_COLS = [f"A{i}_Score" for i in range(1, 11)]  # A1_Score … A10_Score

EXPECTED_COLS = AQ10_COLS + [
    "age", "gender", "ethnicity", "jaundice",
    "austim",           # UCI spells it this way (family history)
    "contry_of_res",
    "used_app_before",
    "result",           # raw AQ-10 total (sometimes present)
    "age_desc",
    "relation",
    "Class/ASD",        # target column
]

# Columns to encode as binary (0/1)
BINARY_MAP = {
    "gender":    {"m": 0, "f": 1, "male": 0, "female": 1},
    "jaundice":  {"yes": 1, "no": 0},
    "austim":    {"yes": 1, "no": 0},   # family member with ASD
    "used_app_before": {"yes": 1, "no": 0},
    "Class/ASD": {"YES": 1, "NO": 0, "yes": 1, "no": 0, "1": 1, "0": 0},
}


def load_arff(path: Path) -> pd.DataFrame:
    """Parse a plain .arff file into a DataFrame."""
    rows, attributes, in_data = [], [], False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            up = line.upper()
            if up.startswith("@ATTRIBUTE"):
                parts = line.split()
                attributes.append(parts[1].strip("'\""))
            elif up.startswith("@DATA"):
                in_data = True
            elif in_data:
                rows.append(line.split(","))
    df = pd.DataFrame(rows, columns=attributes)
    return df


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names to match the expected schema."""
    df.columns = [c.strip().strip("'\"") for c in df.columns]
    # Some Kaggle exports use 'autism' instead of 'austim'
    rename_map = {
        "autism": "austim",
        "family_mem_with_ASD": "austim",
        "Class/ASD Traits": "Class/ASD",
        "Class": "Class/ASD",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    for col, mapping in BINARY_MAP.items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
            mapping_lower = {k.lower(): v for k, v in mapping.items()}
            df[col] = df[col].map(mapping_lower)
    return df


def add_aq10_total(df: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in AQ10_COLS if c in df.columns]
    if present and "aq10_total" not in df.columns:
        df["aq10_total"] = df[present].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    return df


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the features the RF model uses + the target."""
    model_cols = AQ10_COLS + [
        "age", "aq10_total",
        "gender",           # encoded 0/1
        "jaundice",         # encoded 0/1
        "austim",           # encoded 0/1 — family history
        "Class/ASD",        # target
    ]
    available = [c for c in model_cols if c in df.columns]
    missing = [c for c in model_cols if c not in df.columns]
    if missing:
        print(f"  WARNING: These expected columns are absent: {missing}")
    return df[available]


def report(df: pd.DataFrame, label: str) -> None:
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Shape:       {df.shape[0]} rows × {df.shape[1]} columns")
    if "Class/ASD" in df.columns:
        vc = df["Class/ASD"].value_counts()
        print(f"  Class 1 (ASD):    {vc.get(1, 0)}")
        print(f"  Class 0 (No ASD): {vc.get(0, 0)}")
    print(f"  Columns:     {list(df.columns)}")
    nulls = df.isnull().sum()
    if nulls.any():
        print(f"  Missing values:\n{nulls[nulls > 0]}")
    else:
        print("  Missing values: none")


def main(input_path: str) -> None:
    path = Path(input_path)
    if not path.exists():
        print(f"ERROR: File not found: {path}")
        print("  Place your downloaded CSV or ARFF file there and re-run.")
        sys.exit(1)

    out_dir = path.parent.parent   # data/
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading: {path}")
    if path.suffix.lower() == ".arff":
        df = load_arff(path)
    else:
        df = load_csv(path)

    df = standardise_columns(df)
    report(df, "Raw dataset")

    # Encode, add total, filter to model features
    df = encode_binary(df)
    df = add_aq10_total(df)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["Class/ASD"])
    df["Class/ASD"] = df["Class/ASD"].astype(int)
    df = select_model_features(df)
    df = df.dropna()

    report(df, "After preprocessing")

    # Save full cleaned CSV
    raw_out = out_dir / "asd_children_raw.csv"
    df.to_csv(raw_out, index=False)
    print(f"\n  Saved: {raw_out}")

    # Stratified 80/20 split
    X = df.drop("Class/ASD", axis=1)
    y = df["Class/ASD"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df  = pd.concat([X_test,  y_test],  axis=1)

    train_out = out_dir / "asd_train.csv"
    test_out  = out_dir / "asd_test.csv"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    print(f"  Saved: {train_out}  ({len(train_df)} rows)")
    print(f"  Saved: {test_out}   ({len(test_df)} rows)")

    # Feature info report
    info_out = out_dir / "asd_feature_info.txt"
    with open(info_out, "w") as fh:
        fh.write("ASD Children Dataset — Feature Summary\n")
        fh.write("=" * 50 + "\n\n")
        fh.write(f"Total instances:  {len(df)}\n")
        fh.write(f"Features:         {df.shape[1] - 1}\n")
        fh.write(f"Target:           Class/ASD  (1=ASD risk, 0=No risk)\n")
        fh.write(f"Train split:      {len(train_df)} rows\n")
        fh.write(f"Test split:       {len(test_df)} rows\n\n")
        fh.write("Columns in model feature vector:\n")
        for c in df.columns:
            fh.write(f"  {c:<20} dtype={df[c].dtype}  nulls={df[c].isnull().sum()}\n")
        fh.write("\nClass balance (full dataset):\n")
        fh.write(str(df["Class/ASD"].value_counts()) + "\n")
    print(f"  Saved: {info_out}")
    print("\nDone. Your dataset is ready for Phase 2 notebooks.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare ASD Children dataset")
    parser.add_argument("--input", required=True, help="Path to downloaded .arff or .csv file")
    args = parser.parse_args()
    main(args.input)
