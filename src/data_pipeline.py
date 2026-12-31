"""
Leakage-safe data pipeline for the ASD screening study.
Order of operations (each stage logs its record count):
  S0  load combined CSV
  S1  keep ages 1-17
  S2  encode + build aq10_total
  S3  remove exact duplicate rows            (before splitting, so no row can sit in both sets)
  S4  stratified 80/20 split                 (before any resampling or tuning)
  S5  train-only operations (CV tuning); the test set is touched once, at the end
No SMOTE is applied: after de-duplication the minority share is reported and
imbalance is handled with class_weight='balanced' inside the training set only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
AQ = [f"A{i}_Score" for i in range(1, 11)]
FEATURES = AQ + ["age", "aq10_total", "gender", "jaundice", "austim"]

def build(csv_path, age_min=1, age_max=17, drop_dupes=True):
    log = []
    raw = pd.read_csv(csv_path, low_memory=False)
    log.append(("S0 combined file loaded", len(raw)))
    df = raw.rename(columns={"Age": "age", "Sex": "gender", "Jauundice": "jaundice",
                             "Family_ASD": "austim", "Class": "Class/ASD"})
    for i in range(1, 11):
        df = df.rename(columns={f"A{i}": f"A{i}_Score"})
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df[(df.age >= age_min) & (df.age <= age_max)].copy()
    log.append((f"S1 ages {age_min}-{age_max}", len(df)))
    enc = lambda s, m: s.astype(str).str.strip().str.lower().map(m)
    df["gender"] = enc(df["gender"], {"m": 0, "f": 1})
    df["jaundice"] = enc(df["jaundice"], {"yes": 1, "no": 0})
    df["austim"] = enc(df["austim"], {"yes": 1, "no": 0})
    df["Class/ASD"] = enc(df["Class/ASD"], {"yes": 1, "no": 0})
    df = df.dropna(subset=AQ + ["age", "gender", "jaundice", "austim", "Class/ASD"])
    df["aq10_total"] = df[AQ].sum(axis=1)
    df = df[FEATURES + ["Class/ASD"]].astype(int)
    log.append(("S2 encoded, complete cases", len(df)))
    n_dup = int(df.duplicated().sum())
    if drop_dupes:
        df = df.drop_duplicates().reset_index(drop=True)
    log.append((f"S3 exact duplicates removed ({n_dup})", len(df)))
    X, y = df[FEATURES], df["Class/ASD"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    log.append(("S4a training set", len(Xtr)))
    log.append(("S4b test set (untouched, no resampling)", len(Xte)))
    # hard checks
    key = lambda d: set(map(tuple, d.values))
    overlap = len(key(Xtr) & key(Xte))
    assert overlap == 0 or not drop_dupes, f"{overlap} rows in both sets"
    return df, Xtr, Xte, ytr, yte, log, n_dup, overlap

if __name__ == "__main__":
    out = {}
    csv = sys.argv[1]; AGE_MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    df, Xtr, Xte, ytr, yte, log, n_dup, ov = build(csv, age_min=AGE_MIN)
    out["stages"] = log
    out["classes_full"] = df["Class/ASD"].value_counts().to_dict()
    out["classes_train"] = ytr.value_counts().to_dict()
    out["classes_test"] = yte.value_counts().to_dict()
    out["train_test_overlap_rows"] = ov
    out["dupes_removed"] = n_dup
    out["age_group_vs_class"] = (pd.crosstab(pd.cut(df.age, [0, 3, 11, 17], labels=["1-3", "4-11", "12-17"]),
                                            df["Class/ASD"]).to_dict())
    # labelling-rule check on the de-duplicated data
    rule = ((df.age >= 4) & (df.aq10_total >= 7)).astype(int)
    out["label_equals_rule_age>=4_and_aq10>=7"] = float((rule == df["Class/ASD"]).mean())
    out["label_equals_published_cutoff_aq10>=6"] = float(((df.aq10_total >= 6).astype(int) == df["Class/ASD"]).mean())
    # original (pre-fix) split for comparison: how many test rows were also in train
    orig = build(csv, age_min=AGE_MIN, drop_dupes=False)
    out["ORIGINAL_NO_DEDUPE"] = {"n": len(orig[0]), "train": len(orig[1]), "test": len(orig[2]),
                                  "test_rows_identical_to_a_train_row":
                                  int(orig[2].merge(orig[1].drop_duplicates(), on=FEATURES, how="inner").shape[0])}
    Path(f"results/data_pipeline_age{AGE_MIN}.json").write_text(json.dumps(out, indent=2, default=str))
    pd.concat([Xtr, ytr], axis=1).to_csv(f"data/train_age{AGE_MIN}.csv", index=False)
    pd.concat([Xte, yte], axis=1).to_csv(f"data/test_age{AGE_MIN}.csv", index=False)
    print(json.dumps(out, indent=2, default=str))
