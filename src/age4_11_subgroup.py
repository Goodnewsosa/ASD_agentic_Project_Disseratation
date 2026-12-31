"""Subgroup check: ages 4-11 only (the AQ-10 child form's intended range).
Applies the main tool to test rows aged 4-11 and also retrains on training rows aged 4-11. Uses the existing split."""
import json, math, warnings, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
warnings.filterwarnings("ignore")
tr = pd.read_csv("data/train_age4.csv"); te = pd.read_csv("data/test_age4.csv"); y = "Class/ASD"
def wil(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return [round(c-h, 3), round(c+h, 3)]
def met(yt, p):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    return dict(n=len(yt), acc=round(accuracy_score(yt, p), 4), ci=wil(int((yt == p).sum()), len(yt)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
GRID = {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5, 10]}
def fit(X, yy):
    return GridSearchCV(RandomForestClassifier(random_state=42, class_weight="balanced"), GRID, scoring="f1",
                        cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=2).fit(X, yy).best_estimator_
try:
    rf = joblib.load("models/rf_tool_age4.pkl"); cols = list(rf.feature_names_in_); source = "saved model"
except Exception as e:   # saved pickle needs the scikit-learn version it was built with; refit with the same recipe instead
    print("Could not load the saved model (", type(e).__name__, "); refitting the main model with the same grid and seed.")
    cols = [c for c in tr.columns if c != y]; rf = fit(tr[cols], tr[y]); source = "refitted main model"
t11, t12, r11 = te[te.age <= 11], te[te.age > 11], tr[tr.age <= 11]
out = {"main_model_source": source, "train_4_11": len(r11), "test_4_11": len(t11), "tool_on_4_11": met(t11[y].values, rf.predict(t11[cols])),
       "tool_on_12_17": met(t12[y].values, rf.predict(t12[cols]))}
out["retrained_4_11"] = met(t11[y].values, fit(r11[cols], r11[y]).predict(t11[cols]))
json.dump(out, open("results/age4_11_subgroup.json", "w"), indent=1); print(json.dumps(out, indent=1))
