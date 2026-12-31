"""RF as the predictive TOOL: tuned on train only (5-fold CV), evaluated once on the untouched test set.
Also: honest baselines, ablations, SHAP + LIME agreement. Writes results/rf_experiments.json"""
import json, math, time, warnings
import numpy as np, pandas as pd, joblib, shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from lime.lime_tabular import LimeTabularExplainer
import sys; sys.path.insert(0, "src")
from data_pipeline import build, FEATURES
warnings.filterwarnings("ignore")
CSV = sys.argv[1]; AGE_MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 4; SUF = f"age{AGE_MIN}"
SEED = 42

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(c-h, 4), round(c+h, 4)]

def metrics(y, p, prob):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return dict(n=int(len(y)), accuracy=round(accuracy_score(y, p), 4), acc_ci95=wilson(int((y == p).sum()), len(y)),
                precision=round(precision_score(y, p), 4), recall=round(recall_score(y, p), 4),
                f1=round(f1_score(y, p), 4), roc_auc=round(roc_auc_score(y, prob), 4),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def fit_tune(Xtr, ytr):
    grid = {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5, 10]}
    gs = GridSearchCV(RandomForestClassifier(random_state=SEED, class_weight="balanced"), grid, scoring="f1",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=2)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, gs.best_params_, round(gs.best_score_, 4)

res = {}
df, Xtr, Xte, ytr, yte, log, n_dup, ov = build(CSV, age_min=AGE_MIN)

# ---- A. main model: all 15 features
rf, bp, cv = fit_tune(Xtr, ytr)
pred, prob = rf.predict(Xte), rf.predict_proba(Xte)[:, 1]
res["A_all_features"] = dict(best_params=bp, cv_f1=cv, test=metrics(yte, pred, prob))
joblib.dump(rf, f"models/rf_tool_{SUF}.pkl")
Xtr.assign(**{"Class/ASD": ytr}).to_csv(f"data/train_{SUF}.csv", index=False)
Xte.assign(**{"Class/ASD": yte}).to_csv(f"data/test_{SUF}.csv", index=False)

# ---- baselines on the same test set
rule = (Xte.aq10_total >= 7).astype(int) if AGE_MIN >= 4 else ((Xte.age >= 4) & (Xte.aq10_total >= 7)).astype(int)
res["baseline_rule_aq10>=7"] = metrics(yte, rule, rule)
maj = np.zeros(len(yte), int)
res["baseline_majority_class"] = dict(accuracy=round(accuracy_score(yte, maj), 4))
cut = (Xte.aq10_total >= 6).astype(int)   # the published AQ-10 cut-off applied to every age
res["baseline_aq10_total>=6_only"] = metrics(yte, cut, cut)

# ---- B. ablation: drop aq10_total (items stay)
cols = [c for c in FEATURES if c != "aq10_total"]
rfB, bpB, cvB = fit_tune(Xtr[cols], ytr)
res["B_without_aq10_total"] = dict(best_params=bpB, cv_f1=cvB,
    test=metrics(yte, rfB.predict(Xte[cols]), rfB.predict_proba(Xte[cols])[:, 1]))

if AGE_MIN < 4:
  m_tr, m_te = Xtr.age >= 4, Xte.age >= 4
  rfC, bpC, cvC = fit_tune(Xtr[m_tr], ytr[m_tr])
  res["C_ages_4_to_17_only"] = dict(best_params=bpC, cv_f1=cvC, n_train=int(m_tr.sum()), n_test=int(m_te.sum()),
      test=metrics(yte[m_te], rfC.predict(Xte[m_te]), rfC.predict_proba(Xte[m_te])[:, 1]))

# ---- D. ablation: drop BOTH aq10_total and age (items + demographics only)
colsD = [c for c in FEATURES if c not in ("aq10_total", "age")]
rfD, bpD, cvD = fit_tune(Xtr[colsD], ytr)
res["D_items_and_demographics_only"] = dict(best_params=bpD, cv_f1=cvD,
    test=metrics(yte, rfD.predict(Xte[colsD]), rfD.predict_proba(Xte[colsD])[:, 1]))

# ---- SHAP (model A, test set)
expl = shap.TreeExplainer(rf)
sv = expl.shap_values(Xte)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
base = expl.expected_value
base = float(base[1] if np.ndim(base) else base)
np.save(f"results/shap_test_{SUF}.npy", sv)
mean_abs = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
res["shap"] = dict(n_explained=int(len(Xte)), base_value=round(base, 4), mean_abs=mean_abs.round(4).to_dict(),
                   additivity_max_abs_err=float(np.abs(sv.sum(1) + base - rf.predict_proba(Xte)[:, 1]).max()))
# ---- LIME vs SHAP agreement (every test instance)
lime = LimeTabularExplainer(Xtr.values, feature_names=FEATURES, class_names=["no", "asd"],
                            discretize_continuous=True, random_state=SEED)
t0 = time.time(); top1 = []; ov3 = []; rho = []
for i in range(len(Xte)):
    e = lime.explain_instance(Xte.values[i], rf.predict_proba, num_features=len(FEATURES), labels=(1,), num_samples=2000)
    w = np.zeros(len(FEATURES))
    for idx, val in e.as_map()[1]: w[idx] = abs(val)
    s = np.abs(sv[i])
    top1.append(int(np.argmax(w) == np.argmax(s)))
    ov3.append(len(set(np.argsort(-w)[:3]) & set(np.argsort(-s)[:3])) / 3)
    r = spearmanr(w, s).correlation
    rho.append(0.0 if np.isnan(r) else float(r))
res["lime_vs_shap"] = dict(n=len(Xte), top1_agreement=round(float(np.mean(top1)), 4), top3_overlap=round(float(np.mean(ov3)), 4),
    spearman_mean=round(float(np.mean(rho)), 4), seconds=round(time.time()-t0, 1))
json.dump(res, open(f"results/rf_experiments_{SUF}.json", "w"), indent=2)
print(json.dumps(res, indent=1))
