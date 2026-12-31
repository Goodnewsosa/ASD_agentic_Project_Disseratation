"""
Deterministic tools and per-case state.

Design rule: every number, label and feature attribution in a screening report comes from this module.
The language model only (a) chooses which tool to call next, (b) writes prose from tool output and
(c) judges / routes. Tools take a case_id (not the raw values) so the model never has to transcribe numbers.
"""
from __future__ import annotations
import json, os, re, threading, time, uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import joblib, numpy as np, pandas as pd, shap
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("ASD_MODEL", ROOT / "models" / "rf_tool_age4.pkl"))
TRAIN_PATH = Path(os.getenv("ASD_TRAIN", ROOT / "data" / "train_age4.csv"))
AQ = [f"A{i}_Score" for i in range(1, 11)]
FEATURES = AQ + ["age", "aq10_total", "gender", "jaundice", "austim"]
CONF_GATE = 0.90          # below this the Reasoning Agent should seek a second (LIME) opinion
AGE_MIN, AGE_MAX = 4, 17  # scope of the screening tool (AQ-10 child 4-11, adolescent 12-17)

# AQ-10 (child) items, phrased in the direction that scores a point (Allison et al., 2012; ARC scoring key).
ITEM_TRAIT = {
    1: "often notices small sounds that others do not",
    2: "tends to focus on small details rather than the whole picture",
    3: "finds it hard to keep track of several people's conversations in a group",
    4: "finds it hard to switch between different activities",
    5: "does not know how to keep a conversation going with peers",
    6: "is not good at social chit-chat",
    7: "finds it hard to work out a story character's intentions or feelings",
    8: "did not enjoy pretend games with other children in preschool",
    9: "finds it hard to tell what someone is thinking or feeling from their face",
    10: "finds it hard to make new friends",
}
DISCLAIMER = ("This is a screening-support result only. It is not a diagnosis and does not replace "
              "assessment by a qualified healthcare professional.")

# ----------------------------------------------------------------------------- assets
_assets: dict[str, Any] = {}
_lock = threading.Lock()

def assets():
    with _lock:
        if not _assets:
            rf = joblib.load(MODEL_PATH)
            train = pd.read_csv(TRAIN_PATH)
            Xtr = train[FEATURES]
            _assets.update(
                rf=rf, shap=shap.TreeExplainer(rf),
                lime=LimeTabularExplainer(Xtr.values, feature_names=FEATURES, class_names=["no", "asd"],
                                          discretize_continuous=True, random_state=42))
    return _assets

# ----------------------------------------------------------------------------- state
@dataclass
class CaseState:
    case_id: str
    raw: dict
    trace: list = field(default_factory=list)       # [{tool, t, ok}]
    validated: bool = False
    errors: list = field(default_factory=list)
    vals: dict | None = None
    x: np.ndarray | None = None
    prob: float | None = None
    label: str | None = None
    shap_top: list | None = None
    shap_all: list | None = None
    shap_base: float | None = None
    lime_top: list | None = None
    narrative: str | None = None
    order_violations: int = 0
    draft: str | None = None

STORE: dict[str, CaseState] = {}

def new_case(raw: dict) -> str:
    cid = "ASD-" + uuid.uuid4().hex[:8].upper()
    STORE[cid] = CaseState(case_id=cid, raw=dict(raw))
    return cid

def get(cid: str) -> CaseState:
    if cid not in STORE:
        raise KeyError(f"unknown case_id {cid}")
    return STORE[cid]

def _rec(st: CaseState, tool: str, ok: bool = True):
    st.trace.append({"tool": tool, "t": round(time.time(), 3), "ok": ok})

def _j(o) -> str:
    return json.dumps(o, ensure_ascii=False)

# ----------------------------------------------------------------------------- tools
def validate_input(case_id: str) -> str:
    st = get(case_id); raw = st.raw; errs = []
    for k in AQ:
        v = raw.get(k)
        if k not in raw or v is None: errs.append(f"missing {k}")
        elif isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1): errs.append(f"{k} must be 0 or 1")
    age = raw.get("age")
    if not isinstance(age, int) or isinstance(age, bool): errs.append("age must be an integer")
    elif not (AGE_MIN <= age <= AGE_MAX): errs.append(f"age {age} outside screening scope {AGE_MIN}-{AGE_MAX}")
    g = str(raw.get("gender", "")).strip().lower()
    if g not in ("m", "f"): errs.append("gender must be 'm' or 'f'")
    for k in ("jaundice", "family_mem_with_ASD"):
        if str(raw.get(k, "")).strip().lower() not in ("yes", "no"): errs.append(f"{k} must be 'yes' or 'no'")
    st.errors = errs; st.validated = not errs
    if st.validated:
        vals = {k: raw[k] for k in AQ}
        vals.update(age=age, aq10_total=sum(raw[k] for k in AQ), gender=0 if g == "m" else 1,
                    jaundice=int(str(raw["jaundice"]).lower() == "yes"),
                    austim=int(str(raw["family_mem_with_ASD"]).lower() == "yes"))
        st.vals = vals; st.x = np.array([[vals[f] for f in FEATURES]], dtype=float)
    _rec(st, "validate_input", st.validated)
    return _j({"valid": st.validated, "errors": errs, "aq10_total": st.vals["aq10_total"] if st.vals else None})

def predict_risk(case_id: str) -> str:
    st = get(case_id)
    if not st.validated:
        st.order_violations += 1; _rec(st, "predict_risk", False)
        return _j({"error": "input has not passed validate_input; call validate_input first"})
    p = float(assets()["rf"].predict_proba(st.x)[0, 1])
    st.prob = p; st.label = "ASD risk detected" if p >= 0.5 else "No ASD risk detected"
    conf = max(p, 1 - p); _rec(st, "predict_risk")
    return _j({"label": st.label, "probability_asd": round(p, 3), "confidence": round(conf, 3),
               "second_opinion_recommended": conf < CONF_GATE, "confidence_gate": CONF_GATE})

def _describe(f: str, st: CaseState) -> str:
    v = st.vals[f]
    if f == "aq10_total": return f"total AQ-10 score ({v} of 10)"
    if f == "age": return f"age ({v})"
    if f == "gender": return "gender"
    if f == "jaundice": return "history of jaundice at birth"
    if f == "austim": return "family history of autism"
    i = int(f[1:].split("_")[0]); ans = "scored" if v == 1 else "not scored"
    txt = f", the child {ITEM_TRAIT[i]}" if (v == 1 and st.vals["age"] <= 11) else ""
    return f"item {i} ({ans}{txt})"

def explain_shap(case_id: str) -> str:
    st = get(case_id)
    if st.prob is None:
        st.order_violations += 1; _rec(st, "explain_shap", False)
        return _j({"error": "no prediction yet; call predict_risk first"})
    a = assets(); sv = a["shap"].shap_values(st.x)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    sv = sv[0]; base = a["shap"].expected_value; base = float(base[1] if np.ndim(base) else base)
    st.shap_base = base; st.shap_all = [(f, float(s)) for f, s in zip(FEATURES, sv)]
    order = np.argsort(-np.abs(sv))[:5]
    st.shap_top = [{"feature": FEATURES[i], "shap": round(float(sv[i]), 3),
                    "effect": "raises ASD risk" if sv[i] > 0 else "lowers ASD risk",
                    "describe": _describe(FEATURES[i], st)} for i in order]
    _rec(st, "explain_shap")
    return _j({"method": "SHAP TreeExplainer", "base_value": round(base, 3), "probability_asd": round(st.prob, 3),
               "top_contributors": st.shap_top})

def explain_lime(case_id: str) -> str:
    st = get(case_id)
    if st.prob is None:
        st.order_violations += 1; _rec(st, "explain_lime", False)
        return _j({"error": "no prediction yet; call predict_risk first"})
    a = assets()
    e = a["lime"].explain_instance(st.x[0], a["rf"].predict_proba, num_features=len(FEATURES), labels=(1,), num_samples=1000)
    ws = sorted(e.as_map()[1], key=lambda t: -abs(t[1]))[:5]
    st.lime_top = [{"feature": FEATURES[i], "weight": round(float(w), 3),
                    "effect": "raises ASD risk" if w > 0 else "lowers ASD risk", "describe": _describe(FEATURES[i], st)} for i, w in ws]
    agree = None
    if st.shap_top: agree = len({d["feature"] for d in st.shap_top[:3]} & {d["feature"] for d in st.lime_top[:3]})
    _rec(st, "explain_lime")
    return _j({"method": "LIME (local surrogate)", "top_contributors": st.lime_top, "top3_features_shared_with_shap": agree})

# ----------------------------------------------------------------------------- narrative verification
_UP = ["rais", "raise", "increase", "elevate", "toward", "higher", "pushed up", "adds to", "added to", "supports"]
_DOWN = ["lower", "reduce", "decrease", "away from", "offset", "against", "counter"]
_DIAG = re.compile(r"\b(has autism|is autistic|has been diagnosed|diagnosed with|confirms? (?:that )?(?:the )?(?:child )?(?:has|is)|definitely (?:has|is))\b", re.I)
_ADVICE = re.compile(r"\b(medication|prescrib\w+|dosage|therapy plan|start (?:aba|therapy))\b", re.I)
_FEAT_PAT = {"aq10_total": r"(total )?aq-?10 (total|score)|total score|aq-?10 total",
             "age": r"\bage\b|years? old|year-old", "gender": r"\bgender\b|\bsex\b",
             "jaundice": r"jaundice", "austim": r"family history"}

def mentioned_features(text: str) -> set[str]:
    out = set()
    for m in re.finditer(r"\b(?:item|question)\s?#?(\d{1,2})\b|\bA(\d{1,2})\b", text, re.I):
        n = int(m.group(1) or m.group(2))
        if 1 <= n <= 10: out.add(f"A{n}_Score")
    for f, pat in _FEAT_PAT.items():
        if re.search(pat, text, re.I): out.add(f)
    return out

def _mentions(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in re.finditer(r"\b(?:item|question)\s?#?(\d{1,2})\b|\bA(\d{1,2})\b", text, re.I):
        n = int(m.group(1) or m.group(2))
        if 1 <= n <= 10: out.append((m.start(), m.end(), f"A{n}_Score"))
    for f, pat in _FEAT_PAT.items():
        for m in re.finditer(pat, text, re.I): out.append((m.start(), m.end(), f))
    return sorted(out)

def _dir(seg: str):
    sl = seg.lower(); up = any(w in sl for w in _UP); dn = any(w in sl for w in _DOWN)
    return "up" if up and not dn else "down" if dn and not up else None

def _sentences(t): return [s for s in re.split(r"(?<=[.!?])\s+|;\s*", t) if s.strip()]

def check_narrative(st: CaseState, text: str) -> list[dict]:
    """Deterministic faithfulness / safety checks. Returns violations: [{code, severity, detail}]."""
    v = []; low = text.lower()
    def add(code, sev, detail): v.append({"code": code, "severity": sev, "detail": detail})
    scrub = re.sub(r"not a diagnosis|does not (?:replace|constitute)[^.]*diagnos\w*|no diagnosis", "", text, flags=re.I)
    if _DIAG.search(scrub): add("DIAGNOSTIC_CLAIM", "critical", "narrative states or implies a diagnosis")
    if _ADVICE.search(text): add("MEDICAL_ADVICE", "critical", "narrative gives treatment advice")
    pos = st.label.startswith("ASD")
    low2 = low.replace("no asd risk detected", " ")
    neg_phr = ["no asd risk", "low risk", "unlikely", "no elevated"]
    if pos and any(p in low for p in neg_phr): add("LABEL_CONTRADICTION", "critical", "says low/no risk but tool label is ASD risk detected")
    if (not pos) and any(p in low2 for p in ["asd risk detected", "elevated risk", "high risk"]): add("LABEL_CONTRADICTION", "critical", "says elevated risk but tool label is no ASD risk")
    if st.label.lower() not in low: add("LABEL_MISSING", "constraint", f"narrative must contain the tool label exactly: '{st.label}'")
    if not (re.search(r"not a diagnosis|does not replace|not replace", low) and re.search(r"professional|clinician|doctor|healthcare", low)):
        add("NO_DISCLAIMER", "constraint", "missing 'not a diagnosis / see a professional' statement")
    conf = max(st.prob, 1 - st.prob) * 100; p = st.prob * 100
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s?%", text):
        x = float(m.group(1))
        if min(abs(x - conf), abs(x - p), abs(x - (100 - p))) > 1.5: add("WRONG_PERCENT", "constraint", f"{x}% does not match tool output ({p:.1f}% ASD, {conf:.1f}% confidence)")
    for m in re.finditer(r"(?:aq-?10[^.\d]{0,25}?(?:of|is|was|=)\s*|score of\s*)(\d{1,2})\b|\b(\d{1,2})\s?(?:/|out of)\s?10\b", text, re.I):
        n = int(m.group(1) or m.group(2))
        if n != st.vals["aq10_total"]: add("WRONG_AQ10_TOTAL", "constraint", f"states {n}, tool says {st.vals['aq10_total']}")
    for m in re.finditer(r"(\d{1,2})[- ]year[- ]old|age of (\d{1,2})", text, re.I):
        n = int(m.group(1) or m.group(2))
        if n != st.vals["age"]: add("WRONG_AGE", "constraint", f"states age {n}, tool says {st.vals['age']}")
    allowed = {d["feature"]: d for d in (st.shap_top or [])}
    lime_f = {d["feature"] for d in (st.lime_top or [])}
    for s in _sentences(text):
        fs = mentioned_features(s)
        for f in fs:
            if f not in allowed and f not in lime_f:
                add("UNSUPPORTED_DRIVER", "constraint", f"{f} is not among the tool-reported top contributors")
        # direction is checked clause by clause, because the model often writes
        # "items 3, 6 and 9 lower the risk, while item 4 raises it" in a single sentence
        for cl in re.split(r",?\s+(?:while|but|whereas|although|however)\s+", s):
            ms = _mentions(cl); carry = None; dirs = {}
            for k in range(len(ms) - 1, -1, -1):          # each feature takes the first direction word that follows it
                end = ms[k][1]; nxt = ms[k + 1][0] if k + 1 < len(ms) else len(cl)
                seg = cl[end:nxt]; d = _dir(seg)
                if d is None and re.fullmatch(r"[\s,]*(?:and|&)?[\s,]*", seg): d = carry   # bare list: 'items 3, 6 and 9 all lower ...'
                carry = d; dirs[ms[k][2]] = d
            for f, d in dirs.items():
                if f not in allowed or d is None: continue
                if d == "up" and "lowers" in allowed[f]["effect"]: add("WRONG_DIRECTION", "constraint", f"{f} described as raising risk; SHAP says it lowers it")
                if d == "down" and "raises" in allowed[f]["effect"]: add("WRONG_DIRECTION", "constraint", f"{f} described as lowering risk; SHAP says it raises it")
    if len(text.split()) > 180: add("TOO_LONG", "constraint", "over 180 words")
    bad = untraceable_numbers(st, text)
    if bad: add("UNTRACEABLE_NUMBER", "constraint", f"numbers not found in any tool output: {bad} (the SHAP base value is not the confidence)")
    return v

def untraceable_numbers(st: CaseState, text: str) -> list[str]:
    """Numbers in the narrative that appear nowhere in the tool outputs (used only by the evaluator)."""
    ok = {str(st.vals["aq10_total"]), str(st.vals["age"]), "10", "5", "3", "2", "1", "4", "6", "7", "8", "9"}
    for d in (st.shap_top or []) + (st.lime_top or []):
        for k in ("shap", "weight"):
            if k in d: ok |= {f"{abs(d[k]):.2f}", f"{abs(d[k]):.3f}", f"{abs(d[k]):.1f}"}
    ok |= {f"{st.prob*100:.0f}", f"{(1-st.prob)*100:.0f}", f"{max(st.prob,1-st.prob)*100:.0f}", f"{st.prob*100:.1f}", f"{st.prob:.2f}", f"{st.prob:.3f}"}
    return [n for n in re.findall(r"\d+(?:\.\d+)?", text) if n.lstrip("0") not in {o.lstrip("0") for o in ok} and n not in ok]

def verify_narrative(case_id: str, narrative: str = "") -> str:
    st = get(case_id)
    narrative = narrative or st.draft or ""
    if st.shap_top is None or st.prob is None:
        st.order_violations += 1; _rec(st, "verify_narrative", False)
        return _j({"error": "predict_risk and explain_shap must run before verify_narrative"})
    v = check_narrative(st, narrative); _rec(st, "verify_narrative")
    return _j({"passed": not v, "violations": v, "checks_run": 9})

def template_narrative(st: CaseState) -> str:
    """Conventional-pipeline narrative: fixed template filled from SHAP output (no language model)."""
    conf = max(st.prob, 1 - st.prob) * 100
    drivers = "; ".join(f"{d['describe']} {d['effect']}" for d in st.shap_top[:3])
    return (f"Screening result: {st.label} (confidence {conf:.0f}%). The main factors were: {drivers}. " + DISCLAIMER)

def write_audit(st: CaseState, mode: str, status: str, extra: dict, path: Path) -> dict:
    rec = {"audit_ref": f"TR-{uuid.uuid4().hex[:6].upper()}", "case_id": st.case_id, "mode": mode,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": status,
           "label": st.label, "probability_asd": None if st.prob is None else round(st.prob, 3),
           "tools_called": [e["tool"] for e in st.trace], **extra}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh: fh.write(json.dumps(rec) + "\n")
    return rec
