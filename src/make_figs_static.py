"""Figures that do not depend on the LLM run: data flow (record counts), architecture, PPAS workflow, SHAP, ablation."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 200, "figure.dpi": 100})
INK, MUTED, SURF = "#191919", "#666666", "#ffffff"
BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
TINT = {"blue": "#e4effb", "orange": "#fdeadf", "aqua": "#dcf5ef", "violet": "#ebe7fb", "grey": "#f1f1f1", "yellow": "#fdf1d4", "red": "#fbe3e3"}

import textwrap
def box(ax, x, y, w, h, text, fc="#f1f1f1", ec="#999999", fs=8.5, bold=False, lw=1.1, align="center", fig_w=11.0, x_units=22.0):
    cpu = (fig_w / x_units) * 72 / (fs * 0.60)       # characters per axis unit at this font size
    text = "\n".join(textwrap.fill(p, max(8, int(w * cpu * 0.80))) if p else "" for p in text.split("\n"))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + (w / 2 if align == "center" else 0.12), y + h / 2, text, ha=align, va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)

def arrow(ax, p, q, color="#555555", style="-|>", lw=1.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ Fig: data flow
d = json.load(open("results/data_pipeline_age4.json")); st = dict(d["stages"])
fig, ax = plt.subplots(figsize=(7.6, 8.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 11.6); ax.axis("off")
ax.text(0.1, 11.2, "Record counts at each preprocessing stage (primary scope: ages 4 to 17)", fontsize=10, fontweight="bold", va="center")
W = dict(fig_w=7.6, x_units=10.0)
xs, w = 0.1, 6.6; xc = xs + w / 2
rows = [(9.35, f"S0  Combined screening file loaded: n = {st['S0 combined file loaded']:,} rows, 15 columns", "grey"),
        (7.9, f"S1  Keep ages 4 to 17: n = {st['S1 ages 4-17']:,}  (4,259 rows removed: ages 1 to 3 or over 17)", "grey"),
        (6.45, f"S2  Encode fields, drop incomplete rows: n = {st['S2 encoded, complete cases']:,}  (0 rows lost)", "grey"),
        (5.0, f"S3  Remove exact duplicate rows: n = {st['S3 exact duplicates removed (242)']:,}  (242 duplicates removed)", "grey"),
        (3.55, "S4  Stratified 80/20 split, seed 42. Done BEFORE any tuning or model fitting.", "blue")]
for y, t, c in rows: box(ax, xs, y, w, 1.1, t, fc=TINT[c], ec=BLUE if c == "blue" else "#999999", fs=8.6, **W)
for y0, y1 in [(9.35, 9.0), (7.9, 7.55), (6.45, 6.1), (5.0, 4.65)]: arrow(ax, (xc, y0), (xc, y1 + 0.0))
arrow(ax, (xc - 1.2, 3.55), (1.9, 2.95)); arrow(ax, (xc + 1.2, 3.55), (5.0, 2.95))
box(ax, 0.1, 0.9, 3.8, 2.05, f"Training set: n = {d['classes_train']['0'] + d['classes_train']['1']:,}\nclass 0: {d['classes_train']['0']}, class 1: {d['classes_train']['1']}\n5-fold CV grid search on this set only. class_weight = balanced (no SMOTE).", fc=TINT["blue"], ec=BLUE, fs=8.2, **W)
box(ax, 4.1, 0.9, 3.8, 2.05, f"Test set: n = {d['classes_test']['0'] + d['classes_test']['1']:,}\nclass 0: {d['classes_test']['0']}, class 1: {d['classes_test']['1']}\nNever resampled or tuned on; evaluated once. Overlap with training: {d['train_test_overlap_rows']} rows.", fc=TINT["orange"], ec=ORANGE, fs=8.2, **W)
box(ax, 7.2, 5.0, 2.7, 4.45, "Sensitivity scope (ages 1 to 17)\n\n2,870 rows after the age filter\n2,349 after duplicates removed\nTrain 1,879, test 470\n\nSame pipeline and seed.", fc=TINT["grey"], ec="#999999", fs=7.8, **W)
ax.text(0.1, 0.35, "Superseded split, for comparison: 1,816 rows split 1,452 / 364 with no de-duplication;\n70 of the 364 test rows were identical to a training row.", fontsize=7.4, color=MUTED, style="italic", va="center")
plt.savefig("figures/fig_data_flow.png", bbox_inches="tight", facecolor=SURF); plt.close()

# ------------------------------------------------------------------ Fig: architecture
fig, ax = plt.subplots(figsize=(11, 8.2)); ax.set_xlim(0, 22); ax.set_ylim(0, 16.4); ax.axis("off")
ax.text(0.2, 16.0, "Architecture of the trustworthy agentic screening framework", fontsize=12, fontweight="bold", va="center")
box(ax, 0.2, 13.4, 4.2, 1.7, "Caregiver or clinician\nPOST /screen\n(FastAPI)", fc=TINT["grey"], fs=8.2)
box(ax, 5.4, 13.4, 11.6, 1.7, "ORCHESTRATOR AGENT (Llama 3 8B)\nChooses PROCEED or REJECT after validation, and FINALISE, RETRY or ESCALATE after audit. Python bounds it: at most 2 retries; only allowed decisions accepted.", fc=TINT["violet"], ec=VIOLET, fs=8.2)
box(ax, 18.0, 13.4, 3.8, 1.7, "CASE STATE STORE\ninput, prediction, SHAP, LIME, draft, tool trace", fc=TINT["yellow"], ec=YEL, fs=7.8)
ys, wid = 8.6, 5.0
ag = [("DATA AGENT", "PERCEIVE\nChecks the input is complete and in range (ages 4 to 17)", "validate_input"),
      ("SCREENING AGENT", "PLAN AND ACT\nObtains the Random Forest risk prediction", "predict_risk"),
      ("REASONING AGENT", "PLAN AND ACT\nChooses SHAP, plus LIME when confidence is below 0.90, then writes the narrative", "explain_shap\nexplain_lime"),
      ("TRUST AUDITOR", "SELF-CORRECT\nChecks the narrative against tool output; a failure triggers rewrite or escalation", "verify_narrative")]
for i, (n, desc, tool) in enumerate(ag):
    x = 0.2 + i * 5.6
    box(ax, x, ys + 1.9, wid, 2.6, f"{n}\n{desc}", fc=TINT["blue"], ec=BLUE, fs=8.2)
    box(ax, x + 0.7, ys - 0.5, wid - 1.4, 1.6, f"TOOL (Python)\n{tool}", fc=TINT["aqua"], ec=AQUA, fs=8)
    arrow(ax, (x + wid / 2, ys + 1.9), (x + wid / 2, ys + 1.1), color=GREEN)
    arrow(ax, (x + wid / 2, 13.4), (x + wid / 2, ys + 4.5), color=VIOLET, ls="--")
    if i < 3: arrow(ax, (x + wid, ys + 3.2), (x + 5.6, ys + 3.2), color="#555555")
box(ax, 0.2, 4.6, 10.6, 2.4, "DETERMINISTIC TOOLS: Random Forest (scikit-learn), SHAP TreeExplainer and LIME. Tools take only a case_id and read or write the state store, so the language model never copies or computes a number. Every figure in a report comes from a tool.", fc=TINT["aqua"], ec=AQUA, fs=8.2)
box(ax, 11.2, 4.6, 10.6, 2.4, "LLM LAYER: every agent is a CrewAI Agent, Task and Crew running the same Llama 3 8B Instruct, served locally by Ollama and forced into CrewAI's ReAct text mode for tool calls (plain llama3 has no native function-calling API). Temperature 0.1.", fc=TINT["violet"], ec=VIOLET, fs=8.2)
box(ax, 0.2, 2.2, 21.6, 1.9, "GUARDRAILS (Python, independent of the model): tools refuse out-of-order calls; an agent that skips its tool is overridden and the override is logged; JSON format check on the narrative; faithfulness checks on label, percentages and decimals, AQ-10 total, age, cited drivers, direction of effect, disclaimer, no diagnosis, length.", fc=TINT["red"], ec=RED, fs=8.2)
box(ax, 0.2, 0.2, 21.6, 1.4, "AUDIT LOG (JSON lines): audit reference, case_id, mode, status, label, probability, tools called, retries, orchestrator decisions, overrides", fc=TINT["grey"], fs=8.2)
arrow(ax, (4.4, 14.25), (5.4, 14.25)); arrow(ax, (17.0, 14.25), (18.0, 14.25), style="<|-|>", color=YEL)
plt.savefig("figures/fig_architecture.png", bbox_inches="tight", facecolor=SURF); plt.close()

# ------------------------------------------------------------------ Fig: PPAS workflow
fig, ax = plt.subplots(figsize=(11, 7.8)); ax.set_xlim(0, 22); ax.set_ylim(0, 15.4); ax.axis("off")
ax.text(0.2, 15.0, "End-to-end workflow and the Perceive, Plan, Act, Self-Correct (PPAS) cycle", fontsize=12, fontweight="bold", va="center")
cols = [(0.2, "PERCEIVE", "blue", BLUE), (5.8, "PLAN", "aqua", AQUA), (11.4, "ACT", "orange", ORANGE), (17.0, "SELF-CORRECT", "violet", VIOLET)]
W4 = 4.8
for x, lab, c, ec in cols: box(ax, x, 13.2, W4, 0.9, lab, fc=TINT[c], ec=ec, bold=True, fs=9.5)
box(ax, 0.2, 10.4, W4, 2.3, "1. Request arrives. The Data Agent calls validate_input(case_id).", fc="#ffffff", ec=BLUE)
box(ax, 0.2, 7.3, W4, 2.5, "2. The Orchestrator decides PROCEED or REJECT. Its decision is checked against the tool result.", fc=TINT["violet"], ec=VIOLET)
box(ax, 5.8, 10.4, W4, 2.3, "3. The Screening Agent calls predict_risk(case_id).", fc="#ffffff", ec=AQUA)
box(ax, 5.8, 7.3, W4, 2.5, "4. The Reasoning Agent plans: SHAP always, and LIME as well when confidence is below 0.90 (tool choice by the LLM).", fc=TINT["violet"], ec=VIOLET)
box(ax, 11.4, 10.4, W4, 2.3, "5. The Reasoning Agent calls the chosen explanation tools and drafts the narrative from tool output only.", fc="#ffffff", ec=ORANGE)
box(ax, 17.0, 10.4, W4, 2.3, "6. The Trust Auditor calls verify_narrative(case_id): label, numbers, age, drivers, direction, disclaimer, no diagnosis.", fc="#ffffff", ec=VIOLET)
box(ax, 17.0, 7.3, W4, 2.5, "7. The Orchestrator decides: pass leads to FINALISE; fail leads to RETRY (at most 2), then ESCALATE.", fc=TINT["violet"], ec=VIOLET)
box(ax, 0.2, 3.4, W4, 2.4, "REJECT: no report. Reason logged, e.g. age outside 4 to 17, or a missing or non-binary item.", fc=TINT["red"], ec=RED)
box(ax, 11.4, 3.4, W4, 2.4, "ESCALATE: no narrative issued. Case flagged for human review with label and probability only.", fc=TINT["yellow"], ec=YEL)
box(ax, 17.0, 3.4, W4, 2.4, "FINALISE: report released with an audit reference. Every number is traceable to a tool.", fc=TINT["aqua"], ec=AQUA)
arrow(ax, (2.6, 10.4), (2.6, 9.8)); arrow(ax, (8.2, 10.4), (8.2, 9.8)); arrow(ax, (19.4, 10.4), (19.4, 9.8))
arrow(ax, (5.0, 9.8), (6.6, 10.4)); arrow(ax, (10.6, 9.8), (12.2, 10.4)); arrow(ax, (16.2, 11.55), (17.0, 11.55))
arrow(ax, (2.6, 7.3), (2.6, 5.8), color=RED); arrow(ax, (19.4, 7.3), (19.4, 5.8), color=GREEN); arrow(ax, (17.6, 7.3), (14.4, 5.8), color=YEL)
ax.plot([17.0, 13.9], [8.5, 8.5], color=RED, lw=1.6); arrow(ax, (13.9, 8.5), (13.9, 10.4), color=RED, lw=1.6)
ax.text(15.4, 8.0, "RETRY with the\nviolation list", fontsize=8, color=RED, ha="center", va="top", style="italic")
ax.text(0.2, 2.5, "Where autonomy sits: the LLM chooses which tool to call and when, whether LIME is needed, what to write, and which Orchestrator decision to take.\nPython decides what is allowed: tool prerequisites, the retry bound and the pass or fail verdict. When an agent skips its tool, Python runs the tool and\nlogs an override, so a report is never built on an unverified claim.", fontsize=8.4, va="top", linespacing=1.45)
plt.savefig("figures/fig_ppas_workflow.png", bbox_inches="tight", facecolor=SURF); plt.close()

# ------------------------------------------------------------------ SHAP bar (test set, ages 4-17)
import pandas as pd
F = ["A1_Score", "A2_Score", "A3_Score", "A4_Score", "A5_Score", "A6_Score", "A7_Score", "A8_Score", "A9_Score", "A10_Score", "age", "aq10_total", "gender", "jaundice", "austim"]
sv = np.load("results/shap_test_age4.npy"); sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
m = np.abs(sv).mean(0); o = np.argsort(m)[::-1][:10]
nice = {"aq10_total": "AQ-10 total score", "age": "Age", "gender": "Sex", "jaundice": "Jaundice at birth", "austim": "Family history of ASD"}
lab = [nice.get(F[i], f"Item {F[i].split('_')[0][1:]}") for i in o]
fig, ax = plt.subplots(figsize=(6.4, 3.8)); ax.barh(range(len(o))[::-1], m[o], color=BLUE, height=0.62)
for yy, v in zip(range(len(o))[::-1], m[o]): ax.text(v + 0.004, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(o))[::-1]); ax.set_yticklabels(lab, fontsize=8.5); ax.set_xlabel("Mean absolute SHAP value (effect on predicted probability of ASD risk)", fontsize=8.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlim(0, m[o].max() * 1.15); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
plt.savefig("figures/fig_shap_global.png", bbox_inches="tight", facecolor=SURF); plt.close()

# ------------------------------------------------------------------ ablation
r = json.load(open("results/rf_experiments_age4.json"))
def g(k, f): 
    v = r[k]; return v.get(f) if isinstance(v, dict) else None
print({k: (list(r[k].keys())[:8] if isinstance(r[k], dict) else r[k]) for k in ["A_all_features", "baseline_rule_aq10>=7", "B_without_aq10_total", "D_items_and_demographics_only", "baseline_aq10_total>=6_only", "baseline_majority_class"]})
