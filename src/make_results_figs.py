"""Results figures. Reads results/rf_experiments_age4.json, results_llm/agentic_results*.json. FLIP_FIXED=1 once the corrected flip test is in."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = {"conventional": "#9aa3ad", "single_agent": "#f47230", "multi_agent": "#257de0"}
N = {"conventional": "Conventional ML + SHAP", "single_agent": "Single-agent", "multi_agent": "Multi-agent (proposed)"}
res = json.load(open("results_llm/agentic_results.json")); runs = json.load(open("results_llm/agentic_results_runs.json")); rf = json.load(open("results/rf_experiments_age4.json"))
os.makedirs("figures", exist_ok=True)

# --- RF ablation
items = [("Majority class", rf["baseline_majority_class"]["accuracy"], None, "#c9c9c9"),
         ("Published cut-off\nAQ-10 total ≥ 6", rf["baseline_aq10_total>=6_only"]["accuracy"], rf["baseline_aq10_total>=6_only"]["f1"], "#c9c9c9"),
         ("RF without total\nand age", rf["D_items_and_demographics_only"]["test"]["accuracy"], rf["D_items_and_demographics_only"]["test"]["f1"], "#6a4ce2"),
         ("RF without\nAQ-10 total", rf["B_without_aq10_total"]["test"]["accuracy"], rf["B_without_aq10_total"]["test"]["f1"], "#6a4ce2"),
         ("RF, all 15\nfeatures", rf["A_all_features"]["test"]["accuracy"], rf["A_all_features"]["test"]["f1"], "#257de0"),
         ("Labelling rule\nAQ-10 ≥ 7", rf["baseline_rule_aq10>=7"]["accuracy"], rf["baseline_rule_aq10>=7"]["f1"], "#c9c9c9")]
fig, ax = plt.subplots(figsize=(7.4, 3.6)); xs = np.arange(len(items))
ax.bar(xs, [i[1] for i in items], color=[i[3] for i in items], width=0.62)
for x, i in zip(xs, items): ax.text(x, i[1] + 0.012, f"{i[1]:.3f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([i[0] for i in items], fontsize=8); ax.set_ylim(0, 1.1); ax.set_ylabel("Test accuracy (n = 315)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig("figures/fig_rf_ablation.png"); plt.close()

# --- three-way reliability (Wilson CIs from the result file)
modes = ["conventional", "single_agent", "multi_agent"]
mets = [("SR", "Success rate"), ("faithfulness_rate", "Faithfulness"), ("CVR", "Constraint compliance")]
def ci_val(m, k):
    v = res["modes"][m][k]; lo, hi = res["modes"][m][{"SR": "SR_ci", "faithfulness_rate": "faithfulness_ci", "CVR": "CVR_ci"}[k]]
    if k == "CVR": v, lo, hi = 1 - v, 1 - hi, 1 - lo
    return v, lo, hi
fig, ax = plt.subplots(figsize=(7.4, 3.3)); w = 0.22
for j, m in enumerate(modes):
    vals = [ci_val(m, k) for k, _ in mets]; x = np.arange(len(mets)) + (j - 1) * w
    ax.errorbar(x, [v[0] * 100 for v in vals], yerr=[[(v[0] - v[1]) * 100 for v in vals], [(v[2] - v[0]) * 100 for v in vals]], fmt="o", color=C[m], ms=7, lw=1.6, capsize=3, label=N[m])
    for xi, v in zip(x, vals): ax.text(xi + 0.035, v[0] * 100 - (1.0 if v[0] < .995 else 0.9), f"{v[0]*100:.0f}%", fontsize=8, color=INK, ha="left", va="center")
ax.set_xticks(range(len(mets))); ax.set_xticklabels([n for _, n in mets]); ax.set_ylim(82, 101.5); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Share of 100 runs, % (95% Wilson CI)"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig("figures/fig_three_way.png"); plt.close()

# --- latency per run, log scale
fig, ax = plt.subplots(figsize=(7.4, 3.4)); rng = np.random.default_rng(1)
data = [[r["latency_s"] for r in runs[m] if r.get("latency_s") is not None] for m in modes]
bp = ax.boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=1.4))
for p, m in zip(bp["boxes"], modes): p.set_facecolor(C[m]); p.set_alpha(0.35); p.set_edgecolor(C[m])
for i, (d, m) in enumerate(zip(data, modes), 1): ax.scatter(d, i + rng.uniform(-.17, .17, len(d)), s=7, color=C[m], alpha=.75, linewidths=0)
ax.set_xscale("log"); ax.set_yticks([1, 2, 3]); ax.set_yticklabels([f"{N[m]}\nmean {res['modes'][m]['latency_mean_s']:.3g} s" for m in modes], fontsize=8.5)
ax.set_xlabel("End-to-end time per screening, seconds (log scale; 100 runs per pipeline)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/fig_latency.png"); plt.close()

# --- fault injection (multi-agent)
fi = res["fault_injection"]; lab = {"diagnostic_claim": "False diagnosis\nclaim", "wrong_percent": "Wrong\nconfidence %", "wrong_total": "Wrong AQ-10\ntotal", "no_disclaimer": "Disclaimer\nremoved", "flip_direction": "Driver direction\nreversed"}
keys = [k for k in lab if k != "flip_direction" or os.environ.get("FLIP_FIXED")]
fig, ax = plt.subplots(figsize=(7.4, 3.2)); x = np.arange(len(keys)); w = 0.36
ax.bar(x - w/2, [fi[k]["detected"] / fi[k]["n"] for k in keys], w, color="#8fb7ea", label="Detected by the Trust Auditor")
ax.bar(x + w/2, [fi[k]["detected_and_corrected"] / fi[k]["n"] for k in keys], w, color="#257de0", label="Detected and corrected by the retry loop")
for xi, k in zip(x, keys): ax.text(xi + w/2, fi[k]["detected_and_corrected"] / fi[k]["n"] + .02, f"{fi[k]['detected_and_corrected']}/{fi[k]['n']}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in keys], fontsize=8.5); ax.set_ylim(0, 1.2); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0%", "50%", "100%"])
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12)); fig.tight_layout(); fig.savefig("figures/fig_fault.png"); plt.close()
print("ok", keys)
