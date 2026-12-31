"""Case-level comparisons (the two repeats of a case are not independent): exact sign test on cases whose count of
faithful (or completed) runs differs, plus a case-level bootstrap of the mean difference.
Usage: python3 src/paired_tests.py   (reads results_llm/*.json)"""
import json, random
from collections import defaultdict
from math import comb
runs = json.load(open("results_llm/agentic_results_runs.json"))
runs["single_agent_guarded"] = json.load(open("results_llm/guarded_runs.json"))["single_agent_guarded"]
v2 = json.load(open("results_llm/rescore_v2.json")); v2g = json.load(open("results_llm/rescore_v2_guarded.json"))
flag = {"single_agent": {(i, rep) for i, rep, _ in v2["single_agent"]["flagged"]},
        "single_agent_guarded": {(i, rep) for i, rep, _ in v2g["single_agent_guarded"]["flagged"]},
        "multi_agent": {(i, rep) for i, rep, _ in v2["multi_agent"]["flagged"]}}
done = lambda r: r["status"] == "COMPLETED"
faithful = lambda r: done(r) and not r["chk"]["codes"]
cases = sorted({r["idx"] for r in runs["multi_agent"]})
def by_case(mode, f, strict=False):
    d = defaultdict(list)
    for r in runs[mode]: d[r["idx"]].append(f(r) and not (strict and (r["idx"], r["rep"]) in flag.get(mode, set())))
    return d
def compare(a, b, label):   # positive difference = b better than a
    worse = sum(sum(a[c]) < sum(b[c]) for c in cases); better = sum(sum(a[c]) > sum(b[c]) for c in cases)
    n = worse+better; k = min(worse, better)
    p = min(1.0, 2*sum(comb(n, j) for j in range(k+1))/2**n) if n else 1.0
    diffs = [(sum(b[c])-sum(a[c]))/2 for c in cases]; random.seed(1)
    bs = sorted(sum(random.choice(diffs) for _ in cases)/len(cases) for _ in range(20000))
    print(f"{label}: cases a worse {worse}, a better {better}; exact sign test p={p:.3f}; mean diff {sum(diffs)/len(cases):.3f}; bootstrap 95% [{bs[500]:.3f}, {bs[19500]:.3f}]")
for strict in (False, True):
    tag = "strict" if strict else "original"
    print("--", tag, "faithfulness")
    S = by_case("single_agent", faithful, strict); Gd = by_case("single_agent_guarded", faithful, strict); M = by_case("multi_agent", faithful, strict)
    compare(S, M, "single vs multi"); compare(S, Gd, "single vs guarded single"); compare(Gd, M, "guarded single vs multi")
print("-- success rate")
S, Gd, M = (by_case(m, done) for m in ("single_agent", "single_agent_guarded", "multi_agent"))
compare(S, M, "single vs multi"); compare(S, Gd, "single vs guarded single"); compare(Gd, M, "guarded single vs multi")
