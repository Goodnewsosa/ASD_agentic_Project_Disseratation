"""Re-score every stored LLM narrative with the clause-level checker (v2). No LLM needed."""
import sys, json; sys.path.insert(0, '/home/claude/work')
import pandas as pd
from collections import Counter
from asd_agentic import tools as T, evaluate as E
test = pd.read_csv('data/test_age4.csv'); R = json.load(open('results_llm/agentic_results_runs.json'))
def state(i):
    cid = T.new_case(E.row_to_raw(test.loc[i]))
    for f in (T.validate_input, T.predict_risk, T.explain_shap, T.explain_lime): f(cid)
    return T.get(cid)
cache = {}; out = {}
for mode, rows in R.items():
    c = Counter(); ok = faithful = 0; detail = []
    for r in rows:
        ok += r['status'] == 'COMPLETED'
        if r['status'] != 'COMPLETED' or not r.get('narrative'): continue
        st = cache.setdefault(r['idx'], state(r['idx']))
        codes = sorted({v['code'] for v in T.check_narrative(st, r['narrative'])})
        faithful += not codes; c.update(codes)
        if codes: detail.append((r['idx'], r['rep'], codes))
    out[mode] = {"runs": len(rows), "completed": ok, "faithful_v2": faithful, "faithfulness_v2": faithful / len(rows), "codes_v2": dict(c), "flagged": detail}
json.dump(out, open('results_llm/rescore_v2.json', 'w'), indent=1); print(json.dumps({m: {k: v for k, v in d.items() if k != 'flagged'} for m, d in out.items()}, indent=1))
