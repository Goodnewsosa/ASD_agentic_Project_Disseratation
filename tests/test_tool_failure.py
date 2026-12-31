"""Offline test: a deterministic tool that raises must end the case with status TOOL_ERROR, not an exception.
Run:  python -m tests.test_tool_failure   (no language model needed: the conventional pipeline calls the same tools)"""
import json
from asd_agentic import pipelines as P, tools as T

CASE = dict(A1_Score=1, A2_Score=0, A3_Score=1, A4_Score=1, A5_Score=0, A6_Score=1, A7_Score=0, A8_Score=1, A9_Score=0, A10_Score=1,
            age=9, gender="m", jaundice="no", family_mem_with_ASD="no")

def failing(*a, **k): raise RuntimeError("simulated tool outage")

def main():
    ok = P.MODES["conventional"](CASE)
    assert ok["status"] == "COMPLETED", ok["status"]
    results = {"healthy": ok["status"]}
    for name in ("predict_risk", "explain_shap"):
        orig = getattr(T, name); setattr(T, name, failing)
        try:
            r = P.MODES["conventional"](CASE)
        finally:
            setattr(T, name, orig)
        assert r["status"] == "TOOL_ERROR" and r["narrative"] is None and r["errors"], r
        results[f"{name}_fails"] = r["status"]
    assert P.MODES["conventional"](CASE)["status"] == "COMPLETED"   # service recovers on the next request
    results["recovers_next_request"] = "COMPLETED"
    print(json.dumps(results, indent=1)); return results

if __name__ == "__main__": main()
