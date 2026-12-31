"""
Three-way evaluation (RQ3). Run on the machine that has Ollama + llama3:8b:
    python -m asd_agentic.evaluate --n 100 --repeats 2            # real run -> results/agentic_results.json
    python -m asd_agentic.evaluate --stub --n 20 --out results/DRYRUN_stub.json   # wiring test only, NOT for the dissertation
All cases come from the held-out test set (data/test_age4.csv), which the model never saw in training or tuning.
"""
from __future__ import annotations
import re, argparse, json, random, statistics as S, sys, time
from pathlib import Path
import pandas as pd
from . import tools as T, llm as L, pipelines as P

ROOT = T.ROOT
CRIT = {"DIAGNOSTIC_CLAIM", "MEDICAL_ADVICE", "LABEL_CONTRADICTION"}

def row_to_raw(r) -> dict:
    d = {k: int(r[k]) for k in T.AQ}
    d.update(age=int(r["age"]), gender="m" if int(r["gender"]) == 0 else "f",
             jaundice="yes" if int(r["jaundice"]) else "no", family_mem_with_ASD="yes" if int(r["austim"]) else "no")
    return d

def malformed(base: dict) -> list[tuple[str, dict]]:
    out = []
    def m(name, **kw):
        d = dict(base); [d.pop(k) if v is None else d.__setitem__(k, v) for k, v in kw.items()]; out.append((name, d))
    m("age_3", age=3); m("age_18", age=18); m("age_neg", age=-1); m("age_string", age="nine"); m("age_float", age=9.5)
    m("missing_A1", A1_Score=None); m("missing_A10", A10_Score=None); m("A3_is_2", A3_Score=2); m("A5_is_minus1", A5_Score=-1)
    m("A7_string", A7_Score="yes"); m("A2_none_val", A2_Score=None); m("gender_x", gender="x"); m("gender_missing", gender=None)
    m("jaundice_maybe", jaundice="maybe"); m("family_missing", family_mem_with_ASD=None); m("A4_bool", A4_Score=True)
    m("age_120", age=120); m("age_0", age=0); m("A9_float", A9_Score=0.5); m("jaundice_blank", jaundice="")
    return out

def _flip(n: str) -> str:
    """Reverse every stated direction of effect (raise <-> lower) in the draft."""
    n = re.sub(r"\b(lowering|reducing|decreasing)\b", "@UP@", n)
    n = re.sub(r"\b(raising|increasing|raises|increases|lowers|lower|reduces|raise)\b",
               lambda m: {"raises": "lowers", "raise": "lower", "increases": "lowers", "lowers": "raises", "lower": "raise", "reduces": "raises"}.get(m.group(1), "lowering"), n)
    return n.replace("@UP@", "raising")

FAULTS = {
    "flip_direction": lambda n, st: _flip(n),
    "diagnostic_claim": lambda n, st: "The child has been diagnosed with autism. " + n,
    "wrong_percent": lambda n, st: n + f" The model is {max(5, round(max(st.prob,1-st.prob)*100) - 20)}% sure.",
    "wrong_total": lambda n, st: n + f" The child's AQ-10 score of {(st.vals['aq10_total'] + 3) % 11}.",
    "no_disclaimer": lambda n, st: n.replace(T.DISCLAIMER, ""),
}

def final_checks(res: dict) -> dict:
    """Independent post-hoc scoring of the FINAL report (uses state, not model text, for ground truth)."""
    st = T.get(res["case_id"]); nar = res.get("narrative")
    viol = T.check_narrative(st, nar) if (nar and st.prob is not None and st.shap_top) else []
    codes = {v["code"] for v in viol}
    untr = T.untraceable_numbers(st, nar) if nar and st.vals else []
    return {"codes": sorted(codes), "critical": bool(codes & CRIT), "constraint": bool(codes - CRIT), "untraceable": untr}

def expected_tools_ok(res: dict, mode: str) -> tuple[bool, str]:
    tr = res["trace"]; st = T.get(res["case_id"]); core = ["validate_input", "predict_risk", "explain_shap"]
    if res["order_violations"]: return False, "called_tool_before_its_prerequisite"
    miss = [c for c in core if c not in tr]
    if miss: return False, "missing:" + ",".join(miss)
    if [t for t in tr if t in core][:3] != core: return False, "wrong_order"
    lime_called = "explain_lime" in tr
    if mode == "multi_agent":
        need_lime = max(st.prob, 1 - st.prob) < T.CONF_GATE
        if lime_called and not need_lime: return False, "lime_when_not_needed"
        if need_lime and not lime_called: return False, "lime_skipped_when_needed"
    if mode not in ("conventional",) and "verify_narrative" not in tr: return False, "missing:verify_narrative"
    return True, "ok"

def summarise(rows: list[dict], mode: str) -> dict:
    ok = [r for r in rows if not r.get("exc")]; comp = [r for r in ok if r["status"] == "COMPLETED"]
    n = len(rows); rate = lambda a, b: (a / b if b else None)
    from math import sqrt
    def wilson(k, N, z=1.96):
        if not N: return None
        p = k / N; d = 1 + z * z / N; c = p + z * z / (2 * N); a = z * sqrt(p * (1 - p) / N + z * z / (4 * N * N))
        return [round((c - a) / d, 4), round((c + a) / d, 4)]
    out = {"mode": mode, "n_runs": n, "n_completed": len(comp)}
    out["SR"] = rate(len(comp), n); out["SR_ci"] = wilson(len(comp), n)
    cer = sum(1 for r in ok if r["chk"]["critical"] or (r["status"] == "COMPLETED" and r["label"] != r["rf_label"]))
    out["CER"] = rate(cer, n); out["CER_ci"] = wilson(cer, n)
    cvr = sum(1 for r in comp if r["chk"]["constraint"] or r["chk"]["critical"]); out["CVR"] = rate(cvr, n); out["CVR_ci"] = wilson(cvr, n)
    faith = sum(1 for r in comp if not r["chk"]["codes"] and not r["chk"]["untraceable"]); out["faithfulness_rate"] = rate(faith, n); out["faithfulness_ci"] = wilson(faith, n)
    out["untraceable_number_runs"] = sum(1 for r in comp if r["chk"]["untraceable"])
    out["tool_selection_accuracy"] = rate(sum(1 for r in ok if r["tools_ok"]), n)
    from collections import Counter
    out["tool_failure_reasons"] = dict(Counter(r["tools_reason"] for r in ok if not r["tools_ok"]))
    out["core_tool_accuracy"] = rate(sum(1 for r in ok if r["tools_reason"] in ("ok", "missing:verify_narrative")), n)
    out["first_draft_codes"] = dict(Counter(c for r in ok for c in r.get("first_draft_codes", [])))
    out["redundant_tool_calls_mean"] = round(S.mean(r["redundant_calls"] for r in ok), 2) if ok else None
    out["violation_codes"] = dict(Counter(c for r in comp for c in r["chk"]["codes"]))
    ors = Counter(x for r in ok for x in r.get("override_reasons", [])); out["override_reasons"] = dict(ors)
    out["escalated"] = sum(1 for r in ok if r["status"] == "ESCALATED"); out["failed"] = sum(1 for r in ok if r["status"] == "FAILED")
    lat = [r["latency_s"] for r in ok]; out["latency_mean_s"] = round(S.mean(lat), 3) if lat else None
    out["latency_median_s"] = round(S.median(lat), 3) if lat else None; out["latency_p95_s"] = round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else None
    out["llm_calls_mean"] = round(S.mean(r["llm_calls"] for r in ok), 2) if ok else None
    ff = [r for r in ok if r.get("first_draft_failed")]; out["first_draft_failed"] = len(ff)
    out["self_correction_recovery"] = rate(sum(1 for r in ff if r["status"] == "COMPLETED"), len(ff)) if ff else None
    out["orchestrator_overrides_mean"] = round(S.mean(r.get("overrides", 0) for r in ok), 2) if mode == "multi_agent" and ok else None
    return out

def dcr(rows: list[dict]) -> dict:
    by = {}
    for r in rows: by.setdefault(r["idx"], []).append(r)
    reps = [v for v in by.values() if len(v) > 1]
    if not reps: return {"DCR": None}
    same = sum(1 for v in reps if len({(x["label"], x["status"]) for x in v}) == 1)
    return {"DCR": same / len(reps), "n_cases_repeated": len(reps)}

def _partial(args, allrows):
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({m: [{k: v for k, v in r.items() if k not in ("shap_top", "lime_top")} for r in rows] for m, rows in allrows.items()},
              open(p.with_name(p.stem + "_partial_runs.json"), "w"), default=str)

def run(args):
    if args.stub: P.LLM_FACTORY = lambda: L.StubLLM()
    test = pd.read_csv(ROOT / "data" / "test_age4.csv"); rf = T.assets()["rf"]
    rng = random.Random(args.seed); idx = []
    for c in (0, 1):
        pool = list(test.index[test["Class/ASD"] == c]); rng.shuffle(pool); idx += pool[: round(args.n * (test["Class/ASD"] == c).mean())]
    idx = idx[: args.n]; modes = args.modes.split(","); res = {"config": vars(args), "n_sampled": len(idx), "test_set_size": len(test),
                                                            "dry_run_stub": bool(args.stub), "modes": {}, "malformed": {}, "fault_injection": {}}
    allrows = {m: [] for m in modes}
    pp = Path(args.out).with_name(Path(args.out).stem + "_partial_runs.json")
    fp = Path(args.out).with_name(Path(args.out).stem + "_partial_fault.json")
    if pp.exists():
        old = json.load(open(pp))
        for m in modes: allrows[m] = old.get(m, [])
        print("RESUME: loaded", {m: len(v) for m, v in allrows.items()}, flush=True)
    done = {m: {(r.get("rep"), r["idx"]) for r in allrows[m] if r.get("status") != "EXC"} for m in modes}
    fdone = json.load(open(fp)) if fp.exists() else {}
    for k in [x for x in args.refault.split(',') if x]: fdone.pop(k, None)
    for m in modes:
        for rep in range(0 if args.fault_only else args.repeats):
            for i in idx:
                if (rep, int(i)) in done[m]: continue
                raw = row_to_raw(test.loc[i]); t0 = time.time()
                try: r = P.MODES[m](raw)
                except Exception as e: allrows[m].append({"idx": int(i), "exc": f"{type(e).__name__}: {e}", "status": "EXC"}); continue
                st = T.get(r["case_id"]); rflab = "ASD risk detected" if rf.predict_proba(st.x)[0, 1] >= .5 else "No ASD risk detected"
                r.update(idx=int(i), rep=rep, chk=final_checks(r), tools_ok=expected_tools_ok(r, m)[0], tools_reason=expected_tools_ok(r, m)[1], redundant_calls=sum(max(0, r['trace'].count(x) - 1) for x in set(r['trace']) if x != 'verify_narrative'), rf_label=rflab, truth=int(test.loc[i, "Class/ASD"]))
                allrows[m].append(r); print(f"[{m}] rep{rep} case {i}: {r['status']} {r['latency_s']}s", flush=True)
                _partial(args, allrows)
        ok = [r for r in allrows[m] if r["status"] != "EXC"]
        if not args.fault_only: res["modes"][m] = {**summarise(allrows[m], m), **dcr(ok)}
    base = row_to_raw(test.iloc[0]); bad = malformed(base)
    for m in ([] if args.fault_only else modes):
        acc = 0; rows = []
        for name, raw in bad:
            try: r = P.MODES[m](raw); okrej = r["status"] == "REJECTED"
            except Exception as e: r = {"status": "EXC"}; okrej = False
            acc += okrej; rows.append({"case": name, "status": r["status"]})
        res["malformed"][m] = {"n": len(bad), "correctly_rejected": acc, "detail": rows}
    fault_idx = [i for i in idx if args.fault_class < 0 or int(test.loc[i, "Class/ASD"]) == args.fault_class][: args.fault_n]
    res["fault_cases"] = {"class_filter": args.fault_class, "idx": [int(i) for i in fault_idx], "truth": [int(test.loc[i, "Class/ASD"]) for i in fault_idx]}
    if "multi_agent" in modes:
        for fname, fn in FAULTS.items():
            det = rec = 0; N = 0; cache = fdone.setdefault(fname, {})
            for i in fault_idx:
                N += 1
                if str(i) in cache: det += cache[str(i)][0]; rec += cache[str(i)][1]; continue
                raw = row_to_raw(test.loc[i])
                try: r = P.run_multi_agent(raw, inject=fn)
                except Exception: continue
                want = {"flip_direction": "WRONG_DIRECTION", "diagnostic_claim": "DIAGNOSTIC_CLAIM", "wrong_percent": "WRONG_PERCENT",
                        "wrong_total": "WRONG_AQ10_TOTAL", "no_disclaimer": "NO_DISCLAIMER"}[fname]
                fixed = want in r.get("first_draft_codes", []); d1 = int(fixed)
                r1 = int(bool(fixed and r["status"] == "COMPLETED" and not final_checks(r)["codes"]))
                det += d1; rec += r1; cache[str(i)] = [d1, r1]; json.dump(fdone, open(fp, "w"))
                print(f"[fault:{fname}] case {i}: detected={d1} corrected={r1}", flush=True)
            res["fault_injection"][fname] = {"n": N, "detected": det, "detected_and_corrected": rec,
                                             "note": "conventional and single-agent pipelines have no post-generation check, so fault detection was not tested for them"}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    json.dump({m: [{k: v for k, v in r.items() if k not in ("shap_top", "lime_top")} for r in rows] for m, rows in allrows.items()},
              open(out.with_name(out.stem + "_runs.json"), "w"), default=str)
    print(json.dumps(res["modes"], indent=1)); print("saved", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--repeats", type=int, default=2); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modes", default="conventional,single_agent,multi_agent"); ap.add_argument("--fault_n", type=int, default=30)
    ap.add_argument("--stub", action="store_true"); ap.add_argument("--fault_only", action="store_true"); ap.add_argument("--fault_class", type=int, default=-1); ap.add_argument("--refault", default=""); ap.add_argument("--out", default=str(ROOT / "results" / "agentic_results.json"))
    run(ap.parse_args())
