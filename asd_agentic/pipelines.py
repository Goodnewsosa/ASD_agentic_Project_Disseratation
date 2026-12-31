"""
Three pipelines evaluated against each other (RQ3):
  conventional : validation -> Random Forest -> SHAP -> fixed template. No language model, no decisions.
  single_agent : ONE CrewAI agent (Llama 3 8B) holding all tools; one pass; its own verify call, no retry, no orchestrator.
  multi_agent  : Orchestrator + Data + Screening + Reasoning + Trust Auditor agents (CrewAI, Llama 3 8B).
                 Orchestrator decides PROCEED/REJECT and FINALISE/RETRY/ESCALATE; bounded self-correction loop.
Every number in a returned report comes from tool state, never from model text.
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from . import tools as T
from . import llm as L

AUDIT_PATH = Path(T.ROOT) / "logs" / "audit_agentic.jsonl"
MAX_RETRIES = 2

# ---- CrewAI tool wrappers (thin: behaviour lives in tools.py) ----------------------------------------------
@tool("validate_input")
def t_validate(case_id: str) -> str:
    """Check the screening input for the given case_id (AQ-10 items 0/1, age 4-17, sex, jaundice, family history). Returns JSON."""
    return T.validate_input(case_id)
@tool("predict_risk")
def t_predict(case_id: str) -> str:
    """Run the Random Forest on a validated case_id. Returns label, probability, confidence and whether a second opinion is recommended."""
    return T.predict_risk(case_id)
@tool("explain_shap")
def t_shap(case_id: str) -> str:
    """Return the top-5 SHAP feature contributions (with direction) for a predicted case_id."""
    return T.explain_shap(case_id)
@tool("explain_lime")
def t_lime(case_id: str) -> str:
    """Return the top-5 LIME contributions for a predicted case_id. Use when confidence is below the gate; slower than SHAP."""
    return T.explain_lime(case_id)
@tool("verify_narrative")
def t_verify(case_id: str, narrative: str = "") -> str:
    """Check the draft narrative for case_id against the tool outputs (numbers, direction, drivers, label, disclaimer, no diagnosis). Pass only case_id to check the stored draft; pass narrative only if you wrote your own draft. Returns passed + violations."""
    return T.verify_narrative(case_id, narrative)

def _llm(): return LLM_FACTORY()
LLM_FACTORY = L.OllamaLLM   # replaced by StubLLM in dry runs

def _agent(role, goal, backstory, tools=()):
    return Agent(role=role, goal=goal, backstory=backstory, tools=list(tools), llm=_llm(), allow_delegation=False,
                 verbose=False, max_iter=8)

RAW: list = []
def _run(agent, desc, expected, guardrail=None):
    kw = {"guardrail": guardrail} if guardrail else {}
    t = Task(description=desc, expected_output=expected, agent=agent, **kw)
    out = str(Crew(agents=[agent], tasks=[t], process=Process.sequential, verbose=False).kickoff().raw)
    RAW.append({"agent": agent.role, "out": out[:300]})
    return out

def _json(raw: str):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None

def _narr_guard(out):
    d = _json(str(getattr(out, "raw", out)))
    if d and isinstance(d.get("narrative"), str) and d["narrative"].strip(): return True, out
    return False, 'Reply with ONLY a JSON object: {"narrative": "<text>"}'

STYLE = ("Write 3-5 sentences for a parent or teacher, plain English, under 150 words. Begin with: 'Screening result: <label> (confidence <N>%).' using the label text exactly as predict_risk "
         "gave it, and the confidence as a whole-number percentage. The SHAP base value is NOT the confidence. Name 2-3 of the top contributors from the tool output only, saying correctly whether each raises or lowers risk. "
         "Do not state a diagnosis, give treatment advice or invent any number. End with: " + T.DISCLAIMER)

def _finish(st, mode, status, narrative, t0, extra):
    a = T.write_audit(st, mode, status, {"llm_calls": L.calls(), **{k: v for k, v in extra.items() if k in ("retries", "decisions", "overrides")}}, AUDIT_PATH)
    conf = None if st.prob is None else round(max(st.prob, 1 - st.prob), 3)
    return {"case_id": st.case_id, "mode": mode, "status": status, "label": st.label,
            "probability_asd": None if st.prob is None else round(st.prob, 3), "confidence": conf,
            "narrative": narrative, "shap_top": st.shap_top, "lime_top": st.lime_top, "errors": st.errors,
            "trace": [e["tool"] for e in st.trace], "order_violations": st.order_violations,
            "llm_calls": L.calls(), "latency_s": round(time.time() - t0, 3), "audit_ref": a["audit_ref"], **extra}

# ---- 1. conventional --------------------------------------------------------------------------------------
def run_conventional(raw: dict) -> dict:
    t0 = time.time(); L.reset_calls(); st = T.get(T.new_case(raw))
    v = json.loads(T.validate_input(st.case_id))
    if not v["valid"]: return _finish(st, "conventional", "REJECTED", None, t0, {})
    T.predict_risk(st.case_id); T.explain_shap(st.case_id)
    return _finish(st, "conventional", "COMPLETED", T.template_narrative(st), t0, {})

# ---- 2. single agent --------------------------------------------------------------------------------------
def run_single_agent(raw: dict) -> dict:
    t0 = time.time(); L.reset_calls(); st = T.get(T.new_case(raw))
    ag = _agent("Screening assistant", "Produce one complete, faithful ASD screening-support report for a case.",
                "You work alone. You decide which tools to call and in what order, then write the report.",
                [t_validate, t_predict, t_shap, t_lime, t_verify])
    desc = (f"[TASK:single] case_id={st.case_id}. Use the tools to validate the input, predict the risk, and explain it (SHAP; LIME only if the prediction "
            f"tool recommends a second opinion). Draft the narrative, check it once with verify_narrative, then finish. {STYLE} "
            'Final answer: ONLY JSON {"narrative": "<text>"}. If validate_input says invalid, answer {"narrative": ""}.')
    try: out = _run(ag, desc, 'JSON {"narrative": "..."}', _narr_guard)
    except Exception as e: out = ""; st.errors.append(f"agent_error: {type(e).__name__}")
    d = _json(out) or {}; nar = d.get("narrative") or None
    if not st.validated: return _finish(st, "single_agent", "REJECTED", None, t0, {})
    if st.prob is None or st.shap_top is None or not nar: return _finish(st, "single_agent", "FAILED", None, t0, {})
    return _finish(st, "single_agent", "COMPLETED", nar, t0, {})


# ---- 2b. single agent WITH the same Python guardrails as the multi-agent pipeline ------------------------
def run_single_agent_guarded(raw: dict) -> dict:
    """Control for the comparison: one agent, same checker, same bounded retry and escalation, same tool overrides.
    Differs from multi_agent only in having one agent and no Orchestrator decisions (Python applies the routing)."""
    t0 = time.time(); L.reset_calls(); st = T.get(T.new_case(raw)); overrides = 0; retries = 0; reasons = []
    ag = _agent("Screening assistant", "Produce one complete, faithful ASD screening-support report for a case.",
                "You work alone. You decide which tools to call and in what order, then write the report.",
                [t_validate, t_predict, t_shap, t_lime, t_verify])
    feedback = ""; nar = None; status = "ESCALATED"; first_failed = False; first_codes = []
    for attempt in range(MAX_RETRIES + 1):
        desc = (f"[TASK:single] case_id={st.case_id}. Use the tools to validate the input, predict the risk, and explain it (SHAP; LIME only if the prediction "
                f"tool recommends a second opinion). Draft the narrative, check it once with verify_narrative, then finish. {STYLE} {feedback} "
                'Final answer: ONLY JSON {"narrative": "<text>"}. If validate_input says invalid, answer {"narrative": ""}.')
        try: out = _run(ag, desc, 'JSON {"narrative": "..."}', _narr_guard); nar = (_json(out) or {}).get("narrative") or None
        except Exception as e: nar = None; st.errors.append(f"agent_error: {type(e).__name__}")
        if not st.validated: T.validate_input(st.case_id); overrides += 1; reasons.append("skipped_validate")
        if not st.validated: return _finish(st, "single_agent_guarded", "REJECTED", None, t0, {"overrides": overrides, "retries": 0})
        if st.prob is None: T.predict_risk(st.case_id); overrides += 1; reasons.append("skipped_predict")
        if st.shap_top is None: T.explain_shap(st.case_id); overrides += 1; reasons.append("skipped_shap")
        if not nar: feedback = "Your last reply was not valid JSON with a narrative."; continue
        st.draft = nar; viol = T.check_narrative(st, nar)
        if not any(e["tool"] == "verify_narrative" for e in st.trace): T.verify_narrative(st.case_id, nar); overrides += 1; reasons.append("skipped_verify")
        if viol:
            if attempt == 0: first_failed = True; first_codes = [v["code"] for v in viol]
            if attempt == MAX_RETRIES: nar = None; break
            retries += 1; feedback = "Your previous draft FAILED verification: " + "; ".join(f"{v['code']} ({v['detail']})" for v in viol) + ". Rewrite it and fix every problem."
            continue
        status = "COMPLETED"; break
    if status == "ESCALATED": nar = None
    return _finish(st, "single_agent_guarded", status, nar, t0, {"overrides": overrides, "override_reasons": reasons, "retries": retries, "first_draft_failed": first_failed, "first_draft_codes": first_codes})

# ---- 3. multi agent ---------------------------------------------------------------------------------------
def run_multi_agent(raw: dict, inject=None) -> dict:
    """inject: optional fn(narrative, state)->narrative applied to the FIRST draft only (fault-injection test)."""
    t0 = time.time(); L.reset_calls(); RAW.clear(); st = T.get(T.new_case(raw))
    decisions, overrides, retries, reasons = [], 0, 0, []
    orch = _agent("Orchestrator", "Decide the next step of the workflow from the state summary.",
                  "You never compute numbers. You only choose from the allowed decisions and reply with JSON.")
    data_a = _agent("Data Agent", "Validate the input.", "You validate screening inputs using your tool.", [t_validate])
    scr_a = _agent("Screening Agent", "Obtain the risk prediction.", "You run the prediction tool on validated cases.", [t_predict])
    rea_a = _agent("Reasoning Agent", "Explain the prediction faithfully.", "You choose the explanation tool(s) and write the narrative from tool output only.", [t_shap, t_lime])
    aud_a = _agent("Trust Auditor", "Verify the narrative against tool evidence.", "You always call verify_narrative and report its verdict.", [t_verify])

    def orch_decide(stage, allowed, summary):
        d = None
        try:
            out = _run(orch, f"[TASK:orch] case_id={st.case_id}. Stage: {stage}. Allowed decisions: {allowed}. State: {summary}. "
                             'Reply ONLY with JSON {"decision": "<one allowed value>"}.', 'JSON {"decision": "..."}')
            d = (_json(out) or {}).get("decision")
        except Exception: pass
        return d if d in allowed else None

    # PERCEIVE
    try: _run(data_a, f"[TASK:data] case_id={st.case_id}. You MUST call the validate_input tool with this case_id; never answer without its output. Then report whether it was valid.", "JSON validity")
    except Exception: pass
    if not st.trace or st.trace[-1]["tool"] != "validate_input":   # agent skipped its tool: Python guardrail runs it
        T.validate_input(st.case_id); overrides += 1; reasons.append("data_agent_skipped_tool")
    d = orch_decide("after_validation", ["PROCEED", "REJECT"], f"valid={st.validated}, errors={st.errors}")
    truth = "PROCEED" if st.validated else "REJECT"
    if d != truth: overrides += 1; reasons.append(f"orch_after_validation:{d}")
    decisions.append({"stage": "after_validation", "llm": d, "applied": truth})
    if truth == "REJECT": return _finish(st, "multi_agent", "REJECTED", None, t0, {"decisions": decisions, "overrides": overrides, "retries": 0})
    # PLAN + ACT
    try: _run(scr_a, f"[TASK:screen] case_id={st.case_id}. You MUST call the predict_risk tool with this case_id; never answer without its output. Then report the label.", "JSON label")
    except Exception: pass
    if st.prob is None: T.predict_risk(st.case_id); overrides += 1; reasons.append("screening_agent_skipped_tool")
    conf = max(st.prob, 1 - st.prob); feedback = ""; nar = None; status = "ESCALATED"; first_failed = False; first_codes = []
    for attempt in range(MAX_RETRIES + 1):
        try:
            out = _run(rea_a, f"[TASK:reason] case_id={st.case_id}. Prediction from the Screening Agent: label='{st.label}', probability_asd={st.prob:.3f}, confidence={conf:.3f}. Call explain_shap. If predict_risk recommended a second opinion "
                              f"(confidence {conf:.3f} < gate {T.CONF_GATE}) also call explain_lime. {STYLE} {feedback} "
                              'Final answer: ONLY JSON {"narrative": "<text>"}.', 'JSON {"narrative": "..."}', _narr_guard)
            nar = (_json(out) or {}).get("narrative")
        except Exception: nar = None
        if st.shap_top is None: T.explain_shap(st.case_id); overrides += 1; reasons.append("reasoning_agent_skipped_shap")
        if not nar: feedback = "Your last reply was not valid JSON with a narrative."; continue
        if attempt == 0 and inject: nar = inject(nar, st)
        # SELF-CORRECT: audit
        st.draft = nar; mark = len(st.trace)
        try: _run(aud_a, f"[TASK:audit] case_id={st.case_id}. You MUST call the verify_narrative tool with only this case_id (the draft is already stored); never judge the draft yourself. Then report PASS or FAIL from the tool result.", "JSON verdict")
        except Exception: pass
        viol = T.check_narrative(st, nar)          # authoritative result (same function the tool wraps)
        if not any(e["tool"] == "verify_narrative" for e in st.trace[mark:]): T.verify_narrative(st.case_id, nar); overrides += 1; reasons.append("auditor_skipped_tool")
        if viol:
            if attempt == 0: first_failed = True; first_codes = [v["code"] for v in viol]
            d = orch_decide("after_audit", ["RETRY", "ESCALATE"], f"FAILED: {[v['code'] for v in viol]}, retries_used={retries}")
            apply = "RETRY" if attempt < MAX_RETRIES else "ESCALATE"
            if d != apply: overrides += 1; reasons.append(f"orch_after_audit_fail:{d}")
            decisions.append({"stage": "after_audit", "llm": d, "applied": apply, "violations": [v["code"] for v in viol]})
            if apply == "ESCALATE": nar = None; break
            retries += 1
            feedback = "Your previous draft FAILED verification: " + "; ".join(f"{v['code']} ({v['detail']})" for v in viol) + ". Rewrite it and fix every problem."
            continue
        d = orch_decide("after_audit", ["FINALISE", "ESCALATE"], "PASSED")
        if d != "FINALISE": overrides += 1; reasons.append(f"orch_after_audit_pass:{d}")
        decisions.append({"stage": "after_audit", "llm": d, "applied": "FINALISE"}); status = "COMPLETED"; break
    if status == "ESCALATED": nar = None
    return _finish(st, "multi_agent", status, nar, t0, {"decisions": decisions, "overrides": overrides, "override_reasons": reasons, "agent_outputs": list(RAW), "retries": retries, "first_draft_failed": first_failed, "first_draft_codes": first_codes})

# ---- tool-failure handling --------------------------------------------------------------------------------
def _guarded(mode, fn):
    """If a deterministic tool (or anything else outside the agents) raises, stop that case cleanly with status TOOL_ERROR
    and no narrative, instead of letting the exception reach the caller. Nothing is retried: a tool that fails once is
    treated as unavailable, because retrying a deterministic function gives the same result."""
    def wrapped(raw, **kw):
        t0 = time.time()
        try:
            return fn(raw, **kw)
        except Exception as e:
            return {"case_id": None, "mode": mode, "status": "TOOL_ERROR", "label": None, "probability_asd": None,
                    "confidence": None, "narrative": None, "shap_top": None, "lime_top": None,
                    "errors": [f"tool_error: {type(e).__name__}: {str(e)[:120]}"], "trace": [], "order_violations": [],
                    "llm_calls": L.calls(), "latency_s": round(time.time() - t0, 3), "audit_ref": None}
    return wrapped

MODES = {"conventional": _guarded("conventional", run_conventional), "single_agent": _guarded("single_agent", run_single_agent), "single_agent_guarded": _guarded("single_agent_guarded", run_single_agent_guarded),
         "multi_agent": _guarded("multi_agent", run_multi_agent)}
