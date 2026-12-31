"""
LLM back-ends.
  OllamaLLM : Llama 3 8B served by Ollama, called through CrewAI. Forced into CrewAI's ReAct (text) tool-calling mode,
              because plain `llama3:8b` has no native function-calling API.
  StubLLM   : scripted stand-in used ONLY to test the wiring offline. Numbers from a StubLLM run are NOT results.
"""
from __future__ import annotations
import json, os, re, threading
from crewai import LLM
from crewai.llms.base_llm import BaseLLM
from . import tools as T

CALLS = {"n": 0}
_lock = threading.Lock()
def reset_calls(): CALLS["n"] = 0
def calls() -> int: return CALLS["n"]
def _tick():
    with _lock: CALLS["n"] += 1

def OllamaLLM(model: str | None = None, base_url: str | None = None, temperature: float = 0.1, **kw):
    """Llama 3 8B via Ollama through CrewAI's native OpenAI-compatible provider, forced into ReAct text tool mode
    (plain llama3 has no function-calling API). Counts every model call."""
    llm = LLM(model=model or os.getenv("ASD_LLM", "ollama/llama3:8b"),
              base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
              temperature=temperature, timeout=600, **kw)
    orig = llm.call
    def call(*a, **k):
        _tick(); return orig(*a, **k)
    object.__setattr__(llm, "call", call)
    object.__setattr__(llm, "supports_function_calling", lambda: False)
    return llm

class StubLLM(BaseLLM):
    """Deterministic ReAct-speaking stub. `corrupt_first` makes the first narrative of each case unfaithful."""
    corrupt_first: bool = False
    def __init__(self, corrupt_first: bool = False, **kw):
        super().__init__(model="stub", **kw); self.corrupt_first = corrupt_first
    def supports_function_calling(self) -> bool: return False
    def supports_stop_words(self) -> bool: return False
    def get_context_window_size(self) -> int: return 8192

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None):
        _tick()
        text = messages if isinstance(messages, str) else "\n".join(str(m.get("content", "")) for m in messages)
        cid = (re.findall(r"ASD-[0-9A-F]{8}", text) or [None])[-1]
        obs = re.findall(r"Observation:\s*(\{.*)", text)
        n = len(obs); marker = (re.findall(r"\[TASK:(\w+)\]", text) or ["?"])[-1]
        def act(tool, inp): return f"Thought: I should call {tool}.\nAction: {tool}\nAction Input: {json.dumps(inp)}"
        def fin(s): return f"Thought: I now know the final answer\nFinal Answer: {s}"
        st = T.STORE.get(cid) if cid else None
        def narr():
            t = T.template_narrative(st)
            if self.corrupt_first and not getattr(st, "_stub_done", False):
                st._stub_done = True; t = t.replace("raises ASD risk", "lowers ASD risk", 1)
            return t
        if marker == "data":
            return act("validate_input", {"case_id": cid}) if n == 0 else fin(json.dumps({"valid": st.validated}))
        if marker == "screen":
            return act("predict_risk", {"case_id": cid}) if n == 0 else fin(json.dumps({"label": st.label}))
        if marker == "reason":
            if n == 0 and st.shap_top is None: return act("explain_shap", {"case_id": cid})
            if st.shap_top is not None and st.lime_top is None and st.prob is not None and max(st.prob, 1 - st.prob) < T.CONF_GATE and n < 3:
                return act("explain_lime", {"case_id": cid})
            return fin(json.dumps({"narrative": narr()}))
        if marker == "audit":
            if n == 0: return act("verify_narrative", {"case_id": cid})
            ok = '"passed": true' in obs[-1]
            return fin(json.dumps({"verdict": "PASS" if ok else "FAIL"}))
        if marker == "orch":
            al = re.findall(r"Allowed decisions: \[(.*?)\]", text)
            first = re.findall(r"'(\w+)'", al[-1])[0] if al else "PROCEED"
            return fin(json.dumps({"decision": first}))
        if marker == "single":
            seq = ["validate_input", "predict_risk", "explain_shap"]
            if n < 3: return act(seq[n], {"case_id": cid})
            if n == 3: return act("verify_narrative", {"case_id": cid, "narrative": narr()})
            return fin(json.dumps({"narrative": T.template_narrative(st)}))
        return fin("{}")
