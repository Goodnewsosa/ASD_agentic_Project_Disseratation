"""FastAPI service: runs the COMPLETE workflow (not just the model). POST /screen?mode=multi_agent|single_agent|conventional"""
from __future__ import annotations
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from . import pipelines as P, tools as T

app = FastAPI(title="Agentic ASD screening framework")

class Case(BaseModel):
    A1_Score: int; A2_Score: int; A3_Score: int; A4_Score: int; A5_Score: int
    A6_Score: int; A7_Score: int; A8_Score: int; A9_Score: int; A10_Score: int
    age: int; gender: str; jaundice: str; family_mem_with_ASD: str

@app.get("/health")
def health(): T.assets(); return {"status": "ok", "model": str(T.MODEL_PATH.name)}

@app.post("/screen")
def screen(case: Case, mode: str = "multi_agent"):
    if mode not in P.MODES: raise HTTPException(400, f"mode must be one of {list(P.MODES)}")
    t0 = time.time(); r = P.MODES[mode](case.model_dump())
    r["end_to_end_latency_s"] = round(time.time() - t0, 3)   # full agentic workflow, including every LLM call
    return r
