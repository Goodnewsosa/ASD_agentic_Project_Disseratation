"""Deployment test: starts the FastAPI service and times the COMPLETE agentic workflow over HTTP.
    python -m src.deploy_test --n 20 --mode multi_agent --out results/deploy_test.json   (add --stub for a wiring test only)"""
import argparse, json, sys, time, threading, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, uvicorn
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from asd_agentic import pipelines as P, llm as L, serve
from asd_agentic.evaluate import row_to_raw
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); ap.add_argument("--mode", default="multi_agent"); ap.add_argument("--stub", action="store_true")
ap.add_argument("--port", type=int, default=8765); ap.add_argument("--out", default=str(ROOT / "results" / "deploy_test.json")); a = ap.parse_args()
if a.stub: P.LLM_FACTORY = lambda: L.StubLLM()
srv = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=a.port, log_level="error")); threading.Thread(target=srv.run, daemon=True).start()
base = f"http://127.0.0.1:{a.port}"
for _ in range(60):
    try: urllib.request.urlopen(base + "/health", timeout=2); break
    except Exception: time.sleep(1)
test = pd.read_csv(ROOT / "data" / "test_age4.csv"); idx = test.groupby("Class/ASD", group_keys=False).apply(lambda g: g.sample(a.n // 2, random_state=7)).index[: a.n]
rows = []
for k, i in enumerate(idx):
    body = json.dumps(row_to_raw(test.loc[i])).encode(); t0 = time.time()
    req = urllib.request.Request(f"{base}/screen?mode={a.mode}", data=body, headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=900).read()); wall = time.time() - t0
        rows.append({"idx": int(i), "http_status": 200, "wall_s": round(wall, 3), "server_s": r.get("end_to_end_latency_s"), "status": r.get("status"), "label": r.get("label")})
    except Exception as e: rows.append({"idx": int(i), "http_status": "ERROR", "wall_s": round(time.time() - t0, 3), "error": str(e)[:120]})
    print(f"[deploy] request {k+1}/{len(idx)}: {rows[-1].get('status') or rows[-1].get('error')} {rows[-1]['wall_s']}s", flush=True)
ok = [r for r in rows if r["http_status"] == 200]; w = np.array([r["wall_s"] for r in ok]) if ok else np.array([np.nan])
out = {"mode": a.mode, "stub": a.stub, "n_requests": len(rows), "n_http_ok": len(ok), "n_completed": sum(r["status"] == "COMPLETED" for r in ok),
       "wall_mean_s": round(float(w.mean()), 2), "wall_median_s": round(float(np.median(w)), 2), "wall_p95_s": round(float(np.percentile(w, 95)), 2), "wall_max_s": round(float(w.max()), 2), "rows": rows}
Path(a.out).parent.mkdir(exist_ok=True, parents=True); json.dump(out, open(a.out, "w"), indent=1); print("saved", a.out, {k: v for k, v in out.items() if k != "rows"})
