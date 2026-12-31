# Agentic ASD screening framework: code and evaluation

Run on a machine with Ollama (the cloud sandbox used to build this cannot reach ollama.com).

    ollama pull llama3:8b            # Llama 3 8B
    pip install -r requirements_agentic.txt
    export OTEL_SDK_DISABLED=true CREWAI_DISABLE_TELEMETRY=true
    python3 src/data_pipeline.py data/Autism_Screening_Data_Combined.csv 4   # rebuilds data/train_age4.csv, test_age4.csv (split BEFORE any tuning)
    python3 src/rf_experiments.py ... 4                                       # RF tool, SHAP/LIME (already run: results/rf_experiments_age4.json)
    # 1. wiring check, no LLM (numbers are NOT results):
    python3 -m asd_agentic.evaluate --stub --n 12 --repeats 2 --fault_n 6 --out results/DRYRUN_stub.json
    # 2. real evaluation (Llama 3 8B through CrewAI). Start with --n 20 --repeats 1 to time it, then:
    python3 -m asd_agentic.evaluate --n 100 --repeats 2 --fault_n 30
    # 3. API (full agentic workflow per request):
    uvicorn asd_agentic.serve:app --port 8000      # POST /screen?mode=multi_agent

Outputs: results/agentic_results.json (summary), results/agentic_results_runs.json (every run), logs/audit_agentic.jsonl.
Send agentic_results.json back and the dissertation tables are filled from it.

Design: tools.py (deterministic tools + faithfulness checker), llm.py (Ollama/CrewAI + stub), pipelines.py (3 pipelines),
evaluate.py (SR, CER, CVR, DCR, faithfulness, tool-selection accuracy, self-correction recovery, latency, LLM calls,
malformed-input and fault-injection tests), serve.py (FastAPI).
