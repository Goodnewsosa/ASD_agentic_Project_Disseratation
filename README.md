# A Trustworthy Agentic AI Framework for Childhood ASD Screening

Code, data splits, stored results and figures for the MSc dissertation (UFCF9Y-60-M, UWE Bristol).
The framework is a five-agent CrewAI pipeline (Orchestrator, Data, Screening, Reasoning, Trust Auditor) running Llama 3 8B through Ollama. A Random Forest, SHAP and LIME are deterministic tools. It is a screening-support prototype, not a diagnostic tool.

## Folder guide
- `asd_agentic/` pipelines (conventional, single agent, guarded single agent, multi-agent), tools, verifier and evaluation harness
- `src/` data pipeline, Random Forest experiments, statistics, figure scripts
- `data/` train and test splits (ages 4 to 17 and 1 to 17); `models/` saved Random Forest tools
- `results/` Random Forest, fault-injection, tool-failure and deployment results
- `results_llm/` stored language-model runs: `agentic_results*.json` (conventional, single, multi-agent), `guarded*.json` (guarded single agent), `rescore_v2*.json` (stricter faithfulness check)
- `tests/` unit and tool-failure tests; `figures/` figures used in the report
- `ASD_agentic_colab_v5_guarded.ipynb` Colab notebook for the language-model runs
- `repro_paired_tests.txt`, `repro_age4_11.txt` output of the two checks below

## Reproduce the statistics and the age check (no GPU, no language model)
```
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install pandas numpy scikit-learn joblib
python src/paired_tests.py      # sign tests and bootstrap quoted in Section 4.2
python src/age4_11_subgroup.py  # ages 4 to 11 check quoted in Section 3.2
```
`age4_11_subgroup.py` refits the Random Forest with the same grid and seed (42) if the saved model in `models/` was built with a different scikit-learn version.

## Language-model runs
These need a GPU. Install Ollama, run `ollama pull llama3:8b`, install `requirements_agentic.txt`, and use the Colab notebook or the commands in Appendix D of the report. Language-model output varies between runs, so a rerun will not match word for word; the stored files in `results_llm/` are the evidence for the reported numbers.

## Data
Autism_Screening_Data_Combined.csv from the Kaggle dataset "ASD screening Data (Toddler, Child, Adoles, Adult)" (fabdelja). Its child records follow Thabtah (2017), UCI Machine Learning Repository. Labels follow the rule age at least 4 and AQ-10 total at least 7, so they are a score rule, not a clinical diagnosis. Check the dataset's own licence before reusing the data.
