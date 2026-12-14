# INDMoney Mutual Fund FAQ RAG Chatbot (Facts-Only Q&A)

A phase-wise, facts-only RAG prototype powered by the **Groq API** for answering factual questions about 10 selected INDMoney Direct Plan Growth mutual funds and general MF FAQs (ELSS lock-in, capital-gains statements).

> **Facts-only. No investment advice.** No PII accepted or stored. No return/performance computations.

## Phase-Wise Architecture
Each phase is documented in its own file under [`phases/`](phases/):
1. [Phase 1: Data Acquisition, Parsing & Canonical Normalization](phases/phase_1_data_acquisition.md) *(Implemented in `ingestion/` & `phase1_run.py`)*
2. [Phase 2: Chunking, Metadata Indexing & Hybrid Retrieval](phases/phase_2_indexing_retrieval.md) *(Implemented in `phase2/` & `phase2_run.py`)*
3. [Phase 3: Guardrails, Policy Router & Groq Generation](phases/phase_3_guardrails_groq_generation.md) *(Implemented in `phase3/` & `phase3_run.py`)*
4. [Phase 4: Local API & Tiny UI Prototype](phases/phase_4_api_tiny_ui.md) *(Implemented in `phase4/` & `phase4_run.py`)*
5. [Phase 5: Evaluation, Adversarial Testing & Readiness](phases/phase_5_evaluation.md) *(Implemented in `phase5/` & `phase5_run.py`)*

# Quickstart (Phases 1–5)
```powershell
pip install -r requirements.txt
copy .env.example .env
# Add your GROQ_API_KEY in .env
python phase1_run.py --from-local
python phase2_run.py --query "What is the expense ratio of ICICI Large Cap?"
python phase3_run.py --query "What is the expense ratio of Axis Multicap?"
python phase5_run.py
# Run daily data refresh once or as a daily daemon (default 06:00 AM)
python scheduler_run.py --run-once
python scheduler_run.py --daemon --hour 6 --minute 0
# Or register Windows Task Scheduler daily job:
.\scripts\register_daily_task.ps1
# Launch Streamlit frontend (for manual testing)
streamlit run app.py
# Or launch FastAPI + HTML Tiny UI
python phase4_run.py
pytest -v
```
