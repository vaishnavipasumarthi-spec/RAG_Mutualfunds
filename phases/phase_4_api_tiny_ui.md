# Phase 4: Local API & Tiny UI Prototype

## Objective
Serve the Phase 3 Groq-powered RAG pipeline locally via a minimal FastAPI backend and a clean, tiny UI matching all UX and compliance requirements.

> Deployment (Docker, cloud hosting, CI/CD) is intentionally excluded until a later stage.

## Implemented Components (`phase4/`, `phase4_run.py`)
1. **Local FastAPI Backend & Built-in Tiny UI (`phase4/api.py`)**
   - `GET /`: Serves the Tiny HTML/JS single-page UI directly at `http://127.0.0.1:8000/`.
   - `POST /api/chat`: Validates `{ "query": "..." }` through `MutualFundFAQPipeline.answer_query()` and returns `{ answer, source_url, last_updated, intent, matched_scheme_id, used_groq, sentence_count }`.
   - `GET /api/schemes`: Returns the 10 indexed schemes and key factual attributes (`aum`, `nav`, `expense_ratio`, `source_url`, `scraped_at`).
   - `GET /api/health`: Reports readiness, scheme count, and whether `GROQ_API_KEY` is configured.
   - **Zero-PII Logging**: Logs only HTTP status, intent category, and latency—never raw user query text.
2. **Streamlit Manual-Testing Frontend (`phase4/ui.py` & `app.py`)**
   - Launchable via `streamlit run app.py` or `python phase4_run.py --mode streamlit`.
   - Includes chat history (`st.chat_input` / `st.chat_message`), 3 clickable example question buttons, `"Facts-only. No investment advice."` & PII disclaimer, single source link + freshness timestamp, sidebar status/indexed schemes reference, quick guardrail test buttons, and expandable pipeline inspection JSON (intent, scheme match, `used_groq`, model, sentence count).
3. **Tiny UI Requirements Covered**
   - Welcome line introducing the Mutual Fund Facts-Only FAQ Assistant.
   - Persistent compliance note: `"Facts-only. No investment advice."` plus PII warning.
   - **3 clickable example questions**:
     1. *"What is the expense ratio of ICICI Prudential Large Cap Fund?"*
     2. *"What is the lock-in period for ELSS mutual funds?"*
     3. *"How do I download my capital-gains statement?"*
   - Answer card displaying `<= 3` sentences, 1 clickable source link, and `Last updated from sources: <YYYY-MM-DD>`.
4. **Runner (`phase4/run.py` & `phase4_run.py`)**: Launch FastAPI + Tiny UI (`--mode api`) or Streamlit (`--mode streamlit`).
