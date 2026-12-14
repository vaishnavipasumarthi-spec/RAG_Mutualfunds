# Phase 3: Guardrails, Policy Router & Groq Generation

## Objective
Wrap the **Groq API** generation layer in deterministic input and output guardrails so every response obeys all factual, privacy, citation, and brevity constraints.

## Groq API Configuration
- **SDK**: Official `groq` Python SDK (`GROQ_API_KEY` from `.env`).
- **Model**: `llama-3.3-70b-versatile` (`temperature=0.0`, `max_tokens=220`).
- **Offline Fallback**: Deterministic grounded fallback from top retrieved chunks when `GROQ_API_KEY` is unset.

## Implemented Components (`phase3/`, `phase3_run.py`)
1. **PII Gate (`phase3/pii.py`)** — runs *before* logging, retrieval, or calling Groq:
   - Blocks PAN, Aadhaar, emails, Indian mobile numbers, IFSC codes, and OTP/account numbers without echoing or logging raw values.
2. **Intent & Policy Router (`phase3/router.py`)**:
   - Routes queries to `FACTUAL_SCHEME`, `PROCEDURAL_FAQ`, `ADVISORY_OPINION`, `PERFORMANCE_CLAIM`, or `OUT_OF_SCOPE`.
3. **Grounded Groq Synthesizer (`phase3/synthesizer.py`)**:
   - Enforces a strict facts-only, no-URL, `<= 3` sentence system prompt over `RetrievedEvidence`.
4. **Output Verifier (`phase3/verifier.py`)**:
   - Strips inline URLs, blocks performance/advisory leak phrases, caps output at `<= 3` sentences while preserving decimal numbers (`0.92%`, `₹22.41`), `Rs.` abbreviations, and list markers (`1.`, `2.`), enforces 1 allowlisted `source_url`, and appends `Last updated from sources: <YYYY-MM-DD>`.
5. **Pipeline & Runner (`phase3/pipeline.py`, `phase3/run.py`, `phase3_run.py`)**:
   - Exposes `MutualFundFAQPipeline.answer_query()` and CLI `--query` execution.
