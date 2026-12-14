"""Local FastAPI server and built-in Tiny UI for the Mutual Fund Facts-Only FAQ Assistant."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from phase2.retriever import HybridRetriever
from phase2.run import ensure_phase2_index
from phase3.pipeline import ChatResponse, MutualFundFAQPipeline
from scheduler.daily_refresh import load_refresh_status


# Zero-PII logger: records only intent, status, and latency—never raw query strings.
logger = logging.getLogger("mf_faq.api")

EXAMPLE_QUESTIONS: List[str] = [
    "What is the expense ratio of ICICI Prudential Large Cap Fund?",
    "What is the lock-in period for ELSS mutual funds?",
    "How do I download my capital-gains statement?",
]

TINY_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mutual Fund Facts-Only FAQ Assistant</title>
  <style>
    :root {
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #162033;
      --muted: #5a667d;
      --accent: #0f5cc0;
      --accent-soft: #eaf2fd;
      --border: #dce3ee;
      --warn-bg: #fff8e6;
      --warn-border: #f0cf7b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 760px;
      margin: 36px auto;
      padding: 0 16px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 24px;
      box-shadow: 0 4px 16px rgba(22, 32, 51, 0.05);
    }
    h1 { font-size: 1.45rem; margin: 0 0 6px; }
    .welcome { color: var(--muted); margin: 0 0 14px; font-size: 0.98rem; }
    .banner {
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 0.9rem;
      margin-bottom: 18px;
    }
    .examples-label {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    .example-btn {
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid #c7dcfa;
      border-radius: 999px;
      padding: 7px 13px;
      font-size: 0.88rem;
      cursor: pointer;
      text-align: left;
    }
    .example-btn:hover { background: #dceafe; }
    form {
      display: flex;
      gap: 10px;
      margin-bottom: 18px;
    }
    input[type="text"] {
      flex: 1;
      padding: 11px 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.98rem;
    }
    button[type="submit"] {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 11px 18px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    button[type="submit"]:disabled { opacity: 0.6; cursor: wait; }
    .answer-box {
      border-top: 1px solid var(--border);
      padding-top: 16px;
      display: none;
    }
    .answer-text { font-size: 1rem; margin: 0 0 12px; }
    .meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      font-size: 0.86rem;
      color: var(--muted);
    }
    .source-pill {
      display: inline-block;
      background: var(--accent-soft);
      color: var(--accent);
      padding: 4px 10px;
      border-radius: 6px;
      text-decoration: none;
      font-weight: 500;
      word-break: break-all;
    }
    .source-pill:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <main class="container">
    <section class="card">
      <h1>Mutual Fund Facts-Only FAQ Assistant</h1>
      <p class="welcome">
        Welcome! Ask factual questions about the 10 indexed INDMoney Direct Growth mutual funds
        (expense ratio, exit load, minimum SIP, AUM, NAV, fund manager, riskometer, benchmark)
        or general mutual fund FAQs.
      </p>
      <div class="banner">
        <strong>Facts-only. No investment advice.</strong>
        Do not enter PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.
      </div>

      <div class="examples-label">Example questions</div>
      <div class="examples">
        <button type="button" class="example-btn" onclick="askExample(this.textContent)">What is the expense ratio of ICICI Prudential Large Cap Fund?</button>
        <button type="button" class="example-btn" onclick="askExample(this.textContent)">What is the lock-in period for ELSS mutual funds?</button>
        <button type="button" class="example-btn" onclick="askExample(this.textContent)">How do I download my capital-gains statement?</button>
      </div>

      <form id="faq-form" onsubmit="submitQuery(event)">
        <input id="query-input" type="text" placeholder="Ask a factual question about a mutual fund..." required />
        <button id="submit-btn" type="submit">Ask</button>
      </form>

      <div id="answer-box" class="answer-box">
        <p id="answer-text" class="answer-text"></p>
        <div class="meta-row">
          <a id="source-link" class="source-pill" href="#" target="_blank" rel="noopener noreferrer"></a>
          <span id="last-updated"></span>
        </div>
      </div>
    </section>
  </main>

  <script>
    function askExample(text) {
      document.getElementById("query-input").value = text;
      submitQuery(new Event("submit"));
    }

    async function submitQuery(event) {
      event.preventDefault();
      const input = document.getElementById("query-input");
      const btn = document.getElementById("submit-btn");
      const box = document.getElementById("answer-box");
      const query = input.value.trim();
      if (!query) return;

      btn.disabled = true;
      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Request failed");
        }
        document.getElementById("answer-text").textContent = data.answer;
        const link = document.getElementById("source-link");
        link.href = data.source_url;
        link.textContent = "Source: " + data.source_url;
        document.getElementById("last-updated").textContent =
          "Last updated from sources: " + data.last_updated;
        box.style.display = "block";
      } catch (err) {
        document.getElementById("answer-text").textContent = "Error: " + err.message;
        document.getElementById("source-link").textContent = "";
        document.getElementById("last-updated").textContent = "";
        box.style.display = "block";
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


class ChatRequest(BaseModel):
    """Incoming chat question payload."""

    query: str = Field(..., min_length=1, max_length=600)


def create_app(pipeline: Optional[MutualFundFAQPipeline] = None) -> FastAPI:
    """Create and configure the local FastAPI application."""
    app = FastAPI(
        title="Mutual Fund Facts-Only FAQ Assistant",
        description="Facts-only mutual fund RAG prototype powered by Phase 2 hybrid retrieval and Groq API.",
        version="0.1.0",
    )
    if pipeline is None:
        exact_store, vector_store = ensure_phase2_index()
        pipeline = MutualFundFAQPipeline(
            retriever=HybridRetriever(exact_store=exact_store, vector_store=vector_store)
        )
    app.state.pipeline = pipeline

    @app.get("/", response_class=HTMLResponse)
    def tiny_ui() -> HTMLResponse:
        return HTMLResponse(content=TINY_UI_HTML)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        pipe: MutualFundFAQPipeline = app.state.pipeline
        schemes = pipe.retriever.exact_store.list_schemes()
        groq_ready = bool(
            pipe.synthesizer.api_key and pipe.synthesizer.api_key != "your_groq_api_key_here"
        )
        return {
            "status": "ok",
            "schemes_indexed": len(schemes),
            "groq_configured": groq_ready,
            "model": pipe.synthesizer.model,
            "last_refresh": load_refresh_status(),
        }

    @app.get("/api/schemes")
    def list_schemes() -> Dict[str, Any]:
        pipe: MutualFundFAQPipeline = app.state.pipeline
        schemes = pipe.retriever.exact_store.list_schemes()
        return {
            "count": len(schemes),
            "schemes": [
                {
                    "scheme_id": s.scheme_id,
                    "scheme_name": s.scheme_name,
                    "amc_name": s.amc_name,
                    "category": s.category,
                    "aum": s.aum,
                    "nav": s.nav,
                    "expense_ratio": s.expense_ratio,
                    "source_url": s.source_url,
                    "scraped_at": s.scraped_at,
                }
                for s in schemes
            ],
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        cleaned = request.query.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Query must not be empty.")

        start = time.perf_counter()
        pipe: MutualFundFAQPipeline = app.state.pipeline
        response = pipe.answer_query(cleaned)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        # Log only anonymized operational metadata—never raw query text.
        logger.info(
            "chat_completed intent=%s scheme=%s used_groq=%s latency_ms=%.2f",
            response.intent,
            response.matched_scheme_id,
            response.used_groq,
            latency_ms,
        )
        return response

    return app


app = create_app()
