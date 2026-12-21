# High-Level System Architecture — Mutual Fund Facts-Only RAG Chatbot

```mermaid
flowchart TD
    subgraph P1["Phase 1: Data Ingestion (Scraping & Daily NAV)"]
        URLs["10 INDmoney URLs + AMFI NAVAll.txt + Official FAQs"]
        Scraper["Scraping & Sanitization Engine (Strips Returns/CAGR)"]
        JSONStore["Structured JSON Store (10 Per-Fund JSONs + General FAQs)"]
        URLs --> Scraper
        Scraper --> JSONStore
    end

    subgraph P5["Daily Scheduler & Phase 5 Evaluation (Orchestrator)"]
        Cron["GitHub Actions Cron (07:00 IST) / Daily Refresh Worker"]
    end

    subgraph P2["Phase 2: Chunking & Dual Store"]
        DualIngest["SQLite Exact Store + NumPy TF-IDF Vector Ingestion"]
    end

    subgraph P3["Phase 3: Backend Layer (Guardrails, Groq RAG & FastAPI)"]
        Router{"PII Gate & Intent Router"}
        Retriever["Multi-Fund Entity Resolver + Hybrid DB Retrieval"]
        Generator["Groq Generator (qwen/qwen3.8-27b, <=1 Call) + Verifier"]
        Router --> Retriever
        Retriever --> Generator
    end

    subgraph P4["Phase 4: Frontend Layer (Streamlit Tiny UI)"]
        QueryUI["User Query (Welcome + 3 Examples + Disclaimer)"]
        AnswerUI["Factual Answer (<=3 Sentences) + 1 Citation + Last Updated"]
    end

    JSONStore --> DualIngest

    Cron -->|"1. Trigger Scrape & AMFI NAV Sync"| Scraper
    Cron -->|"2. Trigger Re-indexing (242+ Chunks)"| DualIngest
    Cron -->|"3. Notify Freshness & Run 36 Evals"| Router
    Cron -->|"4. Update Last Synced Status"| QueryUI

    QueryUI --> Router
    Generator --> AnswerUI
```
