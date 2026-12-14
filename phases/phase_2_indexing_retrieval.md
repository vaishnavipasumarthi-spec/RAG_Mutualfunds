# Phase 2: Chunking, Metadata Indexing & Hybrid Retrieval

## Objective
Transform Phase 1 validated records (per-fund JSON files in `data/processed/schemes/*.json`, combined `data/processed/schemes.json`, and `data/processed/general_faqs.json`) into a hybrid local retrieval index that prevents cross-scheme confusion.

## Implemented Components (`phase2/`, `phase2_run.py`)
1. **Fact-Preserving Chunker (`phase2/chunker.py`)**
   - Generates per-scheme summary chunks, atomic attribute chunks (`aum`, `nav`, `inception_date`, `turnover`, `fund_manager`, `about_fund`, `investment_objective`, `holdings`, `taxation`, `expense_ratio`, `exit_load`, `min_sip`, `min_lumpsum`, `lock_in_period`, `riskometer`, `benchmark`, `category`), scheme FAQ chunks, and overlapping general FAQ chunks.
   - Every `FactChunk` carries `chunk_id`, `doc_id`, `scheme_id`, `scheme_name`, `topic`, `source_type`, `source_url`, and `scraped_at`.
2. **Dual Local Index (`phase2/store.py`)**
   - **Exact Lookup Store**: `ExactSchemeStore` (`SQLite` at `data/index/phase2_index.db`) keyed by `scheme_id` and `topic`.
   - **Local Vector Store**: `LocalVectorStore` (`NumPy` word unigram/bigram + character 3-gram TF-IDF cosine store persisted at `data/vector_db/`) supporting exact metadata filtering without external model downloads.
3. **Scheme Entity Resolver (`phase2/resolver.py`)**
   - Maps aliases (`PPFAS`, `ICICI Large Cap`, `SBI Contra`, etc.) and fuzzy tokens (`rapidfuzz` when installed, else `difflib.SequenceMatcher`) to exact `scheme_id`s.
   - Enforces distinctive category token checks (`small` vs `multicap` vs `contra`) and **AMC brand-token matching** (`_AMC_BRAND_TOKENS`) so unindexed funds (e.g., *"Mirae Asset Large Cap"*) never falsely match an indexed scheme.
4. **Hybrid Retriever (`phase2/retriever.py`)**
   - Detects `TOPIC_HINTS`, resolves `scheme_id`, queries `ExactSchemeStore` + metadata-filtered `LocalVectorStore`, and returns `RetrievedEvidence` with single `primary_source_url` and `last_updated`.
5. **CLI Runner (`phase2/run.py` & `phase2_run.py`)**
   - Loads `data/processed/schemes/*.json` first (with `schemes.json` fallback) and builds the dual index (`10` schemes + `3` general docs = `242` chunks).
