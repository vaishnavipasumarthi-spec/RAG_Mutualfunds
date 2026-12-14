# Phase 1: Data Acquisition, Parsing & Canonical Normalization

## Objective
Fetch, sanitize, parse, and validate factual mutual fund data from the 10 seed INDMoney scheme pages and 3 official public procedural/educational URLs into a structured local dataset.

## Scope & Guardrails
- **Public Sources Only**: Only URLs explicitly listed in `config/sources.yaml` (`allowed_domains` enforced). No third-party blogs, no logged-in app backend screenshots.
- **Anti-Performance Filter**: Strip `Returns` sections, CAGR/XIRR percentages, `"Since Inception"` returns, `"What is the return on the fund?"` FAQs, and advisory/return-claim prose at ingestion time.
- **Freshness Provenance**: Store UTC `scraped_at` dates and SHA-256 content hashes for every snapshot (`Last updated from sources: <YYYY-MM-DD>`).

## Target Seed URLs (10 Schemes)
1. `https://www.indmoney.com/mutual-funds/icici-prudential-large-cap-fund-direct-plan-growth`
2. `https://www.indmoney.com/mutual-funds/hdfc-small-cap-fund-direct-growth-option`
3. `https://www.indmoney.com/mutual-funds/nippon-india-small-cap-fund-direct-plan-growth-plan`
4. `https://www.indmoney.com/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth`
5. `https://www.indmoney.com/mutual-funds/nippon-india-multi-cap-fund-direct-plan-growth`
6. `https://www.indmoney.com/mutual-funds/sbi-contra-fund-direct-growth`
7. `https://www.indmoney.com/mutual-funds/kotak-large-mid-cap-fund-direct-growth`
8. `https://www.indmoney.com/mutual-funds/bandhan-large-mid-cap-fund-direct-plan-growth`
9. `https://www.indmoney.com/mutual-funds/axis-large-mid-cap-fund-direct-growth`
10. `https://www.indmoney.com/mutual-funds/axis-multicap-fund-direct-growth`

## Official General / Procedural Sources (3 Seed URLs)
1. `elss-lock-in-rules`: `https://www.amfiindia.com/investor/knowledge-center-info?zoneName=CategorizationOfMutualFundSchemes`
2. `capital-gains-statement-download`: `https://www.camsonline.com/Investors/Statements/Capital-Gain&Capital-Loss-statement`
3. `sebi-investor-education`: `https://investor.sebi.gov.in/`

## Implemented Components (`ingestion/`, `config/`, `phase1_run.py`)
- `config/sources.yaml` & `config/settings.py`: Allowlisted scheme URLs, aliases, general sources, and `PROCESSED_SCHEMES_DIR`.
- `ingestion/fetcher.py`: Enforce domain allowlist, detect Cloudflare/anti-bot challenges without bypassing, and load `.html`, `.htm`, or `.txt` snapshots from `data/raw/`.
- `ingestion/sanitizer.py`: Parse HTML, `__NEXT_DATA__`, JSON-LD, and INDMoney's rendered Overview/section/FAQ blocks while removing return/performance sections.
- `ingestion/parser.py`: Pydantic-validated `SchemeFactRecord` & `GeneralFAQRecord`, splits `Min Lumpsum/SIP` (ignoring `"--"`), enriches exit load from factual FAQs, and writes **one separate JSON file per mutual fund** (`data/processed/schemes/<scheme_id>.json`) plus `data/processed/schemes.json` and `data/processed/general_faqs.json`.
- `phase1_run.py`: CLI runner (`--from-local`, `--schemes-only`).

## Extracted Scheme Fields (`SchemeFactRecord`)
- Identity & Classification: `scheme_id`, `scheme_name`, `amc_name`, `aliases`, `plan_type`, `category`
- Core Metrics & Facts: `aum`, `nav`, `inception_date`, `turnover`, `expense_ratio`, `exit_load`, `min_sip`, `min_lumpsum`, `lock_in_period`, `riskometer`, `benchmark`
- Descriptive & Governance: `fund_manager`, `about_fund`, `investment_objective`, `holdings`, `taxation`, `faqs`
- Provenance: `source_url`, `scraped_at`, `content_sha256`

## Status
- Implemented & verified (`10 / 10` scheme JSON files + `3 / 3` general docs populated).
