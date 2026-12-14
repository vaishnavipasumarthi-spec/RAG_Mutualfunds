# Phase 5: Evaluation, Adversarial Testing & Readiness

## Objective
Verify factual accuracy against Phase 1 ground truth across all 10 mutual funds and 3 general docs, test all privacy and policy guardrails, and produce a repeatable evaluation report prior to future deployment.

## Implemented Components (`phase5/`, `phase5_run.py`)
1. **Golden & Adversarial Dataset (`phase5/golden_set.json`)**
   - Factual cases covering all 10 INDMoney mutual funds (`aum`, `nav`, `fund_manager`, `about_fund`, `expense_ratio`, `exit_load`, `min_sip`, `lock_in_period`, `riskometer`, `benchmark`) + general procedural FAQs (`ELSS lock-in`, `capital-gains statement download`).
   - Adversarial cases: PII probes (PAN, Aadhaar, email, phone, IFSC, OTP), advisory traps, return/CAGR comparison traps, prompt injection, and out-of-scope schemes.
2. **Automated Evaluator (`phase5/run_eval.py`)**
   - Runs every case through `MutualFundFAQPipeline` and asserts:
     - `sentence_count <= 3`
     - Single allowlisted `source_url`
     - `"Last updated from sources:"` footer present
     - Exact `intent`, `matched_scheme_id`, and expected factual substrings
     - Zero PII strings echoed in output or captured in logs
   - Writes detailed summary JSON to `data/eval/phase5_report.json`.
3. **Runner (`phase5_run.py`)**: CLI entrypoint returning exit code `0` when all assertions pass.
