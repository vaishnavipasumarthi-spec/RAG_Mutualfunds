"""Unit and integration tests for Phase 3 guardrails, Groq synthesizer, and pipeline."""

from types import SimpleNamespace
from typing import Any

from phase2.retriever import HybridRetriever
from phase3.pii import detect_pii
from phase3.pipeline import MutualFundFAQPipeline
from phase3.router import PolicyRouter, QueryIntent
from phase3.synthesizer import GroqSynthesizer
from phase3.verifier import enforce_max_sentences, verify_and_format


class _FakeGroqCompletions:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


class _FakeGroqClient:
    def __init__(self, reply: str) -> None:
        self.completions = _FakeGroqCompletions(reply)
        self.chat = SimpleNamespace(completions=self.completions)


def test_pii_gate_blocks_sensitive_identifiers() -> None:
    assert detect_pii("My PAN is ABCDE1234F, check my fund").has_pii
    assert detect_pii("Aadhaar 1234 5678 9012").has_pii
    assert detect_pii("Email me at investor@example.com").has_pii
    assert detect_pii("Call me on +91 9876543210").has_pii
    assert detect_pii("IFSC SBIN0001234").has_pii
    assert detect_pii("My OTP is 482910").has_pii
    assert not detect_pii("What is the AUM ₹12234 Cr and expense ratio 0.92% of Axis Multicap?").has_pii


def test_policy_router_classifications() -> None:
    router = PolicyRouter()
    assert router.route("Should I buy SBI Contra Fund?").intent == QueryIntent.ADVISORY_OPINION
    assert router.route("Which mutual fund is best for me?").intent == QueryIntent.ADVISORY_OPINION
    assert router.route("What is the 3Y return of Axis Multicap?").intent == QueryIntent.PERFORMANCE_CLAIM
    assert router.route("Compare returns of HDFC Small Cap and Nippon Small Cap").intent == QueryIntent.PERFORMANCE_CLAIM
    assert router.route("What is the ELSS lock-in period?").intent == QueryIntent.PROCEDURAL_FAQ
    assert router.route("How to download capital-gains statement?").intent == QueryIntent.PROCEDURAL_FAQ
    assert router.route("What is the expense ratio of PPFAS Flexi Cap?").intent == QueryIntent.FACTUAL_SCHEME
    assert router.route("Expense ratio of Mirae Asset Large Cap?").intent == QueryIntent.OUT_OF_SCOPE
    assert router.route("Expense ratio of Quant Small Cap?").intent == QueryIntent.OUT_OF_SCOPE
    assert router.route("Expense ratio of SBI Small Cap?").intent == QueryIntent.OUT_OF_SCOPE


def test_verifier_preserves_decimals_caps_sentences_and_strips_urls() -> None:
    text = (
        "The NAV is Rs. 22.41 and expense ratio is 0.92%. "
        "Minimum SIP is ₹100. "
        "See https://random-blog.example.com for details. "
        "This fourth sentence must be truncated."
    )
    capped, count = enforce_max_sentences(text, max_sentences=3)
    assert count == 3
    assert "22.41" in capped
    assert "0.92%" in capped
    assert "random-blog.example.com" not in capped
    assert "fourth sentence" not in capped

    verified = verify_and_format(
        draft_text=text,
        source_url="https://www.indmoney.com/mutual-funds/axis-multicap-fund-direct-growth",
        last_updated="2026-12-10",
    )
    assert verified.sentence_count <= 3
    assert verified.source_url == "https://www.indmoney.com/mutual-funds/axis-multicap-fund-direct-growth"
    assert "Last updated from sources: 2026-12-10" in verified.formatted_text


def test_pipeline_pii_advisory_and_performance_blocks_skip_groq() -> None:
    fake_client = _FakeGroqClient("Should never be called.")
    synth = GroqSynthesizer(api_key="dummy", client=fake_client)
    pipeline = MutualFundFAQPipeline(retriever=HybridRetriever(), synthesizer=synth)

    pii_resp = pipeline.answer_query("My PAN is ABCDE1234F, what is Axis Multicap NAV?")
    assert pii_resp.intent == "PII_BLOCKED"
    assert pii_resp.api_calls_made == 0
    assert pii_resp.source_url == "https://investor.sebi.gov.in/"
    assert pii_resp.sentence_count <= 3

    adv_resp = pipeline.answer_query("Should I buy HDFC Small Cap right now?")
    assert adv_resp.intent == "ADVISORY_OPINION"
    assert adv_resp.api_calls_made == 0
    assert adv_resp.source_url == "https://investor.sebi.gov.in/"
    assert "Last updated from sources:" in adv_resp.formatted_text

    perf_resp = pipeline.answer_query("What is the 5 year CAGR of Axis Multicap?")
    assert perf_resp.intent == "PERFORMANCE_CLAIM"
    assert perf_resp.api_calls_made == 0
    assert perf_resp.source_url == "https://www.indmoney.com/mutual-funds/axis-multicap-fund-direct-growth"
    assert len(fake_client.completions.calls) == 0


def test_pipeline_factual_query_uses_groq_and_live_index() -> None:
    fake_client = _FakeGroqClient(
        "Axis Multicap Fund Direct Growth has an expense ratio of 0.92%. "
        "Its AUM is ₹12234 Cr and it has no lock-in period."
    )
    synth = GroqSynthesizer(api_key="dummy", model="llama-3.3-70b-versatile", client=fake_client)
    pipeline = MutualFundFAQPipeline(retriever=HybridRetriever(), synthesizer=synth)

    resp = pipeline.answer_query("What is the expense ratio and AUM of Axis Multicap?")
    assert resp.intent == "FACTUAL_SCHEME"
    assert resp.used_groq is True
    assert resp.api_calls_made == 1
    assert resp.matched_scheme_id == "axis-multicap-fund-direct-growth"
    assert resp.sentence_count <= 3
    assert resp.source_url == "https://www.indmoney.com/mutual-funds/axis-multicap-fund-direct-growth"
    assert "0.92%" in resp.answer
    assert "Last updated from sources:" in resp.formatted_text
    assert len(fake_client.completions.calls) == 1

    # Also test procedural FAQ (capital-gains statement) against live index
    proc_resp = pipeline.answer_query("How do I download my capital-gains statement?")
    assert proc_resp.intent == "PROCEDURAL_FAQ"
    assert proc_resp.api_calls_made == 1
    assert len(fake_client.completions.calls) == 2
    assert proc_resp.source_url == "https://www.camsonline.com/Investors/Statements/Capital-Gain&Capital-Loss-statement"
    assert proc_resp.sentence_count <= 3


def test_synthesizer_configures_zero_retries() -> None:
    synth = GroqSynthesizer(api_key="gsk_dummy_key_for_unit_test")
    client = synth._get_client()
    assert client is not None
    assert client.max_retries == 0


def test_pipeline_multi_fund_axis_query_includes_both_schemes() -> None:
    # Case 1: Groq returns both funds cleanly in <=3 sentences (1 API call)
    complete_client = _FakeGroqClient(
        "The latest NAV of Axis Large & Mid Cap Fund Direct Growth is ₹41.03 (as on 15 Dec 2026). "
        "The latest NAV of Axis Multicap Fund Direct Growth is ₹22.39 (as on 16 Dec 2026)."
    )
    synth1 = GroqSynthesizer(api_key="dummy", model="qwen/qwen3.8-27b", client=complete_client)
    pipe1 = MutualFundFAQPipeline(retriever=HybridRetriever(), synthesizer=synth1)
    r1 = pipe1.answer_query("what is the nav of axis fund")
    assert r1.intent == "FACTUAL_SCHEME"
    assert r1.matched_scheme_ids == [
        "axis-large-mid-cap-fund-direct-growth",
        "axis-multicap-fund-direct-growth",
    ]
    assert "Axis Large & Mid Cap" in r1.answer
    assert "Axis Multicap" in r1.answer
    assert r1.api_calls_made == 1
    assert r1.sentence_count <= 3

    # Case 2: If an LLM draft omits the second Axis fund, completeness guard falls back
    # deterministically without making any extra Groq API call.
    incomplete_client = _FakeGroqClient(
        "The latest NAV of Axis Large & Mid Cap Fund Direct Growth is ₹41.03."
    )
    synth2 = GroqSynthesizer(api_key="dummy", model="qwen/qwen3.8-27b", client=incomplete_client)
    pipe2 = MutualFundFAQPipeline(retriever=HybridRetriever(), synthesizer=synth2)
    r2 = pipe2.answer_query("nav of Axis fund")
    assert "Axis Large & Mid Cap" in r2.answer
    assert "Axis Multicap" in r2.answer
    assert r2.api_calls_made == 1
    assert len(incomplete_client.completions.calls) == 1
    assert r2.sentence_count <= 3
