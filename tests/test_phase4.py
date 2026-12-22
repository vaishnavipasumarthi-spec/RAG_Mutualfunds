"""Tests for Phase 4 FastAPI backend, Tiny UI, route schema, and zero-PII logging."""

import logging
from fastapi import HTTPException
import pytest
from pydantic import ValidationError

from phase4.api import ChatRequest, EXAMPLE_QUESTIONS, create_app


def _route_map(app):
    return {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}


def test_phase4_health_schemes_and_tiny_ui() -> None:
    app = create_app()
    routes = _route_map(app)
    assert {"/", "/api/health", "/api/schemes", "/api/chat"}.issubset(routes.keys())

    health_data = routes["/api/health"]()
    assert health_data["status"] == "ok"
    assert health_data["schemes_indexed"] == 10

    schemes_data = routes["/api/schemes"]()
    assert schemes_data["count"] == 10

    ui_resp = routes["/"]()
    assert ui_resp.status_code == 200
    html = ui_resp.body.decode("utf-8")
    assert "Facts-only. No investment advice." in html
    assert "Welcome!" in html
    for question in EXAMPLE_QUESTIONS:
        assert question in html


def test_phase4_chat_endpoints_and_zero_pii_logging(caplog) -> None:
    app = create_app()
    routes = _route_map(app)
    chat_fn = routes["/api/chat"]

    # 0. Request validation
    with pytest.raises(ValidationError):
        ChatRequest(query="")
    with pytest.raises(HTTPException):
        chat_fn(ChatRequest(query="   "))

    # 1. Factual query
    d1 = chat_fn(
        ChatRequest(query="What is the expense ratio of ICICI Prudential Large Cap Fund?")
    )
    assert d1.intent == "FACTUAL_SCHEME"
    assert d1.matched_scheme_id == "icici-prudential-large-cap-fund-direct-plan-growth"
    assert d1.sentence_count <= 3
    assert "1.01%" in d1.answer
    assert (
        d1.source_url
        == "https://www.indmoney.com/mutual-funds/icici-prudential-large-cap-fund-direct-plan-growth"
    )

    # 2. PII query must be blocked and never appear in API logs
    with caplog.at_level(logging.INFO, logger="mf_faq.api"):
        d2 = chat_fn(ChatRequest(query="My PAN is ABCDE1234F, check my mutual fund"))
    assert d2.intent == "PII_BLOCKED"
    assert "ABCDE1234F" not in d2.answer
    assert "ABCDE1234F" not in caplog.text

    # 3. Advisory query refused politely
    d3 = chat_fn(ChatRequest(query="Should I buy Axis Multicap right now?"))
    assert d3.intent == "ADVISORY_OPINION"
    assert d3.source_url == "https://investor.sebi.gov.in/"


def test_phase4_streamlit_ui_renders_and_handles_click(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest
    from phase3.synthesizer import GroqSynthesizer
    import phase4.ui as ui_mod

    # Keep AppTest fast inside sandbox by disabling external Groq and live refresh calls
    monkeypatch.setattr(GroqSynthesizer, "_get_client", lambda self: None)
    monkeypatch.setattr(ui_mod, "ensure_fresh_daily_data", lambda prefer_live=True: None)

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert "Mutual Fund Facts-Only FAQ Assistant" in at.title[0].value
    assert any("Facts-only. No investment advice." in w.value for w in at.warning)

    # Click first example question button
    at.button(key="ex_0").click().run()
    assert not at.exception
    all_markdown = " ".join(m.value for m in at.markdown)
    assert "https://www.indmoney.com/mutual-funds/icici-prudential-large-cap-fund-direct-plan-growth" in all_markdown
