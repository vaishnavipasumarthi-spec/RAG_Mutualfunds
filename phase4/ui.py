"""Streamlit Tiny UI for manually testing the Mutual Fund Facts-Only FAQ Assistant."""

from __future__ import annotations

from pathlib import Path
import os
import sys
from typing import Dict, List

import streamlit as st

# Ensure project root is importable when invoked via `streamlit run phase4/ui.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase2.retriever import HybridRetriever
from phase2.run import ensure_phase2_index
from phase3.pipeline import ChatResponse, MutualFundFAQPipeline
from scheduler.daily_refresh import ensure_fresh_daily_data, load_refresh_status, run_daily_refresh


EXAMPLE_QUESTIONS: List[str] = [
    "What is the expense ratio of ICICI Prudential Large Cap Fund?",
    "What is the lock-in period for ELSS mutual funds?",
    "How do I download my capital-gains statement?",
]

GUARDRAIL_TEST_PROMPTS: Dict[str, str] = {
    "Advisory refusal": "Should I buy SBI Contra Fund right now?",
    "Return comparison block": "Compare 3 year returns of HDFC Small Cap and Nippon Small Cap",
    "PII block (PAN)": "My PAN is ABCDE1234F, check my Axis Multicap folio",
    "Out-of-scope scheme": "What is the expense ratio of Mirae Asset Large Cap?",
}


def _sync_streamlit_secrets() -> None:
    """Propagate Streamlit Cloud secrets into environment variables if not already set."""
    try:
        for key in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_ROUTER_MODEL"):
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # Local runs without .streamlit/secrets.toml safely ignore missing secrets
        pass


@st.cache_resource
def _get_pipeline() -> MutualFundFAQPipeline:
    _sync_streamlit_secrets()
    ensure_fresh_daily_data(prefer_live=True)
    exact_store, vector_store = ensure_phase2_index()
    retriever = HybridRetriever(exact_store=exact_store, vector_store=vector_store)
    return MutualFundFAQPipeline(retriever=retriever)


def _submit_query(query: str, pipeline: MutualFundFAQPipeline) -> None:
    cleaned = query.strip()
    if not cleaned:
        return
    resp: ChatResponse = pipeline.answer_query(cleaned)
    # Never store raw PII-flagged input in session chat history
    display_query = "[Blocked: PII detected and discarded]" if resp.intent == "PII_BLOCKED" else cleaned
    st.session_state["messages"].append(
        {
            "query": display_query,
            "response": resp.model_dump(),
        }
    )


def _render_sidebar(pipeline: MutualFundFAQPipeline) -> None:
    schemes = pipeline.retriever.exact_store.list_schemes()
    groq_ready = bool(
        pipeline.synthesizer.api_key
        and pipeline.synthesizer.api_key != "your_groq_api_key_here"
    )
    refresh_status = load_refresh_status()

    with st.sidebar:
        st.header("System Status")
        st.markdown(f"- **Indexed Schemes:** {len(schemes)}")
        st.markdown(f"- **Groq API:** {'Configured' if groq_ready else 'Fallback Mode'}")
        st.markdown(f"- **Groq Model:** `{pipeline.synthesizer.model}`")
        st.markdown("- **Policy:** Strictly `<= 1` API call / question")
        if refresh_status:
            st.markdown(
                f"- **Last Refresh:** `{refresh_status.get('last_run_at', 'N/A')}` "
                f"({refresh_status.get('status', 'unknown')})"
            )
        else:
            st.markdown("- **Last Refresh:** Not yet run")

        if st.button("Refresh Data Now", use_container_width=True):
            run_daily_refresh(prefer_live=True)
            _get_pipeline.clear()
            st.rerun()

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        st.divider()
        st.subheader("Quick Guardrail Tests")
        for label, prompt in GUARDRAIL_TEST_PROMPTS.items():
            if st.button(label, key=f"guard_{label}", use_container_width=True):
                _submit_query(prompt, pipeline)

        st.divider()
        with st.expander(f"Indexed Mutual Funds ({len(schemes)})", expanded=False):
            for s in schemes:
                st.markdown(f"**{s.scheme_name}**")
                st.caption(
                    f"NAV: {s.nav or 'N/A'} | AUM: {s.aum or 'N/A'} | "
                    f"ER: {s.expense_ratio or 'N/A'} | Min SIP: {s.min_sip or 'N/A'}"
                )


def _render_message_pair(item: dict) -> None:
    with st.chat_message("user"):
        st.write(item["query"])

    resp = item["response"]
    with st.chat_message("assistant"):
        st.write(resp["answer"])
        st.markdown(f"**Source:** [{resp['source_url']}]({resp['source_url']})")
        st.caption(
            f"Last updated from sources: {resp['last_updated']} | "
            f"Groq API calls: {resp.get('api_calls_made', 0)}"
        )
        with st.expander("Pipeline Inspection", expanded=False):
            st.json(
                {
                    "intent": resp["intent"],
                    "matched_scheme_id": resp["matched_scheme_id"],
                    "matched_scheme_ids": resp.get("matched_scheme_ids", []),
                    "source_urls": resp.get("source_urls", [resp["source_url"]]),
                    "used_groq": resp["used_groq"],
                    "api_calls_made": resp.get("api_calls_made", 0),
                    "model_name": resp["model_name"],
                    "sentence_count": resp["sentence_count"],
                }
            )


def render_ui() -> None:
    """Render the Streamlit Tiny UI with welcome line, 3 examples, disclaimer, and chat history."""
    st.set_page_config(
        page_title="Mutual Fund Facts-Only FAQ",
        page_icon="📘",
        layout="centered",
    )

    pipeline = _get_pipeline()
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    _render_sidebar(pipeline)

    st.title("Mutual Fund Facts-Only FAQ Assistant")
    st.write(
        "Welcome! Ask factual questions about the 10 indexed INDMoney Direct Growth "
        "mutual funds (expense ratio, exit load, minimum SIP, AUM, NAV, fund manager, "
        "riskometer, benchmark) or general mutual fund FAQs."
    )
    st.warning(
        "**Facts-only. No investment advice.** Do not enter PAN, Aadhaar, account numbers, "
        "OTPs, emails, or phone numbers."
    )

    st.caption("Try an example question:")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for idx, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx].button(example, key=f"ex_{idx}", use_container_width=True):
            _submit_query(example, pipeline)

    for item in st.session_state["messages"]:
        _render_message_pair(item)

    user_query = st.chat_input("Ask a factual question about a mutual fund...")
    if user_query:
        _submit_query(user_query, pipeline)
        st.rerun()


if __name__ == "__main__":
    render_ui()
