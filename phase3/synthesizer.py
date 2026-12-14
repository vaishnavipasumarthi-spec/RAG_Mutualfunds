"""Grounded answer synthesis via Groq API with deterministic offline fallback."""

from __future__ import annotations

import os
from typing import Any, Optional
from dotenv import load_dotenv
from pydantic import BaseModel

from config.settings import PROJECT_ROOT
from phase2.retriever import RetrievedEvidence

try:
    from groq import Groq
except ImportError:  # pragma: no cover - optional runtime guard
    Groq = None  # type: ignore[assignment]


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

SYSTEM_PROMPT = (
    "You are a Mutual Fund Facts-Only FAQ assistant. "
    "Answer the user's question using ONLY the provided factual context. "
    "Follow these strict rules:\n"
    "1. Provide facts only. Never give investment advice, recommendations, or buy/sell opinions.\n"
    "2. Never compute, estimate, or compare returns or historical performance.\n"
    "3. Keep your answer to AT MOST 3 concise sentences.\n"
    "4. Do NOT include any URLs or links in your answer text (the system attaches the verified source link).\n"
    "5. If the requested fact is not present in the provided context, state clearly that it is unavailable in the retrieved facts."
)


class SynthesisResult(BaseModel):
    """Draft answer returned by the synthesizer before output verification."""

    draft_text: str
    used_groq: bool
    model_name: str
    api_calls_made: int = 0


def _build_context_block(evidence: RetrievedEvidence) -> str:
    """Format retrieved chunks and canonical attributes into a concise grounding prompt."""
    lines = []
    if evidence.scheme_records:
        rec = evidence.scheme_records[0]
        lines.append(f"Scheme Name: {rec.scheme_name}")
    for idx, chunk in enumerate(evidence.chunks, start=1):
        lines.append(f"[Fact {idx} | topic={chunk.topic}] {chunk.text}")
    return "\n".join(lines)


def _deterministic_fallback(evidence: RetrievedEvidence) -> str:
    """Build a concise <=3 sentence factual answer directly from top retrieved chunks."""
    if not evidence.chunks:
        return "The requested factual details are not available in the indexed sources."

    selected = [chunk.text.strip() for chunk in evidence.chunks[:2] if chunk.text.strip()]
    joined = " ".join(selected)
    # Keep concise while preserving exact numbers
    return joined[:500].strip()


class GroqSynthesizer:
    """Synthesizes concise <=3 sentence factual answers using the Groq API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        self._client = client

    def _get_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        if not self.api_key or Groq is None or self.api_key == "your_groq_api_key_here":
            return None
        # max_retries=0 guarantees strictly 1 Groq API call per question (no hidden retries).
        self._client = Groq(api_key=self.api_key, max_retries=0)
        return self._client

    def synthesize(self, query: str, evidence: RetrievedEvidence) -> SynthesisResult:
        """Generate a grounded <=3 sentence draft answer from RetrievedEvidence."""
        if not evidence.chunks:
            return SynthesisResult(
                draft_text="The requested factual details are not available in the current sources.",
                used_groq=False,
                model_name="fallback",
            )

        client = self._get_client()
        if client is None:
            return SynthesisResult(
                draft_text=_deterministic_fallback(evidence),
                used_groq=False,
                model_name="deterministic-fallback",
            )

        context_block = _build_context_block(evidence)
        user_prompt = (
            f"Factual Context:\n{context_block}\n\n"
            f"User Question: {query}\n\n"
            "Answer in at most 3 concise sentences using only the facts above (no URLs, no advice, no returns):"
        )

        try:
            completion = client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                max_tokens=220,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (completion.choices[0].message.content or "").strip()
            if not content:
                return SynthesisResult(
                    draft_text=_deterministic_fallback(evidence),
                    used_groq=False,
                    model_name="deterministic-fallback",
                    api_calls_made=1,
                )
            return SynthesisResult(
                draft_text=content,
                used_groq=True,
                model_name=self.model,
                api_calls_made=1,
            )
        except Exception:
            return SynthesisResult(
                draft_text=_deterministic_fallback(evidence),
                used_groq=False,
                model_name="deterministic-fallback",
                api_calls_made=1,
            )
