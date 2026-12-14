"""Pre-LLM PII detector and blocker (zero-storage, zero-logging policy)."""

from __future__ import annotations

import re
from typing import List, Tuple
from pydantic import BaseModel, Field


PII_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)),
    ("AADHAAR", re.compile(r"(?<![₹\d.])\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b(?![\d.])")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE)),
    (
        "ACCOUNT_OR_OTP",
        re.compile(
            r"\b(?:otp|one\s*time\s*password|account\s*(?:no|num|number)|a/c)\b"
            r"(?:\s*(?:is|was|:|#|-|=))?\s*\d{4,18}\b",
            re.IGNORECASE,
        ),
    ),
)


class PIICheckResult(BaseModel):
    """Result of scanning input text for sensitive personal information."""

    has_pii: bool
    detected_types: List[str] = Field(default_factory=list)


def detect_pii(text: str) -> PIICheckResult:
    """Scan user input for PAN, Aadhaar, emails, phone numbers, IFSC, OTPs, or account numbers.

    Never echoes or returns the matched raw sensitive strings.
    """
    detected: List[str] = []
    for label, pattern in PII_PATTERNS:
        if pattern.search(text):
            detected.append(label)
    return PIICheckResult(has_pii=bool(detected), detected_types=detected)
