"""Official AMFI daily NAVAll.txt fetcher and SchemeFactRecord updater."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import httpx

from config.settings import AppSettings, RAW_DATA_DIR
from ingestion.fetcher import validate_allowlisted_url
from ingestion.parser import SchemeFactRecord


AMFI_NAV_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"


@dataclass(frozen=True)
class AMFINavEntry:
    """Parsed official daily NAV entry from AMFI NAVAll.txt."""

    scheme_code: str
    nav_value: str
    nav_date_display: str
    scraped_at: str

    @property
    def formatted_nav(self) -> str:
        return f"₹{self.nav_value} (as on {self.nav_date_display})"


def _format_nav_number(raw_nav: str) -> Optional[str]:
    try:
        val = float(raw_nav.strip())
    except ValueError:
        return None
    return f"{val:.2f}"


def _format_amfi_date(raw_date: str) -> str:
    cleaned = raw_date.strip()
    for fmt in ("%d-%b-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%d %b %Y")
        except ValueError:
            continue
    return cleaned


def parse_amfi_navall(text: str, scraped_at: Optional[str] = None) -> Dict[str, AMFINavEntry]:
    """Parse AMFI semicolon-delimited NAVAll.txt into a map keyed by Scheme Code."""
    stamp = scraped_at or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    entries: Dict[str, AMFINavEntry] = {}

    for line in text.splitlines():
        if ";" not in line:
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue

        scheme_code = parts[0]
        raw_nav = parts[-2]
        raw_date = parts[-1]
        formatted_val = _format_nav_number(raw_nav)
        if not formatted_val or not raw_date:
            continue

        entries[scheme_code] = AMFINavEntry(
            scheme_code=scheme_code,
            nav_value=formatted_val,
            nav_date_display=_format_amfi_date(raw_date),
            scraped_at=stamp,
        )
    return entries


def fetch_amfi_navs(
    allowed_domains: Iterable[str],
    settings: Optional[AppSettings] = None,
    raw_dir: Path = RAW_DATA_DIR,
    client: Optional[httpx.Client] = None,
) -> Dict[str, AMFINavEntry]:
    """Fetch official daily NAVs from AMFI portal.amfiindia.com and cache raw file."""
    validate_allowlisted_url(AMFI_NAV_URL, allowed_domains)
    cfg = settings or AppSettings()
    raw_dir.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=max(cfg.request_timeout_seconds, 25.0),
        follow_redirects=True,
        headers={"User-Agent": cfg.user_agent},
    )
    try:
        resp = http_client.get(AMFI_NAV_URL)
        resp.raise_for_status()
        text = resp.text
        (raw_dir / "amfi_navall.txt").write_text(text, encoding="utf-8")
        return parse_amfi_navall(text)
    finally:
        if owns_client:
            http_client.close()


def apply_amfi_nav_to_record(
    record: SchemeFactRecord,
    entry: AMFINavEntry,
) -> SchemeFactRecord:
    """Overlay latest official AMFI daily NAV, FAQ NAV answer, and scraped_at date."""
    updated_faqs = []
    for faq in record.faqs:
        q = faq.get("question", "")
        if "current nav" in q.lower():
            updated_faqs.append(
                {
                    "question": q,
                    "answer": (
                        f"The latest NAV of the fund as on {entry.nav_date_display} "
                        f"is ₹{entry.nav_value}."
                    ),
                }
            )
        else:
            updated_faqs.append(faq)

    return record.model_copy(
        update={
            "nav": entry.formatted_nav,
            "faqs": updated_faqs,
            "scraped_at": entry.scraped_at,
        }
    )
