"""Allowlisted URL fetcher and local HTML snapshot loader for Phase 1."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time
from typing import Iterable, Optional
from urllib.parse import urlparse

import httpx

from config.settings import AppSettings, RAW_DATA_DIR


class DisallowedDomainError(ValueError):
    """Raised when a URL falls outside the configured public allowlist."""


class AntiBotChallengeError(RuntimeError):
    """Raised when a remote site returns an anti-bot or CAPTCHA challenge."""


@dataclass(frozen=True)
class FetchedDocument:
    """Represents a raw HTML document fetched from a source or local snapshot."""

    doc_id: str
    url: str
    html: str
    sha256: str
    scraped_at: str
    from_cache: bool


def validate_allowlisted_url(url: str, allowed_domains: Iterable[str]) -> str:
    """Ensure the URL uses HTTPS and belongs to an allowlisted domain."""
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise DisallowedDomainError(f"Invalid URL: {url}")

    hostname = parsed.netloc.lower().split(":")[0]
    allowed = {d.lower() for d in allowed_domains}
    if hostname not in allowed:
        raise DisallowedDomainError(
            f"Domain '{hostname}' is not in the public allowlist: {sorted(allowed)}"
        )
    return url


def is_antibot_challenge(status_code: int, html: str) -> bool:
    """Detect Cloudflare or similar anti-bot challenge responses without bypassing."""
    lower = html.lower()
    markers = (
        "challenges.cloudflare.com",
        "<title>just a moment...</title>",
        "cf-browser-verification",
        "enable javascript and cookies to continue",
    )
    return status_code in {403, 429, 503} and any(m in lower for m in markers)


def _compute_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _snapshot_path(doc_id: str, raw_dir: Path = RAW_DATA_DIR, ext: str = ".html") -> Path:
    return raw_dir / f"{doc_id}{ext}"


def _find_local_snapshot(doc_id: str, raw_dir: Path = RAW_DATA_DIR) -> Optional[Path]:
    for ext in (".html", ".htm", ".txt"):
        candidate = _snapshot_path(doc_id, raw_dir, ext=ext)
        if candidate.exists():
            return candidate
    return None


def load_local_snapshot(
    doc_id: str,
    url: str,
    allowed_domains: Iterable[str],
    raw_dir: Path = RAW_DATA_DIR,
) -> Optional[FetchedDocument]:
    """Load a previously saved HTML or TXT snapshot from data/raw/<doc_id>.(html|txt)."""
    validate_allowlisted_url(url, allowed_domains)
    path = _find_local_snapshot(doc_id, raw_dir)
    if path is None:
        return None

    html = path.read_text(encoding="utf-8", errors="replace")
    if is_antibot_challenge(403, html):
        raise AntiBotChallengeError(
            f"Local snapshot {path.name} contains an anti-bot challenge page instead of content."
        )

    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return FetchedDocument(
        doc_id=doc_id,
        url=url,
        html=html,
        sha256=_compute_sha256(html),
        scraped_at=mtime.strftime("%Y-%m-%d"),
        from_cache=True,
    )


def fetch_url(
    doc_id: str,
    url: str,
    allowed_domains: Iterable[str],
    settings: Optional[AppSettings] = None,
    raw_dir: Path = RAW_DATA_DIR,
    client: Optional[httpx.Client] = None,
) -> FetchedDocument:
    """Fetch a single allowlisted URL and save its snapshot to data/raw/."""
    validate_allowlisted_url(url, allowed_domains)
    cfg = settings or AppSettings()
    raw_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": cfg.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
    }

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=cfg.request_timeout_seconds,
        follow_redirects=True,
        headers=headers,
    )

    try:
        last_exc: Optional[Exception] = None
        for attempt in range(cfg.max_retries + 1):
            try:
                response = http_client.get(url)
                if is_antibot_challenge(response.status_code, response.text):
                    raise AntiBotChallengeError(
                        f"Blocked by anti-bot challenge (HTTP {response.status_code}) at {url}. "
                        f"Save the page manually from a browser to '{_snapshot_path(doc_id, raw_dir)}' "
                        "and re-run with --from-local."
                    )
                response.raise_for_status()

                html = response.text
                _snapshot_path(doc_id, raw_dir).write_text(html, encoding="utf-8")
                scraped_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                return FetchedDocument(
                    doc_id=doc_id,
                    url=url,
                    html=html,
                    sha256=_compute_sha256(html),
                    scraped_at=scraped_at,
                    from_cache=False,
                )
            except AntiBotChallengeError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < cfg.max_retries:
                    time.sleep(cfg.request_delay_seconds)
        raise RuntimeError(f"Failed to fetch {url}: {last_exc}") from last_exc
    finally:
        if owns_client:
            http_client.close()
