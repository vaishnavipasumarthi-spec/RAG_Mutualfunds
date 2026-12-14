"""HTML/text sanitization, Next.js JSON extraction, and anti-performance filtering."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup, Tag


# Patterns identifying return/performance sections that must be excluded at ingestion
PERFORMANCE_HEADING_PATTERN = re.compile(
    r"\b(returns?|cagr|xirr|alpha|beta|sharpe|sortino|trailing returns?|"
    r"rolling returns?|sip returns?|peer comparison|top performers?|lumpsum calculator|"
    r"historical performance|what is the return)\b",
    re.IGNORECASE,
)

PERFORMANCE_LINE_PATTERN = re.compile(
    r"(\b\d+\s*(y|yr|yrs|year|years|m|mo|month|months)\s*returns?\b|"
    r"\b(cagr|xirr|annualised return|absolute return)\b|"
    r"\bgenerated a return of\b|\breturn of \d|\bper year\b|\bsince inception\b|"
    r"\boutperformed\b|\bunderperformed\b|\balpha generating\b|"
    r"\bhigher returns\b|\bis a good option\b)",
    re.IGNORECASE,
)

ABOUT_HEADING_PATTERN = re.compile(
    r"\b(about(\s+the)?\s+(fund|scheme)|investment\s+objective|fund\s+overview|scheme\s+objective)\b",
    re.IGNORECASE,
)

NOISE_TAGS = ("script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside")

_OVERVIEW_LABEL_MAP: Dict[str, str] = {
    "expense ratio": "expense_ratio",
    "benchmark": "benchmark",
    "aum": "aum",
    "inception date": "inception_date",
    "min lumpsum/sip": "min_lumpsum_sip",
    "min sip": "min_sip",
    "minimum sip": "min_sip",
    "min lumpsum": "min_lumpsum",
    "minimum lumpsum": "min_lumpsum",
    "exit load": "exit_load",
    "lock in": "lock_in_period",
    "lock-in": "lock_in_period",
    "turnover": "turnover",
    "risk": "riskometer",
    "riskometer": "riskometer",
    "category": "category",
}

_SECTION_STOP_RE = re.compile(
    r"^(about\s+|key parameters$|returns$|holdings$|taxation$|"
    r"investment objective\b|minimum investment\b|know more about\b|"
    r"fund manager$|how do i invest\b|what is\b|who is\b|what are\b)",
    re.IGNORECASE,
)

_NAV_VALUE_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?$", re.IGNORECASE)
_NAV_DATE_RE = re.compile(r"^nav\s+as\s+on\s+(.+)$", re.IGNORECASE)
_FUND_MANAGER_ROLE_RE = re.compile(r"^fund\s+manager\s+of\b", re.IGNORECASE)


@dataclass(frozen=True)
class SanitizedContent:
    """Cleaned text, extracted structured JSON payloads, and factual FAQ blocks."""

    clean_text: str
    next_data: Dict[str, Any]
    json_ld: List[Dict[str, Any]]
    key_values: Dict[str, str]
    faq_pairs: List[Dict[str, str]]
    about_fund: Optional[str] = None


def _looks_like_html(raw: str) -> bool:
    sample = raw[:2000].lower()
    return any(tag in sample for tag in ("<!doctype", "<html", "<head", "<body", "<div", "<script"))


def _extract_next_data(soup: BeautifulSoup) -> Dict[str, Any]:
    """Extract Next.js __NEXT_DATA__ JSON payload if present."""
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return {}
    try:
        data = json.loads(script.string)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _extract_json_ld(soup: BeautifulSoup) -> List[Dict[str, Any]]:
    """Extract schema.org JSON-LD blocks (e.g., FAQPage) if present."""
    results: List[Dict[str, Any]] = []
    for script in soup.find_all("script", type="application/ld+json"):
        if not script.string:
            continue
        try:
            parsed = json.loads(script.string)
            if isinstance(parsed, dict):
                results.append(parsed)
            elif isinstance(parsed, list):
                results.extend(item for item in parsed if isinstance(item, dict))
        except json.JSONDecodeError:
            continue
    return results


def _strip_performance_sections(soup: BeautifulSoup) -> None:
    """Remove DOM containers whose headings indicate returns or peer comparisons."""
    for heading in soup.find_all(["h1", "h2", "h3", "h4", "th"]):
        heading_text = heading.get_text(" ", strip=True)
        if PERFORMANCE_HEADING_PATTERN.search(heading_text):
            parent = heading.find_parent(["section", "article", "table", "div"])
            if isinstance(parent, Tag) and parent.name != "body":
                parent.decompose()
            else:
                heading.decompose()


def _extract_table_and_card_kvs(soup: BeautifulSoup) -> Dict[str, str]:
    """Extract clean label->value pairs from tables and definition lists."""
    kvs: Dict[str, str] = {}

    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        if len(cells) >= 2 and cells[0] and cells[1]:
            if not PERFORMANCE_HEADING_PATTERN.search(cells[0]):
                kvs[cells[0]] = cells[1]

    for dt in soup.find_all("dt"):
        dd = dt.find_next_sibling("dd")
        if dd:
            key = dt.get_text(" ", strip=True)
            val = dd.get_text(" ", strip=True)
            if key and val and not PERFORMANCE_HEADING_PATTERN.search(key):
                kvs[key] = val

    return kvs


def _filter_safe_sentences(text: str) -> str:
    """Keep only sentences that do not contain performance or return claims."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    safe = [s for s in sentences if not PERFORMANCE_LINE_PATTERN.search(s)]
    return " ".join(safe).strip()


def _extract_about_fund(soup: BeautifulSoup) -> Optional[str]:
    """Extract sanitized 'About the Fund' or 'Investment Objective' text if present."""
    for heading in soup.find_all(["h1", "h2", "h3", "h4"]):
        heading_text = heading.get_text(" ", strip=True)
        if not ABOUT_HEADING_PATTERN.search(heading_text):
            continue

        section = heading.find_parent(["section", "article", "div"])
        candidate_lines: List[str] = []
        if isinstance(section, Tag) and section.name != "body":
            for p in section.find_all(["p", "li"]):
                safe_txt = _filter_safe_sentences(p.get_text(" ", strip=True))
                if safe_txt:
                    candidate_lines.append(safe_txt)
        if not candidate_lines:
            sib = heading.find_next_sibling(["p", "div"])
            if isinstance(sib, Tag):
                safe_txt = _filter_safe_sentences(sib.get_text(" ", strip=True))
                if safe_txt:
                    candidate_lines.append(safe_txt)

        if candidate_lines:
            joined = " ".join(candidate_lines)
            return " ".join(joined.split())[:1500]
    return None


def _extract_faq_pairs_from_json_ld(json_ld_blocks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract factual Q&A pairs from FAQPage JSON-LD while filtering performance Q&As."""
    faqs: List[Dict[str, str]] = []
    for block in json_ld_blocks:
        if block.get("@type") != "FAQPage":
            continue
        for entity in block.get("mainEntity", []):
            if not isinstance(entity, dict):
                continue
            question = str(entity.get("name", "")).strip()
            answer_obj = entity.get("acceptedAnswer", {})
            answer = str(answer_obj.get("text", "") if isinstance(answer_obj, dict) else "").strip()
            if not question or not answer:
                continue
            if PERFORMANCE_HEADING_PATTERN.search(question) or PERFORMANCE_LINE_PATTERN.search(answer):
                continue
            faqs.append({"question": question, "answer": answer})
    return faqs


def _collect_section_text(lines: List[str], start_idx: int, max_lines: int = 12) -> str:
    """Collect lines after a heading until the next section heading."""
    collected: List[str] = []
    for line in lines[start_idx + 1 : start_idx + 1 + max_lines]:
        if _SECTION_STOP_RE.match(line):
            break
        safe = _filter_safe_sentences(line)
        if safe:
            collected.append(safe)
    return " ".join(collected).strip()


def _extract_indmoney_text_blocks(
    raw_lines: List[str],
) -> tuple[Dict[str, str], Optional[str], List[Dict[str, str]], List[str]]:
    """Parse INDMoney rendered line layout into structured fields, about text, FAQs, and safe lines."""
    kvs: Dict[str, str] = {}
    about_fund: Optional[str] = None
    faqs: List[Dict[str, str]] = []
    fund_managers: List[str] = []

    # 1. Breadcrumb category pattern: [Equity](...) | [AMC](...) | [Multi-Cap](...)
    for idx, line in enumerate(raw_lines):
        if line == "|" and idx >= 1 and idx + 1 < len(raw_lines):
            # Clean markdown links like [Multi-Cap](https://...)
            cleaned_tok = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw_lines[idx + 1]).strip()
            if cleaned_tok and "mutual fund" not in cleaned_tok.lower():
                kvs["category"] = cleaned_tok

    # 2. NAV + date block (require 'NAV as on' lookahead so Minimum SIP values aren't misread as NAV)
    for idx, line in enumerate(raw_lines):
        if _NAV_VALUE_RE.match(line):
            for lookahead in raw_lines[idx + 1 : idx + 4]:
                m = _NAV_DATE_RE.match(lookahead)
                if m:
                    kvs.setdefault("nav", f"{line} (as on {m.group(1).strip()})")
                    break
            if "nav" in kvs:
                break

    # 3. Line-by-line Overview labels, sections, and Fund Managers
    n = len(raw_lines)
    i = 0
    while i < n:
        line = raw_lines[i]
        lower = line.lower()

        if lower in _OVERVIEW_LABEL_MAP and i + 1 < n:
            next_val = raw_lines[i + 1]
            if next_val.lower() not in _OVERVIEW_LABEL_MAP and not _SECTION_STOP_RE.match(next_val):
                mapped_key = _OVERVIEW_LABEL_MAP[lower]
                if mapped_key == "min_lumpsum_sip" and "/" in next_val:
                    lumpsum_val, sip_val = [p.strip() for p in next_val.split("/", 1)]
                    if lumpsum_val and lumpsum_val not in {"-", "--", "N/A", "NA"}:
                        kvs.setdefault("min_lumpsum", lumpsum_val)
                    if sip_val and sip_val not in {"-", "--", "N/A", "NA"}:
                        kvs.setdefault("min_sip", sip_val)
                else:
                    kvs.setdefault(mapped_key, next_val)

        if lower.startswith("about ") and about_fund is None:
            section_txt = _collect_section_text(raw_lines, i)
            if section_txt:
                about_fund = section_txt[:1500]

        if lower.startswith("investment objective"):
            obj_txt = _collect_section_text(raw_lines, i)
            if obj_txt:
                kvs.setdefault("investment_objective", obj_txt[:1000])

        if lower == "holdings":
            hold_txt = _collect_section_text(raw_lines, i)
            if hold_txt:
                kvs.setdefault("holdings", hold_txt[:1200])

        if lower == "taxation":
            tax_txt = _collect_section_text(raw_lines, i)
            if tax_txt:
                kvs.setdefault("taxation", tax_txt[:1200])

        if _FUND_MANAGER_ROLE_RE.match(line) and i >= 1:
            mgr = raw_lines[i - 1].strip()
            if mgr and mgr not in fund_managers and mgr.lower() != "fund manager":
                fund_managers.append(mgr)

        # Visible FAQ Q&A extraction (skipping return & app-download marketing FAQs)
        if line.endswith("?") and len(line) > 10:
            answer_lines: List[str] = []
            j = i + 1
            while j < n and not raw_lines[j].endswith("?") and len(answer_lines) < 6:
                if _SECTION_STOP_RE.match(raw_lines[j]):
                    break
                answer_lines.append(raw_lines[j])
                j += 1
            ans_text = " ".join(answer_lines).strip()
            if (
                ans_text
                and not PERFORMANCE_HEADING_PATTERN.search(line)
                and not PERFORMANCE_LINE_PATTERN.search(ans_text)
                and "download the indmoney app" not in ans_text.lower()
                and not lower.startswith("how do i invest")
            ):
                faqs.append({"question": line, "answer": ans_text})

        i += 1

    if fund_managers:
        kvs.setdefault("fund_manager", ", ".join(fund_managers))

    # 4. Strip "Returns" section lines and any return/performance lines from clean_lines
    safe_lines: List[str] = []
    skip_returns_section = False
    for line in raw_lines:
        lower = line.lower()
        if lower == "returns":
            skip_returns_section = True
            continue
        if skip_returns_section and _SECTION_STOP_RE.match(line):
            skip_returns_section = False
        if skip_returns_section:
            continue
        if lower.startswith("what is the return"):
            skip_returns_section = True
            continue
        if PERFORMANCE_LINE_PATTERN.search(line):
            continue
        safe_lines.append(line)

    return kvs, about_fund, faqs, safe_lines


def sanitize_html(html: str) -> SanitizedContent:
    """Parse raw HTML or rendered text, extract structured data, and strip performance claims."""
    next_data: Dict[str, Any] = {}
    json_ld: List[Dict[str, Any]] = []
    key_values: Dict[str, str] = {}
    faq_pairs: List[Dict[str, str]] = []
    about_fund: Optional[str] = None

    if _looks_like_html(html):
        soup = BeautifulSoup(html, "html.parser")
        next_data = _extract_next_data(soup)
        json_ld = _extract_json_ld(soup)
        faq_pairs = _extract_faq_pairs_from_json_ld(json_ld)

        for tag_name in NOISE_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        _strip_performance_sections(soup)
        key_values = _extract_table_and_card_kvs(soup)
        about_fund = _extract_about_fund(soup)
        raw_lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
    else:
        raw_lines = [line.strip() for line in html.splitlines() if line.strip()]

    text_kvs, text_about, text_faqs, safe_lines = _extract_indmoney_text_blocks(raw_lines)

    existing_lower = {k.strip().lower() for k in key_values}
    for k, v in text_kvs.items():
        if k.strip().lower() not in existing_lower:
            key_values[k] = v
            existing_lower.add(k.strip().lower())
    if not about_fund and text_about:
        about_fund = text_about
    existing_qs = {f["question"].lower() for f in faq_pairs}
    for faq in text_faqs:
        if faq["question"].lower() not in existing_qs:
            faq_pairs.append(faq)
            existing_qs.add(faq["question"].lower())

    return SanitizedContent(
        clean_text="\n".join(safe_lines),
        next_data=next_data,
        json_ld=json_ld,
        key_values=key_values,
        faq_pairs=faq_pairs,
        about_fund=about_fund,
    )
