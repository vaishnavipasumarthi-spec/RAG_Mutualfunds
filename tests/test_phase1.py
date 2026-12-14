"""Unit and integration tests for Phase 1 ingestion pipeline."""

import json
from pathlib import Path

import httpx
import pytest

from config.settings import load_sources_registry
from ingestion.fetcher import (
    AntiBotChallengeError,
    DisallowedDomainError,
    fetch_url,
    load_local_snapshot,
    validate_allowlisted_url,
)
from ingestion.parser import (
    assert_no_performance_claims,
    parse_scheme_document,
    write_processed_outputs,
)
from ingestion.sanitizer import sanitize_html


SAMPLE_SCHEME_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>ICICI Prudential Large Cap Fund Direct Plan Growth</title>
  <script id="__NEXT_DATA__" type="application/json">
  {
    "props": {
      "pageProps": {
        "fund": {
          "category": "Large Cap Equity",
          "aum": "Rs. 64,250 Cr",
          "nav": "Rs. 118.45 (as on 08 Dec 2026)",
          "fund_managers": [
            {"name": "Anish Tawakley"},
            {"name": "Vaibhav Dusad"}
          ],
          "expense_ratio": "0.86%",
          "exit_load": "1% if redeemed within 1 year",
          "sip_min_investment": "Rs. 100",
          "lumpsum_min_investment": "Rs. 100",
          "risk_grade": "Very High",
          "benchmark_name": "Nifty 100 TRI"
        }
      }
    }
  }
  </script>
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    "mainEntity": [
      {
        "@type": "Question",
        "name": "What is the expense ratio?",
        "acceptedAnswer": {"@type": "Answer", "text": "The expense ratio is 0.86%."}
      },
      {
        "@type": "Question",
        "name": "What is the 5 year return of this fund?",
        "acceptedAnswer": {"@type": "Answer", "text": "5Y return is 18.4% CAGR."}
      }
    ]
  }
  </script>
</head>
<body>
  <nav>Menu Home Login</nav>
  <section>
    <h2>Returns &amp; Performance</h2>
    <p>3Y Return: 15.2% CAGR</p>
  </section>
  <section>
    <h2>About the Fund</h2>
    <p>An open-ended equity scheme predominantly investing in large cap stocks. It outperformed peers with 18% CAGR.</p>
  </section>
  <section>
    <h2>Fund Details</h2>
    <table>
      <tr><th>AUM</th><td>Rs. 64,250 Cr</td></tr>
      <tr><th>NAV</th><td>Rs. 118.45 (as on 08 Dec 2026)</td></tr>
      <tr><th>Fund Manager</th><td>Anish Tawakley, Vaibhav Dusad</td></tr>
      <tr><th>Expense Ratio</th><td>0.86%</td></tr>
      <tr><th>Exit Load</th><td>1% if redeemed within 1 year</td></tr>
      <tr><th>Minimum SIP</th><td>Rs. 100</td></tr>
      <tr><th>Riskometer</th><td>Very High</td></tr>
      <tr><th>Benchmark</th><td>Nifty 100 TRI</td></tr>
    </table>
  </section>
  <footer>Copyright INDMoney</footer>
</body>
</html>
"""


def test_sources_registry_has_all_10_schemes() -> None:
    registry = load_sources_registry()
    assert len(registry.schemes) == 10
    for scheme in registry.schemes:
        validate_allowlisted_url(scheme.url, registry.allowed_domains)


def test_disallowed_domain_raises_error() -> None:
    registry = load_sources_registry()
    with pytest.raises(DisallowedDomainError):
        validate_allowlisted_url(
            "https://random-finance-blog.example.com/best-funds",
            registry.allowed_domains,
        )


def test_cloudflare_challenge_detected() -> None:
    cloudflare_html = (
        "<!DOCTYPE html><html><head><title>Just a moment...</title>"
        "<script src='https://challenges.cloudflare.com/turnstile.js'></script></head></html>"
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code=403, text=cloudflare_html)
    )
    client = httpx.Client(transport=transport)
    with pytest.raises(AntiBotChallengeError):
        fetch_url(
            "icici-prudential-large-cap-fund-direct-plan-growth",
            "https://www.indmoney.com/mutual-funds/icici-prudential-large-cap-fund-direct-plan-growth",
            ["www.indmoney.com"],
            client=client,
        )


def test_sanitizer_strips_returns_and_extracts_facts(tmp_path: Path) -> None:
    registry = load_sources_registry()
    scheme_cfg = registry.schemes[0]
    snapshot = tmp_path / f"{scheme_cfg.scheme_id}.html"
    snapshot.write_text(SAMPLE_SCHEME_HTML, encoding="utf-8")

    fetched = load_local_snapshot(
        scheme_cfg.scheme_id,
        scheme_cfg.url,
        registry.allowed_domains,
        raw_dir=tmp_path,
    )
    assert fetched is not None

    sanitized = sanitize_html(fetched.html)
    assert "15.2%" not in sanitized.clean_text
    assert "CAGR" not in sanitized.clean_text
    assert len(sanitized.faq_pairs) == 1
    assert sanitized.faq_pairs[0]["question"] == "What is the expense ratio?"

    record = parse_scheme_document(scheme_cfg, fetched, sanitized)
    assert record.aum == "Rs. 64,250 Cr"
    assert record.nav == "Rs. 118.45 (as on 08 Dec 2026)"
    assert record.fund_manager == "Anish Tawakley, Vaibhav Dusad"
    assert record.about_fund == "An open-ended equity scheme predominantly investing in large cap stocks."
    assert record.expense_ratio == "0.86%"
    assert record.exit_load == "1% if redeemed within 1 year"
    assert record.min_sip == "Rs. 100"
    assert record.riskometer == "Very High"
    assert record.benchmark == "Nifty 100 TRI"
    assert record.source_url == scheme_cfg.url

    assert_no_performance_claims([record])
    schemes_path, general_path, schemes_dir = write_processed_outputs(
        [record], [], output_dir=tmp_path
    )
    saved = json.loads(schemes_path.read_text(encoding="utf-8"))
    assert len(saved) == 1
    assert saved[0]["scheme_id"] == scheme_cfg.scheme_id
    per_fund_file = schemes_dir / f"{scheme_cfg.scheme_id}.json"
    assert per_fund_file.exists()
    per_fund_data = json.loads(per_fund_file.read_text(encoding="utf-8"))
    assert per_fund_data["aum"] == "Rs. 64,250 Cr"
    assert per_fund_data["fund_manager"] == "Anish Tawakley, Vaibhav Dusad"
    assert general_path.exists()


def test_indmoney_rendered_text_layout_parsing(tmp_path: Path) -> None:
    registry = load_sources_registry()
    axis_cfg = next(s for s in registry.schemes if s.scheme_id == "axis-multicap-fund-direct-growth")
    sample_txt = Path("data/raw/axis-multicap-fund-direct-growth.txt").read_text(encoding="utf-8")
    (tmp_path / f"{axis_cfg.scheme_id}.txt").write_text(sample_txt, encoding="utf-8")

    fetched = load_local_snapshot(
        axis_cfg.scheme_id,
        axis_cfg.url,
        registry.allowed_domains,
        raw_dir=tmp_path,
    )
    assert fetched is not None

    sanitized = sanitize_html(fetched.html)
    assert "17.62%" not in sanitized.clean_text
    assert "19.03%" not in sanitized.clean_text
    assert all("return" not in faq["question"].lower() for faq in sanitized.faq_pairs)

    record = parse_scheme_document(axis_cfg, fetched, sanitized)
    assert record.nav == "₹22.41 (as on 07 Dec 2026)"
    assert record.expense_ratio == "0.92%"
    assert record.benchmark == "Nifty 500 Multicap 50:25:25 TR INR"
    assert record.aum == "₹12234 Cr"
    assert record.inception_date == "17 December, 2021"
    assert record.min_lumpsum == "₹100"
    assert record.min_sip == "₹100"
    assert record.lock_in_period == "No Lock-in"
    assert record.turnover == "51.03%"
    assert record.riskometer == "Very High Risk"
    assert record.fund_manager == "Shreyash Devalkar, Nitin Arora, Hitesh Das"
    assert "1% if redeemed in 0-12 Months" in (record.exit_load or "")
    assert record.holdings is not None and "ICICI Bank Ltd" in record.holdings
    assert record.taxation is not None and "12.5%" in record.taxation
    assert record.investment_objective is not None
    assert_no_performance_claims([record])
