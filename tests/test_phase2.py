"""Unit and integration tests for Phase 2 chunking, indexing, resolution, and retrieval."""

from pathlib import Path
from typing import List

from config.settings import load_sources_registry
from ingestion.parser import GeneralFAQRecord, SchemeFactRecord, write_processed_outputs
from phase2.chunker import build_all_chunks
from phase2.resolver import SchemeEntityResolver
from phase2.retriever import HybridRetriever
from phase2.run import ensure_phase2_index, load_phase1_records
from phase2.store import ExactSchemeStore, LocalVectorStore


def _build_fixture_records() -> tuple[List[SchemeFactRecord], List[GeneralFAQRecord]]:
    registry = load_sources_registry()
    schemes: List[SchemeFactRecord] = []
    for idx, cfg in enumerate(registry.schemes, start=1):
        schemes.append(
            SchemeFactRecord(
                scheme_id=cfg.scheme_id,
                scheme_name=cfg.scheme_name,
                amc_name=cfg.amc_name,
                aliases=cfg.aliases,
                category="Equity Mutual Fund",
                aum=f"Rs. {10000 + idx * 500} Cr",
                nav=f"Rs. {100 + idx}.25",
                fund_manager=f"Manager {idx}",
                about_fund=f"{cfg.scheme_name} is an open-ended equity mutual fund scheme.",
                expense_ratio=f"0.{50 + idx}%",
                exit_load="1% if redeemed within 1 year",
                min_sip=f"Rs. {100 * idx}",
                min_lumpsum="Rs. 5000",
                lock_in_period="Nil (Open-ended non-ELSS scheme)",
                riskometer="Very High",
                benchmark=f"Benchmark Index {idx} TRI",
                faqs=[
                    {
                        "question": f"What is the exit load of {cfg.scheme_name}?",
                        "answer": "Exit load is 1% if redeemed within 1 year.",
                    }
                ],
                source_url=cfg.url,
                scraped_at="2026-12-09",
                content_sha256=f"sha256_dummy_{idx}",
            )
        )

    general = [
        GeneralFAQRecord(
            doc_id="elss-lock-in-rules",
            topic="elss_lock_in",
            title="ELSS Mutual Fund Lock-in Period",
            summary_text="ELSS mutual funds have a mandatory statutory lock-in period of 3 years from the date of allotment.",
            faq_pairs=[
                {
                    "question": "What is the ELSS lock-in period?",
                    "answer": "ELSS schemes have a lock-in period of 3 years for each SIP installment or lumpsum investment.",
                }
            ],
            source_url="https://www.amfiindia.com/investor-corner/knowledge-center/elss.html",
            scraped_at="2026-12-09",
            content_sha256="sha256_elss",
        ),
        GeneralFAQRecord(
            doc_id="capital-gains-statement-download",
            topic="capital_gains_statement",
            title="How to Download Capital-Gains Statement",
            summary_text="You can download your Consolidated Account Statement and capital-gains statement from CAMS or KFintech using your registered statement portal.",
            faq_pairs=[],
            source_url="https://www.camsonline.com/Investors/Statements/Consolidated-Account-Statement",
            scraped_at="2026-12-09",
            content_sha256="sha256_cas",
        ),
    ]
    return schemes, general


def test_entity_resolver_all_10_schemes_and_disambiguation() -> None:
    resolver = SchemeEntityResolver()

    cases = [
        ("What is the expense ratio of ICICI Large Cap?", "icici-prudential-large-cap-fund-direct-plan-growth"),
        ("Exit load of HDFC Small Cap Fund?", "hdfc-small-cap-fund-direct-growth-option"),
        ("Minimum SIP for Nippon Small Cap?", "nippon-india-small-cap-fund-direct-plan-growth-plan"),
        ("Benchmark of PPFAS Flexi Cap?", "parag-parikh-flexi-cap-fund-direct-growth"),
        ("Expense ratio of Nippon Multi Cap?", "nippon-india-multi-cap-fund-direct-plan-growth"),
        ("Riskometer of SBI Contra?", "sbi-contra-fund-direct-growth"),
        ("Minimum SIP of Kotak Large Mid Cap?", "kotak-large-mid-cap-fund-direct-growth"),
        ("Exit load of Bandhan Large Mid Cap?", "bandhan-large-mid-cap-fund-direct-plan-growth"),
        ("Benchmark of Axis Large Mid Cap?", "axis-large-mid-cap-fund-direct-growth"),
        ("Expense ratio of Axis Multicap?", "axis-multicap-fund-direct-growth"),
    ]
    for query, expected_id in cases:
        match = resolver.resolve_best(query)
        assert match is not None, f"Expected match for: {query}"
        assert match.scheme_id == expected_id, f"Mismatch for '{query}': got {match.scheme_id}"

    # General queries must not falsely bind to a specific fund
    assert resolver.resolve_best("What is the ELSS lock-in period?") is None
    assert resolver.resolve_best("How to download capital-gains statement?") is None


def test_phase2_chunking_persistence_and_hybrid_retrieval(tmp_path: Path) -> None:
    schemes, general = _build_fixture_records()
    chunks = build_all_chunks(schemes, general)
    assert len(chunks) > 80

    db_path = tmp_path / "index.db"
    vec_dir = tmp_path / "vector_db"

    exact_store = ExactSchemeStore(db_path=db_path)
    exact_store.replace_all(schemes, chunks)

    vector_store = LocalVectorStore(vector_dir=vec_dir)
    vector_store.build_and_persist(chunks)

    # Reload from disk to verify persistence
    reloaded_exact = ExactSchemeStore(db_path=db_path)
    reloaded_vec = LocalVectorStore(vector_dir=vec_dir)
    retriever = HybridRetriever(exact_store=reloaded_exact, vector_store=reloaded_vec)

    # 1. Scheme-specific query should isolate strictly to Nippon Small Cap (not Nippon Multi Cap)
    ev1 = retriever.retrieve("What is the expense ratio of Nippon Small Cap?")
    assert ev1.detected_topic == "expense_ratio"
    assert ev1.matched_schemes[0].scheme_id == "nippon-india-small-cap-fund-direct-plan-growth-plan"
    assert ev1.primary_source_url == "https://www.indmoney.com/mutual-funds/nippon-india-small-cap-fund-direct-plan-growth-plan"
    assert ev1.last_updated == "2026-12-09"
    assert all(c.scheme_id == "nippon-india-small-cap-fund-direct-plan-growth-plan" for c in ev1.chunks)
    assert any("0.53%" in c.text for c in ev1.chunks)

    # 2. General procedural query should hit official general FAQ source
    ev2 = retriever.retrieve("How do I download my capital-gains statement?")
    assert ev2.detected_topic == "capital_gains_statement"
    assert not ev2.matched_schemes
    assert ev2.primary_source_url == "https://www.camsonline.com/Investors/Statements/Consolidated-Account-Statement"
    # 3. New fields: AUM, NAV, fund_manager, about_fund topic resolution
    ev_aum = retriever.retrieve("What is the AUM of HDFC Small Cap?")
    assert ev_aum.detected_topic == "aum"
    assert ev_aum.matched_schemes[0].scheme_id == "hdfc-small-cap-fund-direct-growth-option"
    assert any("11000 Cr" in c.text for c in ev_aum.chunks)

    ev_nav = retriever.retrieve("What is the NAV of SBI Contra?")
    assert ev_nav.detected_topic == "nav"
    assert ev_nav.matched_schemes[0].scheme_id == "sbi-contra-fund-direct-growth"
    assert any("106.25" in c.text for c in ev_nav.chunks)

    ev_mgr = retriever.retrieve("Who is the fund manager of PPFAS Flexi Cap?")
    assert ev_mgr.detected_topic == "fund_manager"
    assert ev_mgr.matched_schemes[0].scheme_id == "parag-parikh-flexi-cap-fund-direct-growth"
    assert any("Manager 4" in c.text for c in ev_mgr.chunks)

    ev_about = retriever.retrieve("Tell me about the fund ICICI Large Cap")
    assert ev_about.detected_topic == "about_fund"
    assert ev_about.matched_schemes[0].scheme_id == "icici-prudential-large-cap-fund-direct-plan-growth"
    assert any("open-ended equity mutual fund scheme" in c.text for c in ev_about.chunks)


def test_phase2_loads_per_scheme_json_files(tmp_path: Path) -> None:
    schemes, general = _build_fixture_records()
    write_processed_outputs(schemes, general, output_dir=tmp_path)
    # Remove combined schemes.json to prove Phase 2 loads per-scheme JSON files directly
    (tmp_path / "schemes.json").unlink()

    loaded_schemes, loaded_general = load_phase1_records(processed_dir=tmp_path)
    assert len(loaded_schemes) == 10
    assert len(loaded_general) == 2


def test_ensure_phase2_index_auto_bootstraps_empty_store(tmp_path: Path) -> None:
    empty_exact = ExactSchemeStore(db_path=tmp_path / "empty.db")
    empty_vec = LocalVectorStore(vector_dir=tmp_path / "empty_vec")
    assert len(empty_exact.list_schemes()) == 0

    exact, vec = ensure_phase2_index(exact_store=empty_exact, vector_store=empty_vec)
    assert len(exact.list_schemes()) == 10
    assert len(vec._chunks) > 200


def test_multi_scheme_amc_resolution_and_balanced_retrieval() -> None:
    resolver = SchemeEntityResolver()

    # Generic AMC queries must return BOTH funds for Axis and Nippon
    axis_matches = resolver.resolve_active("What is the NAV of Axis fund?")
    assert [m.scheme_id for m in axis_matches] == [
        "axis-large-mid-cap-fund-direct-growth",
        "axis-multicap-fund-direct-growth",
    ]

    nippon_matches = resolver.resolve_active("expense ratio of Nippon India mutual fund")
    assert [m.scheme_id for m in nippon_matches] == [
        "nippon-india-small-cap-fund-direct-plan-growth-plan",
        "nippon-india-multi-cap-fund-direct-plan-growth",
    ]

    # Specific single-fund queries must isolate strictly to 1 scheme
    only_multicap = resolver.resolve_active("What is the NAV of Axis Multicap?")
    assert [m.scheme_id for m in only_multicap] == ["axis-multicap-fund-direct-growth"]

    only_large_mid = resolver.resolve_active("What is the NAV of Axis Large & Mid Cap?")
    assert [m.scheme_id for m in only_large_mid] == ["axis-large-mid-cap-fund-direct-growth"]

    # Unindexed sub-categories of an indexed AMC must not match sibling funds
    assert resolver.resolve_active("What is the NAV of Axis Small Cap?") == []
    assert resolver.resolve_active("What is the NAV of Axis Liquid Fund?") == []

    # Balanced retrieval brings exact NAV chunks for BOTH Axis funds
    retriever = HybridRetriever()
    ev = retriever.retrieve("nav of Axis fund")
    assert len(ev.scheme_records) == 2
    chunk_scheme_ids = {c.scheme_id for c in ev.chunks[:2]}
    assert chunk_scheme_ids == {
        "axis-large-mid-cap-fund-direct-growth",
        "axis-multicap-fund-direct-growth",
    }
