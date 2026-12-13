from unittest.mock import Mock, patch

import requests

from talent_scout.config import load_settings
from talent_scout.providers import (
    fetch_adzuna,
    load_fixture_postings,
    make_search_tool,
    normalize_raw,
)
from talent_scout.schemas import SearchPlan


def test_fixture_filters_broadened_records():
    settings = load_settings(jobs_provider="fixture", llm_provider="none")
    base, _ = load_fixture_postings(settings, "software engineer", attempt=0)
    broadened, _ = load_fixture_postings(settings, "software engineer", attempt=1)
    assert len(base) > 0
    assert len(broadened) > len(base)


def test_search_tool_returns_serialisable_payload():
    settings = load_settings(jobs_provider="fixture", llm_provider="none")
    tool = make_search_tool(settings, attempt=1)
    result = tool.invoke(
        {
            "query": "data analyst",
            "location": "Bangalore",
            "country": "in",
            "days_old": 30,
            "max_results": 20,
        }
    )
    assert result["provider"] == "fixture"
    assert result["postings"]
    assert any("synthetic" in warning.lower() for warning in result["warnings"])


def test_normalize_raw_reads_adzuna_top_level_salary():
    raw = {
        "id": "1",
        "title": "Data Analyst",
        "company": {"display_name": "Example"},
        "location": {"display_name": "Austin, Texas"},
        "created": "2026-12-01T00:00:00Z",
        "salary_min": 100000,
        "salary_max": 120000,
        "salary_is_predicted": 1,
    }
    posting = normalize_raw(raw, "adzuna", "USD")

    assert posting.salary_min == 100000
    assert posting.salary_max == 120000
    assert posting.salary_currency == "USD"
    assert posting.salary_period == "year"
    assert posting.salary_is_predicted is True


def adzuna_settings():
    return load_settings(
        jobs_provider="adzuna",
        llm_provider="none",
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
    )


def adzuna_plan():
    return SearchPlan(
        title_variants=["data analyst"],
        location="Bangalore",
        country="in",
        days_old=30,
        target_postings=20,
    )


def test_adzuna_retries_rate_limits():
    rate_limited = Mock(status_code=429)
    ok = Mock(status_code=200)
    ok.raise_for_status = Mock()
    ok.json = Mock(return_value={"results": [{"id": "1", "title": "Data Analyst"}]})

    with (
        patch("talent_scout.providers.time.sleep", lambda *_: None),
        patch(
            "talent_scout.providers.requests.get",
            side_effect=[rate_limited, ok],
        ),
    ):
        records, warnings = fetch_adzuna(adzuna_settings(), adzuna_plan())

    assert len(records) == 1
    assert any("429" in warning for warning in warnings)


def test_adzuna_timeouts_degrade_with_warnings():
    with (
        patch("talent_scout.providers.time.sleep", lambda *_: None),
        patch(
            "talent_scout.providers.requests.get",
            side_effect=requests.Timeout("timed out"),
        ),
    ):
        records, warnings = fetch_adzuna(adzuna_settings(), adzuna_plan())

    assert records == []
    assert any("timed out" in warning for warning in warnings)


def test_adzuna_invalid_json_does_not_crash():
    bad = Mock(status_code=200)
    bad.raise_for_status = Mock()
    bad.json = Mock(side_effect=ValueError("invalid json"))

    with (
        patch("talent_scout.providers.time.sleep", lambda *_: None),
        patch("talent_scout.providers.requests.get", return_value=bad),
    ):
        records, warnings = fetch_adzuna(adzuna_settings(), adzuna_plan())

    assert records == []
    assert any("invalid JSON" in warning for warning in warnings)
