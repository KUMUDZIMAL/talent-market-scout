from talent_scout.config import load_settings
from talent_scout.providers import load_fixture_postings, make_search_tool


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
