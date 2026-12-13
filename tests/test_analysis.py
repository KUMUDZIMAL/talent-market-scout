from datetime import UTC, datetime

from talent_scout.analysis import (
    annualize_salary,
    build_search_plan,
    dedupe_postings,
    deterministic_insights,
    deterministic_recommendation,
    extract_skills,
    filter_relevant,
    heuristic_questions,
    hiring_outlook,
    parse_title_variants,
    percentile,
    salary_stats,
    title_variants,
)
from talent_scout.schemas import HiringRequest, JobPosting, MarketStats, SearchPlan


def posting(**overrides):
    data = {
        "id": overrides.pop("id", "1"),
        "title": "Data Analyst",
        "company": "Example Ltd",
        "location": "Bengaluru",
        "description": "SQL Python Tableau",
        "created": datetime(2026, 12, 1, tzinfo=UTC),
    }
    data.update(overrides)
    return JobPosting(**data)


def test_annualise_salary_periods():
    assert annualize_salary(50, "hour") == 50 * 2080
    assert annualize_salary(5000, "month") == 60000
    assert annualize_salary(100000, "year") == 100000
    assert annualize_salary(100, "unknown") is None


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.75) == 10


def test_salary_stats_annualises_skips_missing_and_predicted():
    postings = [
        posting(
            salary_min=100000,
            salary_max=120000,
            salary_currency="USD",
            salary_period="year",
        ),
        posting(
            id="2",
            salary_min=50,
            salary_max=60,
            salary_currency="USD",
            salary_period="hour",
        ),
        posting(id="3"),
        posting(
            id="4",
            salary_min=90000,
            salary_max=110000,
            salary_currency="USD",
            salary_period="year",
            salary_is_predicted=True,
        ),
    ]
    stats = salary_stats(postings, "USD")
    assert stats.basis == "disclosed"
    assert stats.disclosed_count == 2
    assert stats.disclosed_share == 0.5
    assert stats.predicted_count == 1
    assert stats.predicted_share == 0.25
    assert stats.median == (110000 + 114400) / 2


def test_currency_conversion_uses_static_rates():
    postings = [
        posting(
            salary_min=1000000,
            salary_max=1000000,
            salary_currency="INR",
            salary_period="year",
        )
    ]
    stats = salary_stats(postings, "USD")
    assert stats.basis == "disclosed"
    assert stats.disclosed_count == 1
    assert stats.median == 1000000 * 0.0118
    assert stats.converted_currencies == ["INR"]


def test_predicted_salary_is_a_labelled_low_confidence_fallback():
    postings = [
        posting(
            id=str(index),
            salary_min=90000,
            salary_max=110000,
            salary_currency="USD",
            salary_period="year",
            salary_is_predicted=True,
        )
        for index in range(3)
    ]
    stats = salary_stats(postings, "USD")

    assert stats.basis == "predicted"
    assert stats.disclosed_count == 0
    assert stats.disclosed_share == 0.0
    assert stats.predicted_count == 3
    assert stats.predicted_share == 1.0
    assert stats.median == 100000

    market = MarketStats(postings_analysed=3, compensation=stats)
    compensation = next(
        insight
        for insight in deterministic_insights(market, 8)
        if insight.dimension == "Compensation"
    )
    assert compensation.confidence == "Low"

    recommendation = deterministic_recommendation(
        market, HiringRequest(role="Data Analyst", location="Bangalore")
    )
    assert recommendation.salary_basis == "predicted"
    assert recommendation.salary_band_low == 100000
    assert recommendation.salary_band_high == 100000
    assert "predicted" in recommendation.note.lower()


def test_dedupe_prefers_richer_record_and_ignores_location_suffixes():
    thin = posting(id="a", salary_min=None, salary_max=None)
    rich = posting(
        id="b",
        location="Bengaluru, Karnataka",
        salary_min=900000,
        salary_max=1200000,
        salary_currency="INR",
        salary_period="year",
    )
    result = dedupe_postings([thin, rich])
    assert len(result) == 1
    assert result[0].id == "b"


def test_skill_aliases_count_once_per_posting():
    postings = [
        posting(
            description="Postgres and PostgreSQL and K8s and PowerBI and SQL SQL SQL"
        ),
        posting(id="2", description="PostgreSQL only"),
    ]
    stats = extract_skills(postings)
    counts = {item.skill: item.postings for item in stats.top_skills}
    assert counts["PostgreSQL"] == 2
    assert counts["Kubernetes"] == 1
    assert counts["Power BI"] == 1
    assert counts["SQL"] == 1
    assert stats.postings_with_skills == 2


def test_ambiguity_heuristics():
    clear = heuristic_questions(
        HiringRequest(role="Data Analyst", location="Bangalore")
    )
    vague = heuristic_questions(HiringRequest(role="Engineer", location="Texas"))
    assert clear == []
    fields = {question.field for question in vague}
    assert fields == {"role", "location"}


def test_title_variants_and_plan():
    variants = title_variants("Data Analyst")
    assert "data analyst" in variants and "business analyst" in variants
    plan = build_search_plan(HiringRequest(role="Data Analyst", location="Bangalore"))
    assert plan.country == "in"
    assert plan.days_old == 30


def test_parse_title_variants_cleans_dedupes_and_limits():
    raw = " Data Analyst, business analyst\nDATA ANALYST; BI analyst, "
    assert parse_title_variants(raw) == [
        "Data Analyst",
        "business analyst",
        "BI analyst",
    ]
    assert parse_title_variants("a,b,c,d,e,f") == ["a", "b", "c", "d", "e"]


def test_relevance_rejects_unrelated_postings_and_uses_description():
    plan = SearchPlan(
        title_variants=["marine biologist"],
        location="Ladakh",
        country="in",
    )
    unrelated = posting(
        title="Registered Nurse", description="patient care and hospital shifts"
    )
    related = posting(
        id="2",
        title="Field Researcher",
        description="marine biologist field surveys",
    )

    assert filter_relevant([unrelated], plan) == []
    assert [item.id for item in filter_relevant([unrelated, related], plan)] == ["2"]


def test_recommendation_without_salary_has_no_band():
    stats = MarketStats(postings_analysed=5)
    recommendation = deterministic_recommendation(
        stats, HiringRequest(role="Data Analyst", location="Bangalore")
    )
    assert recommendation.salary_band_low is None
    assert recommendation.salary_band_high is None
    assert recommendation.salary_basis == "none"

    quality = next(
        insight
        for insight in deterministic_insights(stats, 8)
        if insight.dimension == "Data quality"
    )
    assert "no salary band is reported" in quality.text


def test_outlook_thresholds():
    thin = MarketStats(postings_analysed=3)
    assert hiring_outlook(thin)[0] == "Hard to fill"

    competitive = MarketStats(
        postings_analysed=30,
        demand={
            "postings": 30,
            "unique_employers": 12,
            "top3_employer_share": 0.2,
            "senior_share": 0.1,
        },
    )
    assert hiring_outlook(competitive)[0] == "Competitive"
