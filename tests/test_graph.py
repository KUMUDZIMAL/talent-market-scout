from pathlib import Path

from talent_scout import nodes as nodes_module
from talent_scout.config import load_settings
from talent_scout.nodes import ScoutNodes
from talent_scout.runner import run_agent, write_outputs
from talent_scout.schemas import SearchPlan


def settings(**overrides):
    base = {"jobs_provider": "fixture", "llm_provider": "none"}
    base.update(overrides)
    return load_settings(**base)


def test_clear_request_skips_the_pause_and_writes_a_brief(tmp_path: Path):
    state = run_agent(settings(), "Data Analyst", "Bangalore", answers={})
    brief = state["brief"]

    assert brief.run_notes.questions_asked == []
    assert brief.evidence_postings >= 10
    assert brief.hiring_outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.recommendations.currency == "INR"
    assert brief.recommendations.top_skills
    assert any(insight.dimension == "Compensation" for insight in brief.insights)
    assert brief.run_notes.provider == "fixture"

    paths = write_outputs(state, tmp_path)
    assert (
        paths["json"].exists() and paths["markdown"].exists() and paths["meta"].exists()
    )
    assert '"hiring_outlook"' in paths["json"].read_text(encoding="utf-8")


def test_ambiguous_request_pauses_and_broadens_then_resumes():
    answer = {"role": "Software Engineer (backend)", "location": "Austin, Texas"}
    state = run_agent(settings(), "Engineer", "Texas", answers=answer)
    brief = state["brief"]

    assert brief.role == "Software Engineer (backend)"
    assert brief.location == "Austin, Texas"
    assert len(brief.run_notes.questions_asked) == 2
    assert brief.run_notes.answers == ["Software Engineer (backend)", "Austin, Texas"]
    assert brief.run_notes.broadening_used is True
    assert len(brief.run_notes.searches) == 2
    assert brief.evidence_postings > 10
    assert brief.recommendations.currency == "USD"


def test_plan_approval_pause_is_recorded():
    state = run_agent(
        settings(enable_plan_approval=True),
        "Data Analyst",
        "Bangalore",
        answers={},
        auto_approve=True,
    )
    brief = state["brief"]
    assert brief.run_notes.questions_asked[-1].startswith("Approve or edit")
    assert brief.run_notes.answers[-1] == "approved as proposed"


def test_answers_can_be_a_positional_list():
    state = run_agent(
        settings(),
        "Engineer",
        "Texas",
        answers=["Software Engineer", "Dallas, Texas"],
    )
    assert state["brief"].location == "Dallas, Texas"


def test_plan_edit_recomputes_country(monkeypatch):
    plan = SearchPlan(
        title_variants=["data analyst", "business analyst"],
        location="Mumbai",
        country="in",
        days_old=30,
        target_postings=40,
        rationale="Initial plan.",
    )
    edited = {
        "title_variants": ["business analyst", "bi analyst"],
        "location": "London, UK",
        "days_old": 45,
        "target_postings": 60,
        "rationale": "Narrowed to the UK market.",
    }
    monkeypatch.setattr(nodes_module, "interrupt", lambda payload: {"plan": edited})

    result = ScoutNodes(settings()).approve_plan({"plan": plan})

    assert result["plan"].country == "gb"
    assert result["plan"].location == "London, UK"
    assert result["plan"].days_old == 45
    assert result["plan"].target_postings == 60
    assert result["plan_decision"] == "edited by the user"
    assert result["assumptions"]


def test_plan_approval_without_changes_is_not_marked_as_edited(monkeypatch):
    plan = SearchPlan(
        title_variants=["data analyst"],
        location="Mumbai",
        country="in",
        days_old=30,
        target_postings=40,
        rationale="Initial plan.",
    )
    monkeypatch.setattr(
        nodes_module, "interrupt", lambda payload: {"plan": plan.model_dump()}
    )

    result = ScoutNodes(settings()).approve_plan({"plan": plan})

    assert result["plan_decision"] == "approved as proposed"
    assert result["assumptions"] == []
