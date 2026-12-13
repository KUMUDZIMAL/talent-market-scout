from pathlib import Path

from talent_scout.config import load_settings
from talent_scout.runner import run_agent, write_outputs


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
