"""Exercise the LLM branches (tool fallback, Send fan-out, brief fallback) without a key."""

from talent_scout import nodes as nodes_module
from talent_scout.config import load_settings
from talent_scout.runner import run_agent
from talent_scout.schemas import BatchAnalysis, Insight


def test_llm_enabled_path_uses_batches_and_falls_back_gracefully(monkeypatch):
    def fake_get_chat_model(*args, **kwargs):
        raise RuntimeError("offline test: no model")

    def fake_invoke_structured(settings, schema, messages, *, allow_fallback=True):
        if schema is BatchAnalysis:
            return (
                BatchAnalysis(
                    insights=[
                        Insight(
                            dimension="Skills",
                            text="Backend roles consistently pair Python with cloud tooling.",
                            confidence="Low",
                            evidence_count=40,
                        )
                    ],
                    observations=[],
                ),
                [],
            )
        return None, ["structured output unavailable in this test"]

    monkeypatch.setattr(nodes_module, "get_chat_model", fake_get_chat_model)
    monkeypatch.setattr(nodes_module, "invoke_structured", fake_invoke_structured)

    settings = load_settings(
        jobs_provider="fixture",
        llm_provider="openai",
        llm_base_url="http://localhost:1/v1",
        batch_size=10,
    )
    assert settings.llm_enabled

    state = run_agent(settings, "Data Analyst", "Bangalore", answers={})
    brief = state["brief"]

    assert brief.evidence_postings >= 10
    assert brief.run_notes.llm_used is True
    assert any(
        insight.text.startswith("Backend roles consistently pair")
        for insight in brief.insights
    )
    assert all(
        insight.evidence_count <= brief.evidence_postings for insight in brief.insights
    )
    assert any(
        "Model-driven tool calling failed" in warning
        for warning in brief.run_notes.warnings
    )
