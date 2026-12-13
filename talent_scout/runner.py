"""Run the agent, handle its pauses and persist the deliverables."""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .analysis import render_markdown
from .config import Settings, load_settings
from .graph import build_graph
from .schemas import HiringRequest, MarketBrief


def initial_state(
    role: str, location: str, details: str | None = None, user_id: str = "cli"
) -> dict:
    return {
        "request": HiringRequest(role=role, location=location, details=details),
        "user_id": user_id,
        "postings": [],
        "relevant_postings": [],
        "raw_fetched": 0,
        "attempts": [],
        "insights": [],
        "llm_insights": [],
        "assumptions": [],
        "warnings": [],
        "errors": [],
        "search_attempts": 0,
        "broadened": False,
        "fallback_used": False,
        "llm_used": False,
    }


def _answers_for(
    payload: dict, answers: dict[str, str] | Sequence[str] | None
) -> list[str]:
    questions = payload.get("questions", [])
    if answers is None:
        replies: list[str] = []
        print("\nThe agent needs a little more detail:")
        for question in questions:
            prompt = f"  {question.get('question', 'Your answer')}\n  > "
            reply = input(prompt).strip()
            replies.append(reply)
            print()
        return replies

    if isinstance(answers, dict):
        return [
            str(answers.get(question.get("field", ""), "")).strip()
            for question in questions
        ]
    return [str(value).strip() for value in answers]


def _resume_value(
    payload: dict, answers: dict[str, str] | Sequence[str] | None, auto_approve: bool
) -> Any:
    kind = payload.get("type")
    if kind == "clarify":
        return _answers_for(payload, answers)
    if kind == "plan_approval":
        if auto_approve:
            return {"approved": True}
        if isinstance(answers, dict) and "plan" in answers:
            return {"plan": answers["plan"]}
        plan = payload.get("plan", {})
        print("\nProposed search plan:")
        print(json.dumps(plan, indent=2))
        choice = input("Approve this search plan? [Y/n] ").strip().lower()
        return {"approved": choice not in {"n", "no"}}
    return {}


def run_agent(
    settings: Settings,
    role: str,
    location: str,
    details: str | None = None,
    answers: dict[str, str] | Sequence[str] | None = None,
    user_id: str = "cli",
    auto_approve: bool = True,
    thread_id: str | None = None,
) -> dict:
    """Run until the brief is written, resuming every interrupt on the same thread."""

    app = build_graph(settings)
    thread_id = thread_id or f"run-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}
    state = app.invoke(initial_state(role, location, details, user_id), config)

    while state.get("__interrupt__"):
        payload = state["__interrupt__"][0].value
        resume_value = _resume_value(payload, answers, auto_approve)
        state = app.invoke(Command(resume=resume_value), config)

    return state


def write_outputs(state: dict, out_dir: str | Path) -> dict[str, Path]:
    brief: MarketBrief = state["brief"]
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    brief_json = target / "brief.json"
    brief_md = target / "brief.md"
    meta_json = target / "run_meta.json"

    brief_json.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    brief_md.write_text(render_markdown(brief), encoding="utf-8")

    meta = {
        "role": brief.role,
        "location": brief.location,
        "generated_at": brief.generated_at,
        "provider": brief.run_notes.provider,
        "llm_used": brief.run_notes.llm_used,
        "engineering_notes": brief.run_notes.model_dump(),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {"json": brief_json, "markdown": brief_md, "meta": meta_json}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("role", nargs="?", help="Role to research, e.g. 'Data Analyst'")
    parser.add_argument("location", nargs="?", help="Location, e.g. 'Bangalore'")
    parser.add_argument(
        "--role", dest="role_opt", help="Role (alternative to the positional argument)"
    )
    parser.add_argument(
        "--location",
        dest="location_opt",
        help="Location (alternative to the positional argument)",
    )
    parser.add_argument(
        "--details", help="Optional details: seniority, remote policy, must-have skills"
    )
    parser.add_argument(
        "--answers",
        help="Pre-supplied answers to clarifying questions, in order, separated by '|'. "
        'Use --answers "Software Engineer|Austin, Texas" for a scripted run.',
    )
    parser.add_argument(
        "--provider", choices=["fixture", "adzuna"], help="Override JOBS_PROVIDER"
    )
    parser.add_argument(
        "--currency", help="Override the reporting currency, e.g. USD or INR"
    )
    parser.add_argument(
        "--user-id", default="cli", help="Key for long-term preference memory"
    )
    parser.add_argument(
        "--thread-id", help="Checkpoint thread id (useful for debugging a paused run)"
    )
    parser.add_argument(
        "--out", default="runs/latest", help="Directory for brief.json and brief.md"
    )
    parser.add_argument(
        "--plan-approval",
        action="store_true",
        help="Pause for approval of the search plan",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    role = args.role_opt or args.role
    location = args.location_opt or args.location
    if not role or not location:
        parser.error(
            'Provide a role and a location, e.g. python -m talent_scout "Data Analyst" "Bangalore"'
        )

    settings = load_settings()
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["jobs_provider"] = args.provider
    if args.currency:
        overrides["report_currency"] = args.currency.upper()
    if args.plan_approval:
        overrides["enable_plan_approval"] = True
    if overrides:
        settings = settings.with_overrides(**overrides)

    answers: dict[str, str] | list[str] | None = None
    if args.answers:
        answers = [part.strip() for part in args.answers.split("|")]

    state = run_agent(
        settings,
        role=role,
        location=location,
        details=args.details,
        answers=answers,
        user_id=args.user_id,
        auto_approve=args.answers is not None,
        thread_id=args.thread_id,
    )
    paths = write_outputs(state, args.out)

    print(render_markdown(state["brief"]))
    print(f"\nSaved: {paths['json']}")
    print(f"Saved: {paths['markdown']}")
    return 0
