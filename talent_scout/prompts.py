"""Prompt templates, kept together so they can be reviewed as a whole."""

from __future__ import annotations

CLARIFY_SYSTEM = """You refine clarifying questions for a labour-market research agent.
You are given a hiring request and a short list of gaps found by deterministic checks.
Rewrite the questions so they are specific, answerable in one line, and never ask for
information the user already supplied. Return 1-3 questions. Do not add new gaps unless
the request is genuinely impossible to search without the answer."""

PLAN_SYSTEM = """You are planning a job-market search.
Given a hiring request, propose a search plan: up to 5 job-title variants, the location,
a date window in days, and a target number of postings (10-100).
Prefer concrete, common titles employers actually use. Keep the user's location unless it
is a broad region, in which case keep it as given and rely on the date window.
Also write one sentence explaining the plan."""

TOOL_SYSTEM = """You are fetching job postings for a market study.
Call the search_jobs tool once per useful job-title variant. Use the provided plan's
location, country and date window. Do not invent postings. If a call fails, try at most
one alternative title. Return no prose; only make tool calls."""

BATCH_SYSTEM = """You analyse a batch of real job postings for a talent market brief.
Only use evidence present in the postings. Do not invent numbers, employers or skills.
Write 1-3 short insights about demand, compensation, skills or competition. Each insight
must state how many postings in this batch support it. Use "High" confidence only when the
evidence is strong and consistent, "Medium" for partial evidence, and "Low" for thin or
mixed evidence. Put any caveats in observations."""

BRIEF_SYSTEM = """You write a concise talent market brief for a customer success manager.
Use only the grounded statistics and insights supplied. Never invent or recompute numbers:
quote the provided median, percentiles, counts and shares. The summary is 2-3 sentences.
Every insight needs a confidence tag and the number of postings behind it. Recommendations
must name a realistic title, a salary band that stays inside the observed range, and the
top skills to lead the job description with. Choose exactly one hiring outlook:
Favourable (plenty of talent relative to demand), Competitive (many employers chasing the
same profile) or Hard to fill (scarce talent or unusually high demand), with a one-line
reason grounded in the evidence. If compensation.basis is "predicted", explicitly label
the band as Adzuna-predicted and directional, never as disclosed pay. If it is "none",
do not invent a salary band."""


def clarify_human(request, questions) -> str:
    lines = [
        f"Role: {request.role}",
        f"Location: {request.location}",
        f"Details: {request.details or 'none'}",
        "",
        "Gaps found:",
    ]
    for question in questions:
        lines.append(
            f"- [{question.field}] {question.question} (because: {question.why})"
        )
    return "\n".join(lines)


def plan_human(request, questions_and_answers: str) -> str:
    return (
        f"Hiring request\n"
        f"Role: {request.role}\n"
        f"Location: {request.location}\n"
        f"Details: {request.details or 'none'}\n"
        f"Seniority: {request.seniority or 'unspecified'}\n"
        f"Work mode: {request.work_mode or 'unspecified'}\n"
        f"Preferred currency: {request.currency or 'unspecified'}\n\n"
        f"Clarifications so far:\n{questions_and_answers or 'none'}"
    )


def tool_human(plan) -> str:
    return (
        f"Search plan\n"
        f"Titles: {', '.join(plan.title_variants)}\n"
        f"Location: {plan.location}\n"
        f"Country: {plan.country}\n"
        f"Days old: {plan.days_old}\n"
        f"Target postings: {plan.target_postings}\n"
        f"Rationale: {plan.rationale}"
    )


def batch_human(batch, index: int, total: int) -> str:
    lines = [f"Batch {index + 1} of {total}."]
    for posting in batch:
        lines.append(
            f"- title: {posting.title}\n"
            f"  company: {posting.company}\n"
            f"  location: {posting.location}\n"
            f"  posted: {posting.created.date() if posting.created else 'unknown'}\n"
            f"  salary: {posting.display_salary()}\n"
            f"  description: {(posting.description or '')[:700]}"
        )
    return "\n".join(lines)


def brief_human(request, stats, insights, notes_text: str) -> str:
    stats_json = stats.model_dump_json(indent=2)
    insights_json = "[" + ",\n".join(item.model_dump_json() for item in insights) + "]"
    return (
        f"Hiring request: {request.role} in {request.location}\n"
        f"Details: {request.details or 'none'}\n\n"
        f"Grounded statistics:\n{stats_json}\n\n"
        f"Grounded insights:\n{insights_json}\n\n"
        f"Run context:\n{notes_text}\n\n"
        "Write the brief now. Keep the salary band inside the observed middle 50%."
    )
