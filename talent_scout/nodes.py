"""Graph nodes. Each method is one reviewable step in the agent's reasoning."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from .analysis import (
    broaden_plan,
    build_run_notes,
    build_search_plan,
    chunked,
    confidence_for,
    dedupe_postings,
    detect_country,
    deterministic_insights,
    deterministic_recommendation,
    deterministic_summary,
    filter_relevant,
    heuristic_questions,
    hiring_outlook,
    nice_round,
)
from .config import Settings
from .llm import get_chat_model, invoke_structured
from .prompts import (
    BATCH_SYSTEM,
    BRIEF_SYSTEM,
    CLARIFY_SYSTEM,
    PLAN_SYSTEM,
    TOOL_SYSTEM,
    batch_human,
    brief_human,
    clarify_human,
    plan_human,
    tool_human,
)
from .providers import (
    default_currency_for,
    fetch_postings_raw,
    make_search_tool,
    normalize_raw,
)
from .schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarificationDecision,
    ClarifyingQuestion,
    HiringRequest,
    Insight,
    JobPosting,
    MarketBrief,
    PlanDraft,
    QuestionAnswer,
    SearchAttempt,
    SearchPlan,
)

VAGUE_ANSWERS = {
    "idk",
    "i don't know",
    "dont know",
    "not sure",
    "unsure",
    "anything",
    "any",
    "n/a",
    "na",
    "no idea",
}
SENIORITY_WORDS = (
    "principal",
    "staff",
    "senior",
    "lead",
    "junior",
    "entry",
    "graduate",
)
MODE_WORDS = {
    "remote": "remote",
    "hybrid": "hybrid",
    "on-site": "on-site",
    "onsite": "on-site",
    "in-office": "on-site",
}


def _coerce_answers(resume_value) -> list[str]:
    if resume_value is None:
        return []
    if isinstance(resume_value, str):
        return [part.strip() for part in resume_value.split("|") if part.strip()]
    if isinstance(resume_value, dict):
        answers = resume_value.get("answers", [])
        if isinstance(answers, dict):
            return [
                str(value).strip() for value in answers.values() if str(value).strip()
            ]
        if isinstance(answers, str):
            return [answers.strip()] if answers.strip() else []
        return [str(value).strip() for value in answers if str(value).strip()]
    if isinstance(resume_value, (list, tuple)):
        return [str(value).strip() for value in resume_value if str(value).strip()]
    return []


def _detect_seniority(text: str) -> str | None:
    lowered = text.lower()
    for word in SENIORITY_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return "junior" if word in {"entry", "graduate"} else word
    return None


def _detect_mode(text: str) -> str | None:
    lowered = text.lower()
    for word, mode in MODE_WORDS.items():
        if word in lowered:
            return mode
    return None


class ScoutNodes:
    def __init__(self, settings: Settings):
        self.settings = settings

    # ------------------------------------------------------------------ intake
    def load_preferences(self, state, store):
        request: HiringRequest = state["request"]
        user_id = state.get("user_id", "default")
        if store is None:
            return {}
        item = store.get(("preferences", user_id), "profile")
        if not item:
            return {}
        preferences = item.value or {}
        update = {}
        if not request.currency and preferences.get("currency"):
            update["currency"] = preferences["currency"]
        if (
            not state.get("plan")
            and preferences.get("last_location")
            and not request.location
        ):
            update["location"] = preferences["last_location"]
        if not update:
            return {}
        return {
            "request": request.model_copy(update=update),
            "assumptions": [
                f"Applied saved preferences for user '{user_id}': {', '.join(f'{k}={v}' for k, v in update.items())}."
            ],
        }

    def intake(self, state):
        request: HiringRequest = state["request"]
        errors: list[str] = []
        warnings: list[str] = []

        if not request.role.strip():
            errors.append("The hiring request has no role.")
        if not request.location.strip() and not state.get("plan"):
            errors.append("The hiring request has no location.")

        questions = heuristic_questions(request)
        if questions and self.settings.llm_enabled:
            decision, warn = invoke_structured(
                self.settings,
                ClarificationDecision,
                [
                    SystemMessage(content=CLARIFY_SYSTEM),
                    HumanMessage(content=clarify_human(request, questions)),
                ],
            )
            warnings.extend(warn)
            if decision and decision.questions:
                filtered = [
                    ClarifyingQuestion(field=q.field, question=q.question, why=q.why)
                    for q in decision.questions[:3]
                    if q.question.strip()
                ]
                if filtered:
                    questions = filtered

        return {
            "request": request,
            "needs_clarification": bool(questions),
            "clarifying_questions": questions,
            "errors": errors,
            "warnings": warnings,
        }

    # -------------------------------------------------------------- the pause
    def clarify(self, state):
        questions: list[ClarifyingQuestion] = state.get("clarifying_questions", [])
        payload = {
            "type": "clarify",
            "questions": [question.model_dump() for question in questions],
        }
        resume_value = interrupt(payload)
        answers = _coerce_answers(resume_value)

        request: HiringRequest = state["request"].model_copy(deep=True)
        clarifications: list[QuestionAnswer] = list(state.get("clarifications", []))
        assumptions: list[str] = []
        warnings: list[str] = []

        for index, question in enumerate(questions):
            answer = answers[index] if index < len(answers) else ""
            if not answer:
                assumptions.append(
                    f"No answer was given to '{question.question}'; kept the original request."
                )
                answer = "(no answer)"
                clarifications.append(
                    QuestionAnswer(
                        field=question.field, question=question.question, answer=answer
                    )
                )
                continue

            lowered = answer.lower().strip(" .")
            if lowered in VAGUE_ANSWERS:
                assumptions.append(
                    f"The answer to '{question.question}' was vague ('{answer}'); used the original request and flagged it."
                )
                clarifications.append(
                    QuestionAnswer(
                        field=question.field, question=question.question, answer=answer
                    )
                )
                continue

            if question.field == "role":
                request.role = answer
                seniority = _detect_seniority(answer)
                if seniority:
                    request.seniority = seniority
                mode = _detect_mode(answer)
                if mode:
                    request.work_mode = mode
            elif question.field == "location":
                request.location = answer
                if not request.currency:
                    detected = default_currency_for(
                        build_search_plan(request, self.settings.adzuna_country)
                    )
                    request.currency = detected
            elif question.field == "details":
                request.details = (
                    f"{request.details}; {answer}" if request.details else answer
                )
                seniority = _detect_seniority(answer)
                if seniority:
                    request.seniority = seniority

            clarifications.append(
                QuestionAnswer(
                    field=question.field, question=question.question, answer=answer
                )
            )

        if not answers:
            warnings.append(
                "The clarifying pause resumed without answers; continuing with the original request."
            )

        return {
            "request": request,
            "clarifications": clarifications,
            "needs_clarification": False,
            "assumptions": assumptions,
            "warnings": warnings,
        }

    # ------------------------------------------------------------- planning
    def plan_search(self, state):
        request: HiringRequest = state["request"]
        clarifications = state.get("clarifications", [])
        qa_text = "\n".join(
            f"Q: {item.question}\nA: {item.answer}" for item in clarifications
        )

        plan = build_search_plan(
            request, self.settings.adzuna_country, self.settings.target_postings
        )
        warnings: list[str] = []

        if self.settings.llm_enabled:
            draft, warn = invoke_structured(
                self.settings,
                PlanDraft,
                [
                    SystemMessage(content=PLAN_SYSTEM),
                    HumanMessage(content=plan_human(request, qa_text)),
                ],
            )
            warnings.extend(warn)
            if draft and draft.title_variants:
                variants = [
                    variant.strip()
                    for variant in draft.title_variants
                    if variant.strip()
                ]
                if variants:
                    plan = SearchPlan(
                        title_variants=variants[:5],
                        location=draft.location.strip() or plan.location,
                        country=plan.country,
                        days_old=max(1, min(draft.days_old, 90)),
                        target_postings=max(10, min(draft.target_postings, 100)),
                        rationale=draft.rationale or plan.rationale,
                    )

        return {"plan": plan, "warnings": warnings}

    def approve_plan(self, state):
        plan: SearchPlan = state["plan"]
        resume_value = interrupt({"type": "plan_approval", "plan": plan.model_dump()})
        decision = "approved as proposed"
        updated = plan
        notes: list[str] = []

        if isinstance(resume_value, dict):
            edited = resume_value.get("plan")
            if edited:
                try:
                    draft = PlanDraft.model_validate(edited)
                    location = draft.location.strip() or plan.location
                    updated = SearchPlan(
                        title_variants=[v for v in draft.title_variants if v.strip()][
                            :5
                        ]
                        or plan.title_variants,
                        location=location,
                        country=detect_country(location, plan.country),
                        days_old=max(1, min(draft.days_old, 90)),
                        target_postings=max(10, min(draft.target_postings, 100)),
                        rationale=draft.rationale or plan.rationale,
                    )
                    changed = (
                        [v.lower() for v in updated.title_variants]
                        != [v.lower() for v in plan.title_variants]
                        or updated.location.lower() != plan.location.lower()
                        or updated.days_old != plan.days_old
                        or updated.target_postings != plan.target_postings
                        or updated.country != plan.country
                    )
                    if changed:
                        decision = "edited by the user"
                        notes.append("The user edited the search plan before fetching.")
                    else:
                        decision = "approved as proposed"
                except Exception:  # noqa: BLE001
                    notes.append(
                        "The edited plan could not be parsed; the proposed plan was used."
                    )
            elif resume_value.get("approved") is False:
                decision = "approved after review (no changes requested)"
        elif isinstance(resume_value, str) and resume_value.strip():
            decision = resume_value.strip()

        return {
            "plan": updated,
            "plan_decision": decision,
            "assumptions": notes,
        }

    # -------------------------------------------------------------- fetching
    def fetch_postings(self, state):
        plan: SearchPlan = state["plan"]
        attempt = int(state.get("search_attempts", 0))
        provider = self.settings.jobs_provider
        fallback_used = bool(state.get("fallback_used", False))
        raw_by_id: dict[str, dict] = {}
        warnings: list[str] = []
        assumptions: list[str] = []
        titles = plan.title_variants[:3] or [plan.location]
        per_title = max(20, math.ceil(plan.target_postings / len(titles)))

        # Try the configured live provider first. Once the live source has
        # failed in an earlier attempt, stop spending calls on it.
        if provider != "fixture" and not fallback_used:
            if self.settings.llm_enabled:
                try:
                    tool = make_search_tool(self.settings, attempt=attempt)
                    model = get_chat_model(self.settings).bind_tools([tool])
                    message = model.invoke(
                        [
                            SystemMessage(content=TOOL_SYSTEM),
                            HumanMessage(content=tool_human(plan)),
                        ]
                    )
                    tool_calls = getattr(message, "tool_calls", []) or []
                    for call in tool_calls[:4]:
                        arguments = dict(call.get("args") or {})
                        arguments.setdefault("location", plan.location)
                        arguments.setdefault("country", plan.country)
                        arguments.setdefault("days_old", plan.days_old)
                        arguments.setdefault("max_results", plan.target_postings)
                        output = tool.invoke(arguments)
                        warnings.extend(output.get("warnings", []))
                        for index, item in enumerate(output.get("postings", [])):
                            key = str(
                                item.get("id")
                                or item.get("url")
                                or f"{len(raw_by_id)}-{index}"
                            )
                            raw_by_id[key] = item
                    if not tool_calls:
                        warnings.append(
                            "The model made no tool calls, so the agent used the search plan directly."
                        )
                except Exception as exc:  # noqa: BLE001
                    warnings.append(
                        f"Model-driven tool calling failed ({exc}); used the search plan directly."
                    )

            if not raw_by_id:
                for title in titles:
                    single = plan.model_copy(
                        update={"title_variants": [title], "target_postings": per_title}
                    )
                    try:
                        records, warns = fetch_postings_raw(
                            self.settings, single, attempt
                        )
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"Fetching '{title}' failed: {exc}")
                        continue
                    warnings.extend(warns)
                    for index, item in enumerate(records):
                        key = str(
                            item.get("id") or item.get("url") or f"{title}-{index}"
                        )
                        raw_by_id[key] = item

        # Automatic fallback: no live postings means the run continues on the
        # bundled synthetic dataset, clearly labelled instead of crashing.
        used_fixture = provider == "fixture"
        if not raw_by_id:
            if provider != "fixture":
                fallback_used = True
                used_fixture = True
                warnings.append(
                    "Adzuna returned no usable postings; using bundled synthetic fixture data instead."
                )
                assumptions.append(
                    "Live Adzuna data was unavailable, so this brief uses bundled synthetic "
                    "fixture data; all figures are illustrative rather than live market evidence."
                )
            fixture_settings = self.settings.with_overrides(jobs_provider="fixture")
            for title in titles:
                single = plan.model_copy(
                    update={"title_variants": [title], "target_postings": per_title}
                )
                try:
                    records, warns = fetch_postings_raw(
                        fixture_settings, single, attempt
                    )
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Fixture fallback for '{title}' failed: {exc}")
                    continue
                warnings.extend(warns)
                for index, item in enumerate(records):
                    key = str(item.get("id") or item.get("url") or f"{title}-{index}")
                    raw_by_id[key] = item

        active_provider = "fixture" if used_fixture or fallback_used else provider
        default_currency = default_currency_for(plan)
        postings: list[JobPosting] = []
        for index, raw in enumerate(raw_by_id.values()):
            try:
                postings.append(
                    normalize_raw(raw, active_provider, default_currency, index)
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Skipped one malformed posting: {exc}")

        postings = dedupe_postings(postings)
        relevant = filter_relevant(postings, plan)
        if not postings:
            warnings.append(
                "No postings were returned. The brief will report thin evidence instead of failing."
            )

        seen: list[str] = []
        for warning in warnings:
            if warning not in seen:
                seen.append(warning)

        return {
            "postings": postings,
            "raw_fetched": len(postings),
            "fallback_used": fallback_used,
            "attempts": [
                SearchAttempt(
                    attempt=attempt,
                    location=plan.location,
                    days_old=plan.days_old,
                    titles=plan.title_variants,
                    fetched=len(postings),
                    relevant=len(relevant),
                )
            ],
            "warnings": seen,
            "assumptions": assumptions,
        }

    def assess_sufficiency(self, state):
        plan: SearchPlan = state["plan"]
        fetched = state.get("postings", [])
        relevant = filter_relevant(fetched, plan)
        attempt = int(state.get("search_attempts", 0))
        needs_more = len(relevant) < self.settings.min_postings
        can_broaden = needs_more and attempt < self.settings.max_broaden_attempts
        warnings: list[str] = []
        if fetched and not relevant and not can_broaden:
            warnings.append(
                f"Fetched {len(fetched)} postings, but none matched the requested titles closely; "
                "the brief treats the evidence as thin rather than using unrelated jobs."
            )
        return {
            "relevant_postings": relevant,
            "needs_broadening": can_broaden,
            "warnings": warnings,
        }

    def broaden_search(self, state):
        plan: SearchPlan = state["plan"]
        attempt = int(state.get("search_attempts", 0))
        updated = broaden_plan(plan, attempt + 1)
        return {
            "plan": updated,
            "search_attempts": attempt + 1,
            "broadened": True,
            "assumptions": [
                (
                    f"Only {len(state.get('relevant_postings', []))} relevant postings were found, so the search "
                    f"was broadened to {updated.days_old} days near {updated.location}."
                )
            ],
        }

    # -------------------------------------------------------------- analysis
    def market_stats(self, state):
        request: HiringRequest = state["request"]
        plan: SearchPlan = state["plan"]
        postings: list[JobPosting] = state.get("relevant_postings", [])
        currency = (
            request.currency
            or self.settings.report_currency
            or default_currency_for(plan)
        ).upper()

        from .analysis import compute_market_stats

        stats = compute_market_stats(postings, currency, self.settings.batch_size)
        insights = deterministic_insights(stats, self.settings.min_postings)

        assumptions: list[str] = []
        if len(postings) > self.settings.max_postings_considered:
            assumptions.append(
                f"{len(postings)} postings exceeded the {self.settings.max_postings_considered}-posting "
                f"context guard, so LLM analysis ran in {stats.batches} batches and results were merged."
            )
        if stats.compensation.converted_currencies:
            source = ", ".join(stats.compensation.converted_currencies)
            assumptions.append(
                f"Salaries in {source} were converted to {currency} using static approximate FX rates; "
                "treat the converted band as indicative."
            )
        if self.settings.jobs_provider == "fixture":
            assumptions.append(
                "Jobs data came from the bundled synthetic fixture provider, not a live market. "
                "Re-run with JOBS_PROVIDER=adzuna for real evidence."
            )

        return {"stats": stats, "insights": insights, "assumptions": assumptions}

    def route_batches(self, state):
        relevant: list[JobPosting] = state.get("relevant_postings", [])
        if not self.settings.llm_enabled or not relevant:
            return "write_brief"
        batches = chunked(relevant, self.settings.batch_size)
        return [
            Send(
                "analyze_batch",
                {
                    "batch": [posting.model_dump(mode="json") for posting in batch],
                    "index": index,
                    "total": len(batches),
                },
            )
            for index, batch in enumerate(batches)
        ]

    def analyze_batch(self, payload):
        batch = [JobPosting.model_validate(item) for item in payload["batch"]]
        index = payload.get("index", 0)
        total = payload.get("total", 1)
        result, warnings = invoke_structured(
            self.settings,
            BatchAnalysis,
            [
                SystemMessage(content=BATCH_SYSTEM),
                HumanMessage(content=batch_human(batch, index, total)),
            ],
        )
        if not result:
            return {"warnings": warnings, "llm_used": False}

        cleaned: list[Insight] = []
        for insight in result.insights:
            text = (insight.text or "").strip()
            if not text:
                continue
            evidence = max(0, min(int(insight.evidence_count), len(batch)))
            cleaned.append(
                Insight(
                    dimension=insight.dimension,
                    text=text,
                    confidence=confidence_for(evidence),
                    evidence_count=evidence,
                )
            )
        if result.observations:
            warnings.extend(result.observations)
        return {
            "llm_insights": cleaned,
            "warnings": warnings,
            "llm_used": bool(cleaned),
        }

    # ---------------------------------------------------------------- brief
    def write_brief(self, state):
        request: HiringRequest = state["request"]
        stats = state["stats"]
        total = stats.postings_analysed
        warnings: list[str] = []
        predicted_comp = stats.compensation.basis == "predicted"

        insights: list[Insight] = []
        seen_text: set[str] = set()
        for insight in list(state.get("insights", [])) + list(
            state.get("llm_insights", [])
        ):
            key = re.sub(r"\W+", " ", insight.text.lower()).strip()
            if key in seen_text:
                continue
            seen_text.add(key)
            evidence = max(0, min(int(insight.evidence_count), total))
            confidence = (
                "Low"
                if predicted_comp and insight.dimension == "Compensation"
                else confidence_for(evidence)
            )
            insights.append(
                Insight(
                    dimension=insight.dimension,
                    text=insight.text.strip(),
                    confidence=confidence,
                    evidence_count=evidence,
                )
            )
        if len(insights) > 10:
            insights = insights[:10]

        recommendation = deterministic_recommendation(stats, request)
        summary = deterministic_summary(stats, request)
        outlook, outlook_reason = hiring_outlook(stats)
        llm_used = bool(state.get("llm_used"))

        if self.settings.llm_enabled and total > 0:
            notes_text = (
                f"Questions asked: {', '.join(item.question for item in state.get('clarifications', [])) or 'none'}\n"
                f"Postings analysed: {total}\n"
                f"Broadened: {'yes' if state.get('broadened') else 'no'}\n"
                f"Warnings: {'; '.join(state.get('warnings', [])) or 'none'}"
            )
            draft, warn = invoke_structured(
                self.settings,
                BriefDraft,
                [
                    SystemMessage(content=BRIEF_SYSTEM),
                    HumanMessage(
                        content=brief_human(request, stats, insights, notes_text)
                    ),
                ],
            )
            warnings.extend(warn)
            if draft:
                summary = draft.summary.strip() or summary
                title = draft.recommended_title.strip() or recommendation.job_title
                comp = stats.compensation
                if comp.median is not None:
                    low = (
                        draft.salary_band_low
                        if draft.salary_band_low is not None
                        else comp.p25
                    )
                    high = (
                        draft.salary_band_high
                        if draft.salary_band_high is not None
                        else comp.p75
                    )
                    low = max(low, comp.p25 or low)
                    high = min(high, comp.p75 or high)
                    if low > high:
                        low, high = comp.p25, comp.p75
                    recommendation = recommendation.model_copy(
                        update={
                            "job_title": title,
                            "salary_band_low": nice_round(low),
                            "salary_band_high": nice_round(high),
                            "currency": comp.currency,
                        }
                    )
                else:
                    recommendation = recommendation.model_copy(
                        update={"job_title": title}
                    )

                observed = [item.skill for item in stats.skills.top_skills]
                proposed = [skill for skill in draft.top_skills if skill in observed]
                if proposed:
                    recommendation = recommendation.model_copy(
                        update={"top_skills": proposed[:5]}
                    )

                outlook = draft.hiring_outlook
                outlook_reason = draft.outlook_reason.strip() or outlook_reason
                if total < self.settings.min_postings:
                    outlook, outlook_reason = hiring_outlook(stats)
                llm_used = True

        clarifications = state.get("clarifications", [])
        questions = [item.question for item in clarifications]
        answers = [item.answer for item in clarifications]
        if state.get("plan_decision"):
            questions.append("Approve or edit the search plan before fetching?")
            answers.append(state["plan_decision"])

        assumptions = list(state.get("assumptions", []))
        if llm_used:
            assumptions.append(
                "Narrative fields were written by the configured LLM; every number in this brief is "
                "computed deterministically from the analysed postings."
            )

        fetched = int(state.get("raw_fetched", 0))
        warnings = list(dict.fromkeys(state.get("warnings", [])))
        notes = build_run_notes(
            questions=questions,
            answers=answers,
            searches=state.get("attempts", []),
            fetched=fetched,
            after_dedupe=len(state.get("postings", [])),
            analysed=total,
            broadened=bool(state.get("broadened")),
            fallback_used=bool(state.get("fallback_used", False)),
            assumptions=list(dict.fromkeys(assumptions)),
            warnings=warnings,
            provider=self.settings.jobs_provider,
            llm_used=llm_used,
        )

        brief = MarketBrief(
            role=request.role,
            location=request.location,
            generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            summary=summary,
            insights=insights,
            recommendations=recommendation,
            hiring_outlook=outlook,
            outlook_reason=outlook_reason,
            evidence_postings=total,
            run_notes=notes,
        )
        return {"brief": brief, "warnings": warnings, "llm_used": llm_used}

    def save_preferences(self, state, store):
        if store is None or not state.get("brief"):
            return {}
        brief: MarketBrief = state["brief"]
        user_id = state.get("user_id", "default")
        store.put(
            ("preferences", user_id),
            "profile",
            {
                "currency": brief.recommendations.currency,
                "last_location": brief.location,
                "last_role": brief.role,
            },
        )
        return {}
