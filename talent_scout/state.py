"""The typed graph state.

Every field has one owner and one purpose. Reducers are used only where a node
may run more than once (postings across broadening attempts, insights across
parallel batches, accumulating notes/warnings).
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from .analysis import dedupe_postings
from .schemas import (
    ClarifyingQuestion,
    HiringRequest,
    Insight,
    JobPosting,
    MarketBrief,
    MarketStats,
    QuestionAnswer,
    SearchAttempt,
    SearchPlan,
)


def merge_postings(
    existing: list[JobPosting] | None, update: list[JobPosting] | None
) -> list[JobPosting]:
    return dedupe_postings(list(existing or []) + list(update or []))


class ScoutState(TypedDict, total=False):
    # Input and conversation
    request: HiringRequest
    user_id: str
    needs_clarification: bool
    clarifying_questions: list[ClarifyingQuestion]
    clarifications: list[QuestionAnswer]

    # Planning and fetching
    plan: SearchPlan
    plan_decision: str
    search_attempts: int
    postings: Annotated[list[JobPosting], merge_postings]
    relevant_postings: list[JobPosting]
    raw_fetched: Annotated[int, operator.add]
    attempts: Annotated[list[SearchAttempt], operator.add]
    needs_broadening: bool
    broadened: bool
    fallback_used: bool

    # Analysis and output
    stats: MarketStats
    insights: Annotated[list[Insight], operator.add]
    llm_insights: Annotated[list[Insight], operator.add]
    llm_used: Annotated[bool, operator.or_]
    brief: MarketBrief
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
