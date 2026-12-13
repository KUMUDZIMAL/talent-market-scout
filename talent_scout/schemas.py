"""Typed schemas used across the graph, the LLM calls and the final brief."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
SalaryBasis = Literal["disclosed", "predicted", "none"]
Dimension = Literal["Demand", "Compensation", "Skills", "Competition", "Data quality"]
QuestionField = Literal["role", "location", "details"]
SalaryPeriod = Literal["year", "month", "day", "hour", "unknown"]


class HiringRequest(BaseModel):
    """What the user asked for, after optional clarification."""

    model_config = ConfigDict(extra="ignore")

    role: str = Field(description="Job title or role as stated by the user.")
    location: str = Field(description="City, region or country.")
    details: str | None = Field(
        default=None,
        description="Free-text extras such as seniority, remote policy or must-have skills.",
    )
    seniority: str | None = None
    work_mode: str | None = Field(
        default=None, description="remote, hybrid or on-site."
    )
    currency: str | None = Field(
        default=None, description="Preferred reporting currency (ISO 4217)."
    )


class ClarifyingQuestion(BaseModel):
    """A single question shown to the user during the human-in-the-loop pause."""

    model_config = ConfigDict(extra="ignore")

    field: QuestionField = Field(
        description="Which part of the request the answer updates."
    )
    question: str
    why: str = Field(description="Why the agent cannot proceed without this answer.")


class ClarificationDecision(BaseModel):
    """Structured LLM output for the clarification check."""

    model_config = ConfigDict(extra="ignore")

    needs_clarification: bool
    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=3)


class QuestionAnswer(BaseModel):
    question: str
    answer: str
    field: QuestionField | None = None


class SearchPlan(BaseModel):
    """The concrete search the agent will run."""

    model_config = ConfigDict(extra="ignore")

    title_variants: list[str] = Field(min_length=1)
    location: str
    country: str = Field(
        default="us", description="Adzuna country code, e.g. us, gb, in."
    )
    days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=40, ge=10, le=100)
    rationale: str = ""


class PlanDraft(BaseModel):
    """Structured LLM output for planning."""

    model_config = ConfigDict(extra="ignore")

    title_variants: list[str] = Field(min_length=1, max_length=5)
    location: str
    days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=40, ge=10, le=100)
    rationale: str = ""


class JobPosting(BaseModel):
    """A single, normalised job posting."""

    model_config = ConfigDict(extra="ignore")

    id: str
    title: str
    company: str = "Unknown employer"
    location: str = "Unknown location"
    description: str = ""
    url: str | None = None
    source: str = "unknown"
    created: datetime | None = None
    employment_type: str | None = None
    remote: bool | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False

    @property
    def text(self) -> str:
        return f"{self.title} {self.description}"

    def display_salary(self) -> str:
        if self.salary_min is None and self.salary_max is None:
            return "not disclosed"
        low = f"{self.salary_min:,.0f}" if self.salary_min is not None else "?"
        high = f"{self.salary_max:,.0f}" if self.salary_max is not None else "?"
        return (
            f"{self.salary_currency or ''} {low}-{high} / {self.salary_period}".strip()
        )


class SearchAttempt(BaseModel):
    """One fetch attempt, kept for the run notes."""

    attempt: int
    location: str
    days_old: int
    titles: list[str]
    fetched: int
    relevant: int


class EmployerCount(BaseModel):
    name: str
    postings: int


class DemandStats(BaseModel):
    postings: int = 0
    unique_employers: int = 0
    recent_share: float | None = Field(
        default=None, description="Share posted in the last 30 days."
    )
    top_employers: list[EmployerCount] = Field(default_factory=list)
    top3_employer_share: float | None = None
    senior_share: float | None = None


class SalaryStats(BaseModel):
    currency: str = "USD"
    period: str = "year"
    basis: SalaryBasis = "none"
    disclosed_count: int = 0
    disclosed_share: float = 0.0
    predicted_count: int = 0
    predicted_share: float = 0.0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    converted_currencies: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class SkillStats(BaseModel):
    postings_with_skills: int = 0
    top_skills: list[SkillCount] = Field(default_factory=list)


class MarketStats(BaseModel):
    """Numbers computed directly from postings. Every figure in the brief traces here."""

    postings_analysed: int = 0
    demand: DemandStats = Field(default_factory=DemandStats)
    compensation: SalaryStats = Field(default_factory=SalaryStats)
    skills: SkillStats = Field(default_factory=SkillStats)
    batches: int = 1


class Insight(BaseModel):
    """One finding, with its confidence and the postings backing it."""

    model_config = ConfigDict(extra="ignore")

    dimension: Dimension
    text: str
    confidence: Confidence
    evidence_count: int = Field(ge=0)


class BatchAnalysis(BaseModel):
    """Structured LLM output for one batch of postings."""

    model_config = ConfigDict(extra="ignore")

    insights: list[Insight] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    job_title: str
    salary_band_low: float | None = None
    salary_band_high: float | None = None
    currency: str | None = None
    period: str = "year"
    salary_basis: SalaryBasis = "none"
    top_skills: list[str] = Field(default_factory=list)
    note: str = ""


class BriefDraft(BaseModel):
    """Structured LLM output for the brief narrative."""

    model_config = ConfigDict(extra="ignore")

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommended_title: str
    salary_band_low: float | None = None
    salary_band_high: float | None = None
    top_skills: list[str] = Field(default_factory=list)
    hiring_outlook: Outlook
    outlook_reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    searches: list[SearchAttempt] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_analysed: int = 0
    broadening_used: bool = False
    fallback_used: bool = False
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provider: str = "fixture"
    llm_used: bool = False
    generated_at: str = ""


class MarketBrief(BaseModel):
    """The final deliverable: structured, JSON-serialisable and rendered to Markdown."""

    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation
    hiring_outlook: Outlook
    outlook_reason: str
    evidence_postings: int
    run_notes: RunNotes = Field(default_factory=RunNotes)
