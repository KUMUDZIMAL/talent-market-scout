"""Jobs data providers and the LangChain tool the model can call."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests
from langchain_core.tools import BaseTool, tool

from .analysis import COUNTRY_CURRENCY, detect_country
from .config import Settings
from .schemas import JobPosting, SearchPlan

ADZUNA_SUPPORTED = {
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "gb",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "us",
    "za",
}

FIXTURE_FILES: dict[str, list[str]] = {
    "data_analyst": ["data", "analyst"],
    "software_engineer": ["engineer", "developer"],
}

SKILL_DISPLAY = {"R": "R programming", "Go": "Go (Golang)"}


class ProviderError(RuntimeError):
    pass


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=UTC)
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def normalize_raw(
    raw: dict[str, Any], source: str, default_currency: str = "USD", index: int = 0
) -> JobPosting:
    company = raw.get("company")
    if isinstance(company, dict):
        company = company.get("display_name")
    company = company or raw.get("company_name") or "Unknown employer"

    location = raw.get("location")
    if isinstance(location, dict):
        location = location.get("display_name")
    location = location or raw.get("candidate_required_location") or "Unknown location"

    salary = raw.get("salary")
    if isinstance(salary, dict) and ("min" in salary or "max" in salary):
        salary_min = salary.get("min")
        salary_max = salary.get("max")
        salary_currency = salary.get("currency")
        salary_period = salary.get("period") or "year"
    else:
        salary_min = raw.get("salary_min")
        salary_max = raw.get("salary_max")
        salary_currency = raw.get("salary_currency")
        salary_period = raw.get("salary_period") or "year"

    salary_is_predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    text = f"{raw.get('title', '')} {raw.get('description', '')}".lower()

    return JobPosting(
        id=str(raw.get("id") or raw.get("slug") or f"{source}-{index}"),
        title=str(raw.get("title") or "Untitled role").strip(),
        company=str(company).strip(),
        location=str(location).strip(),
        description=str(raw.get("description") or ""),
        url=raw.get("url") or raw.get("redirect_url"),
        source=source,
        created=_parse_datetime(raw.get("created"))
        or _parse_datetime(raw.get("publication_date")),
        employment_type=raw.get("employment_type")
        or raw.get("contract_time")
        or raw.get("job_type"),
        remote=bool(raw.get("remote"))
        if raw.get("remote") is not None
        else ("remote" in text),
        salary_min=_as_float(salary_min),
        salary_max=_as_float(salary_max),
        salary_currency=(salary_currency or default_currency).upper()
        if (salary_min or salary_max)
        else None,
        salary_period=(salary_period or "year").lower(),
        salary_is_predicted=salary_is_predicted,
    )


def fixture_days_ago(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.now(UTC) - timedelta(days=float(value))
    except (TypeError, ValueError):
        return None


def _fixture_file_for(query: str) -> str | None:
    tokens = set(query.lower().replace("-", " ").split())
    best: tuple[int, str] | None = None
    for filename, keywords in FIXTURE_FILES.items():
        overlap = len(tokens & set(keywords))
        if overlap and (best is None or overlap > best[0]):
            best = (overlap, filename)
    return best[1] if best else None


def load_fixture_postings(
    settings: Settings, query: str, attempt: int = 0
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load bundled synthetic postings shaped like Adzuna records.

    The data is explicitly labelled as synthetic so no reader mistakes it for
    a live market sample. Re-run with JOBS_PROVIDER=adzuna for real evidence.
    """

    warnings: list[str] = []
    filename = _fixture_file_for(query)
    if filename is None:
        return [], [
            f"No bundled fixture matches query '{query}'. Set JOBS_PROVIDER=adzuna for live data."
        ]

    path = Path(settings.fixtures_dir) / f"{filename}.json"
    if not path.exists():
        return [], [f"Fixture file not found: {path}"]

    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for entry in payload.get("postings", []):
        if entry.get("only_when_broadened") and attempt < 1:
            continue
        if entry.get("only_when_second_broaden") and attempt < 2:
            continue
        skills = entry.get("skills", [])
        display_skills = [SKILL_DISPLAY.get(skill, skill) for skill in skills]
        blurb = entry.get("summary") or ""
        description = (
            f"{entry.get('title', '')} at {entry.get('company', '')} in {entry.get('location', '')}. "
            f"{blurb} "
            f"Requirements: {', '.join(display_skills)}. "
            "This is a synthetic fixture record used for offline demos and tests."
        ).strip()
        salary = entry.get("salary")
        salary_block = None
        if salary:
            salary_block = {
                "min": salary.get("min"),
                "max": salary.get("max"),
                "currency": salary.get("currency"),
                "period": salary.get("period", "year"),
            }
        records.append(
            {
                "id": entry.get("id"),
                "title": entry.get("title"),
                "company": entry.get("company"),
                "location": entry.get("location"),
                "description": description,
                "created": fixture_days_ago(entry.get("days_ago")),
                "url": f"https://jobs.example.com/{filename}/{entry.get('id')}",
                "salary": salary_block,
                "salary_is_predicted": "1" if entry.get("salary_is_predicted") else "0",
                "remote": entry.get("remote"),
            }
        )
    warnings.append(
        "Jobs provider is 'fixture': records are synthetic, Adzuna-shaped data, not live market evidence."
    )
    return records, warnings


def fetch_adzuna(
    settings: Settings, plan: SearchPlan, attempt: int = 0
) -> tuple[list[dict[str, Any]], list[str]]:
    if not settings.adzuna_enabled:
        raise ProviderError(
            "ADZUNA_APP_ID and ADZUNA_APP_KEY are required for the adzuna provider."
        )

    country = plan.country.lower()
    if country not in ADZUNA_SUPPORTED:
        country = "us"

    collected: list[dict[str, Any]] = []
    warnings: list[str] = []
    per_title = max(
        20,
        min(
            50,
            math.ceil(plan.target_postings / max(1, len(plan.title_variants[:3]))) + 5,
        ),
    )
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{{page}}"

    for title in plan.title_variants[:3]:
        params = {
            "app_id": settings.adzuna_app_id,
            "app_key": settings.adzuna_app_key,
            "results_per_page": per_title,
            "what": title,
            "where": plan.location,
            "max_days_old": plan.days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        for page in (1, 2):
            data = None
            for delay in (0, 1, 3):
                if delay:
                    time.sleep(delay)
                try:
                    response = requests.get(
                        url.format(page=page), params=params, timeout=20
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        warnings.append(
                            f"Adzuna returned HTTP {response.status_code} for '{title}' (page {page}); retrying."
                        )
                        continue
                    response.raise_for_status()
                    data = response.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    warnings.append(
                        f"Adzuna request failed or returned invalid JSON for "
                        f"'{title}' (page {page}): {exc}"
                    )
                    continue
            if not data:
                break
            results = data.get("results", [])
            for index, item in enumerate(results):
                item.setdefault("id", f"adzuna-{country}-{len(collected) + index}")
                collected.append(item)
            if len(results) < per_title:
                break

    deduped: dict[str, dict[str, Any]] = {}
    for item in collected:
        key = str(item.get("id") or item.get("redirect_url") or item.get("title"))
        deduped[key] = item
    return list(deduped.values()), warnings


def fetch_postings_raw(
    settings: Settings, plan: SearchPlan, attempt: int = 0
) -> tuple[list[dict[str, Any]], list[str]]:
    if settings.jobs_provider == "adzuna":
        return fetch_adzuna(settings, plan, attempt)
    if settings.jobs_provider == "fixture":
        return load_fixture_postings(settings, " ".join(plan.title_variants), attempt)
    raise ProviderError(
        f"Unknown JOBS_PROVIDER '{settings.jobs_provider}'. Use adzuna or fixture."
    )


def make_search_tool(settings: Settings, attempt: int = 0) -> BaseTool:
    """Expose the jobs provider as a LangChain tool bound to the model."""

    @tool("search_jobs")
    def search_jobs(
        query: str,
        location: str,
        country: str = "us",
        days_old: int = 30,
        max_results: int = 40,
    ) -> dict:
        """Search live job postings for one job title in one location.

        Args:
            query: A single job title to search for, e.g. "backend engineer".
            location: City, metro area or country, e.g. "Austin, Texas".
            country: Two-letter country code used by the jobs API (us, gb, in, ...).
            days_old: Only return postings newer than this many days.
            max_results: Roughly how many postings to request.
        """

        plan = SearchPlan(
            title_variants=[query],
            location=location,
            country=country
            if country
            else detect_country(location, settings.adzuna_country),
            days_old=max(1, min(int(days_old or 30), 90)),
            target_postings=max(
                10, min(int(max_results or settings.target_postings), 100)
            ),
            rationale="Tool call selected by the model from the search plan.",
        )
        try:
            records, warnings = fetch_postings_raw(settings, plan, attempt=attempt)
        except ProviderError as exc:
            return {
                "provider": settings.jobs_provider,
                "postings": [],
                "warnings": [str(exc)],
            }
        return {
            "provider": settings.jobs_provider,
            "postings": records,
            "warnings": warnings,
        }

    return search_jobs


def default_currency_for(plan: SearchPlan) -> str:
    return COUNTRY_CURRENCY.get(plan.country.lower(), "USD")
