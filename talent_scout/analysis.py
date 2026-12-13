"""Deterministic computation: cleaning, salaries, skills, stats and the brief skeleton.

Every number that reaches the brief is computed here from the postings we
actually retrieved. The LLM writes narrative around these numbers; it is not
trusted to invent them.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta

from .schemas import (
    DemandStats,
    EmployerCount,
    HiringRequest,
    Insight,
    JobPosting,
    MarketStats,
    Recommendation,
    RunNotes,
    SalaryStats,
    SearchPlan,
    SkillCount,
    SkillStats,
)

HIGH_EVIDENCE = 15
MEDIUM_EVIDENCE = 5

GENERIC_ROLE_TOKENS = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "consultant",
    "designer",
    "scientist",
    "specialist",
    "architect",
    "administrator",
    "associate",
    "intern",
    "lead",
    "senior",
    "junior",
    "staff",
    "principal",
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "of",
    "for",
    "in",
    "at",
    "to",
    "with",
    "on",
    "or",
    "remote",
    "hybrid",
    "job",
    "role",
}

# Approximate USD value of one unit of each currency (Dec 2026, static on purpose).
# They are only here so mixed-currency results can be compared; the brief says so.
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.66,
    "SGD": 0.74,
    "AED": 0.272,
    "BRL": 0.18,
    "ZAR": 0.054,
    "PLN": 0.25,
    "JPY": 0.0064,
}

COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "ae": "AED",
    "br": "BRL",
    "za": "ZAR",
}

US_STATES = {
    "alabama",
    "alaska",
    "arizona",
    "arkansas",
    "california",
    "colorado",
    "connecticut",
    "delaware",
    "florida",
    "georgia",
    "hawaii",
    "idaho",
    "illinois",
    "indiana",
    "iowa",
    "kansas",
    "kentucky",
    "louisiana",
    "maine",
    "maryland",
    "massachusetts",
    "michigan",
    "minnesota",
    "mississippi",
    "missouri",
    "montana",
    "nebraska",
    "nevada",
    "new hampshire",
    "new jersey",
    "new mexico",
    "new york",
    "north carolina",
    "north dakota",
    "ohio",
    "oklahoma",
    "oregon",
    "pennsylvania",
    "rhode island",
    "south carolina",
    "south dakota",
    "tennessee",
    "texas",
    "utah",
    "vermont",
    "virginia",
    "washington",
    "west virginia",
    "wisconsin",
    "wyoming",
}

BROAD_LOCATIONS = US_STATES | {
    "usa",
    "us",
    "united states",
    "uk",
    "united kingdom",
    "india",
    "canada",
    "australia",
    "germany",
    "europe",
    "emea",
    "apac",
    "remote",
    "anywhere",
}

COUNTRY_TERMS: dict[str, set[str]] = {
    "in": {
        "india",
        "bangalore",
        "bengaluru",
        "mumbai",
        "pune",
        "hyderabad",
        "chennai",
        "delhi",
        "new delhi",
        "noida",
        "gurgaon",
        "gurugram",
        "kolkata",
        "ahmedabad",
        "jaipur",
        "kochi",
        "indore",
    },
    "us": US_STATES
    | {
        "usa",
        "us",
        "united states",
        "austin",
        "dallas",
        "houston",
        "san antonio",
        "new york city",
        "nyc",
        "san francisco",
        "seattle",
        "boston",
        "chicago",
        "atlanta",
        "denver",
        "los angeles",
        "miami",
        "phoenix",
        "san jose",
    },
    "gb": {
        "uk",
        "united kingdom",
        "london",
        "manchester",
        "birmingham",
        "leeds",
        "edinburgh",
        "bristol",
    },
    "ca": {"canada", "toronto", "vancouver", "montreal", "calgary", "ottawa"},
    "au": {"australia", "sydney", "melbourne", "brisbane", "perth", "adelaide"},
    "de": {
        "germany",
        "berlin",
        "munich",
        "mÃ¼nchen",
        "hamburg",
        "frankfurt",
        "cologne",
    },
    "fr": {"france", "paris", "lyon", "toulouse", "marseille"},
    "nl": {"netherlands", "amsterdam", "rotterdam", "utrecht", "the hague"},
    "sg": {"singapore"},
    "ae": {"uae", "united arab emirates", "dubai", "abu dhabi"},
    "br": {"brazil", "sao paulo", "sÃ£o paulo", "rio de janeiro"},
    "za": {"south africa", "johannesburg", "cape town", "durban"},
}

SKILL_PATTERNS: dict[str, str] = {
    "SQL": r"\bsql\b",
    "Python": r"\bpython\b",
    "Excel": r"\bexcel\b",
    "R": r"\br\s+(?:programming|language)\b",
    "Tableau": r"\btableau\b",
    "Power BI": r"\bpower\s?bi\b",
    "Looker": r"\blooker\b",
    "Statistics": r"\bstatistic(?:s|al)\b",
    "A/B testing": r"\ba/?b\s*test(?:ing)?\b",
    "ETL": r"\betl\b",
    "Data warehousing": r"\bdata\s+warehous(?:e|ing)\b",
    "Snowflake": r"\bsnowflake\b",
    "dbt": r"\bdbt\b",
    "Airflow": r"\bairflow\b",
    "Spark": r"\b(?:apache\s+)?spark\b",
    "Hadoop": r"\bhadoop\b",
    "Kafka": r"\bkafka\b",
    "AWS": r"\baws\b|\bamazon\s+web\s+services\b",
    "Azure": r"\bazure\b",
    "GCP": r"\bgcp\b|\bgoogle\s+cloud\b",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "Terraform": r"\bterraform\b",
    "Git": r"\bgit\b",
    "CI/CD": r"\bci/?cd\b|continuous\s+(?:integration|delivery|deployment)",
    "Linux": r"\blinux\b",
    "Java": r"\bjava\b",
    "Scala": r"\bscala\b",
    "Go": r"\bgolang\b|\bgo\s+language\b",
    "JavaScript": r"\bjavascript\b|\bjs\b",
    "TypeScript": r"\btypescript\b",
    "React": r"\breact(?:\.js)?\b",
    "Node.js": r"\bnode(?:\.js)?\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "MySQL": r"\bmysql\b",
    "MongoDB": r"\bmongodb\b",
    "Redis": r"\bredis\b",
    "Microservices": r"\bmicroservices?\b",
    "REST APIs": r"\brest(?:ful)?\s+apis?\b",
    "GraphQL": r"\bgraphql\b",
    "Django": r"\bdjango\b",
    "Flask": r"\bflask\b",
    "Spring": r"\bspring(?:\s+boot)?\b",
    "Machine learning": r"\bmachine\s+learning\b|\bml\b",
    "Deep learning": r"\bdeep\s+learning\b",
    "PyTorch": r"\bpytorch\b",
    "TensorFlow": r"\btensorflow\b",
    "NLP": r"\bnlp\b|natural\s+language\s+processing",
    "Data visualisation": r"\bdata\s+visuali[sz]ation\b|\bvisuali[sz]ation\b",
    "Stakeholder management": r"\bstakeholder\s+management\b",
    "Communication": r"\bcommunication\b",
    "Project management": r"\bproject\s+management\b",
    "Agile": r"\bagile\b|\bscrum\b",
    "AutoCAD": r"\bautocad\b",
    "Revit": r"\brevit\b",
    "SolidWorks": r"\bsolidworks\b",
    "MATLAB": r"\bmatlab\b",
    "ANSYS": r"\bansys\b",
    "FEA": r"\bfea\b|finite\s+element",
    "CAD": r"\bcad\b",
    "Construction management": r"\bconstruction\s+management\b",
    "OSHA": r"\bosha\b",
    "Surveying": r"\bsurveying\b",
    "Six Sigma": r"\bsix\s+sigma\b",
}

_COMPILED_SKILLS = {
    name: re.compile(pattern, re.IGNORECASE) for name, pattern in SKILL_PATTERNS.items()
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]+", (text or "").lower())


def meaningful_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def detect_country(location: str, default: str = "us") -> str:
    text = (location or "").lower()
    for country, terms in COUNTRY_TERMS.items():
        if any(term in text for term in terms):
            return country
    return default


def report_currency_for(country: str, requested: str | None = None) -> str:
    if requested:
        return requested.upper()
    return COUNTRY_CURRENCY.get(country, "USD")


def heuristic_questions(request: HiringRequest) -> list:
    """Cheap, explainable checks that decide whether the graph should pause."""

    from .schemas import ClarifyingQuestion

    questions: list[ClarifyingQuestion] = []
    role = (request.role or "").strip()
    role_l = role.lower()
    location = (request.location or "").strip()
    location_l = location.lower()

    if role_l in GENERIC_ROLE_TOKENS:
        questions.append(
            ClarifyingQuestion(
                field="role",
                question=f"Which kind of {role} role do you mean, and at what level?",
                why="The title on its own covers very different skill sets and pay bands.",
            )
        )
    if not location:
        questions.append(
            ClarifyingQuestion(
                field="location",
                question="Which city or metro area should I search?",
                why="Pay, demand and competition vary a lot by location.",
            )
        )
    elif location_l in BROAD_LOCATIONS:
        questions.append(
            ClarifyingQuestion(
                field="location",
                question=f"Which city or metro area in {location} should I focus on?",
                why=f"'{location}' is too broad for a comparable market sample.",
            )
        )

    return questions[:3]


def parse_title_variants(raw: str, limit: int = 5) -> list[str]:
    """Turn a comma/newline separated form field into clean, unique titles."""

    seen: set[str] = set()
    titles: list[str] = []
    for chunk in re.split(r"[,\n;]+", raw or ""):
        title = " ".join(chunk.split())
        key = title.lower()
        if title and key not in seen:
            seen.add(key)
            titles.append(title)
    return titles[:limit]


def title_variants(role: str, seniority: str | None = None) -> list[str]:
    role_l = (role or "").lower()
    variants: list[str] = []

    rules: list[tuple[set[str], list[str]]] = [
        (
            {"data", "analyst"},
            ["data analyst", "business analyst", "analytics analyst", "bi analyst"],
        ),
        (
            {"business", "analyst"},
            ["business analyst", "data analyst", "systems analyst"],
        ),
        (
            {"data", "engineer"},
            ["data engineer", "analytics engineer", "etl developer"],
        ),
        (
            {"machine", "learning"},
            ["machine learning engineer", "ml engineer", "ai engineer"],
        ),
        ({"backend"}, ["backend engineer", "software engineer", "backend developer"]),
        (
            {"frontend"},
            ["frontend engineer", "software engineer", "frontend developer"],
        ),
        (
            {"full", "stack"},
            ["full stack engineer", "software engineer", "full stack developer"],
        ),
        (
            {"devops"},
            ["devops engineer", "site reliability engineer", "platform engineer"],
        ),
        ({"civil"}, ["civil engineer", "site engineer", "structural engineer"]),
        (
            {"mechanical"},
            ["mechanical engineer", "design engineer", "product engineer"],
        ),
        (
            {"electrical"},
            ["electrical engineer", "hardware engineer", "electronics engineer"],
        ),
    ]
    for keywords, rule_variants in rules:
        if keywords.issubset(set(tokenize(role_l))):
            variants.extend(rule_variants)
            break

    base = " ".join(role.split()) or "the role"
    if not variants:
        variants = [base.lower(), f"senior {base.lower()}"]

    if seniority:
        seniority_l = seniority.lower()
        if seniority_l in {"senior", "lead", "principal", "staff"}:
            variants = [f"{seniority_l} {v}" for v in variants[:2]] + variants
        elif seniority_l in {"junior", "entry", "graduate"}:
            variants = variants + [f"{seniority_l} {base.lower()}"]

    seen: list[str] = []
    for variant in variants:
        clean = re.sub(r"\s+", " ", variant).strip()
        if clean and clean not in seen:
            seen.append(clean)
    return seen[:5]


def build_search_plan(
    request: HiringRequest, default_country: str = "us", target: int = 40
) -> SearchPlan:
    country = detect_country(request.location, default_country)
    variants = title_variants(request.role, request.seniority)
    return SearchPlan(
        title_variants=variants,
        location=request.location,
        country=country,
        days_old=30,
        target_postings=target,
        rationale=(
            f"Search {', '.join(variants[:3])} in {request.location} over the last 30 days, "
            f"aiming for about {target} relevant postings."
        ),
    )


def broaden_plan(plan: SearchPlan, attempt: int) -> SearchPlan:
    """Widen dates, add title variants and, on the last try, widen the geography."""

    if attempt <= 1:
        days = min(60, plan.days_old * 2)
        variants = plan.title_variants + [f"remote {plan.title_variants[0]}"]
        location = plan.location
        reason = "Doubled the date window and added a remote title variant."
    else:
        days = 90
        variants = plan.title_variants + [
            f"remote {plan.title_variants[0]}",
            plan.title_variants[0].split()[-1],
        ]
        location = (
            "Remote"
            if plan.location.lower() not in {"remote", "anywhere"}
            else plan.location
        )
        reason = "Expanded to 90 days and widened the location to remote/country-level."

    cleaned: list[str] = []
    for variant in variants:
        if variant and variant not in cleaned:
            cleaned.append(variant)

    return plan.model_copy(
        update={
            "title_variants": cleaned[:6],
            "days_old": days,
            "location": location,
            "rationale": f"{plan.rationale} Broadened ({reason})",
        }
    )


def normalize_location_key(location: str) -> str:
    text = (location or "").lower()
    text = re.sub(r"\b(tx|texas|ka|karnataka|in|india|us|usa)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _normalize_company(company: str) -> str:
    text = (company or "").lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(
        r"\b(inc|llc|ltd|limited|pvt|private|corp|corporation|gmbh|plc|co)\b", " ", text
    )
    return " ".join(text.split())


def postings_key(posting: JobPosting) -> str:
    title = re.sub(r"[^a-z0-9]+", " ", posting.title.lower()).strip()
    company = _normalize_company(posting.company)
    location = normalize_location_key(posting.location)
    return f"{title}|{company}|{location}"


def dedupe_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    """Keep one posting per (title, employer, location), preferring richer records."""

    chosen: dict[str, JobPosting] = {}
    for posting in postings:
        key = postings_key(posting)
        current = chosen.get(key)
        if current is None:
            chosen[key] = posting
            continue
        current_score = (
            int(current.salary_min is not None or current.salary_max is not None),
            len(current.description or ""),
            current.created or datetime.min.replace(tzinfo=UTC),
        )
        new_score = (
            int(posting.salary_min is not None or posting.salary_max is not None),
            len(posting.description or ""),
            posting.created or datetime.min.replace(tzinfo=UTC),
        )
        if new_score > current_score:
            chosen[key] = posting
    return list(chosen.values())


def filter_relevant(
    postings: Sequence[JobPosting], plan: SearchPlan
) -> list[JobPosting]:
    target_tokens: set[str] = set()
    for variant in plan.title_variants:
        target_tokens |= meaningful_tokens(variant)
    target_tokens -= GENERIC_ROLE_TOKENS
    if not target_tokens:
        target_tokens = meaningful_tokens(" ".join(plan.title_variants))

    scored: list[tuple[int, JobPosting]] = []
    for posting in postings:
        title_tokens = meaningful_tokens(posting.title)
        score = len(title_tokens & target_tokens)
        if score:
            scored.append((score, posting))

    if scored:
        scored.sort(
            key=lambda item: (
                item[0],
                item[1].created or datetime.min.replace(tzinfo=UTC),
            ),
            reverse=True,
        )
        return [posting for _, posting in scored]

    # No title match. Fall back to the description before giving up, but never
    # treat a loosely related API result as evidence: a thin brief is better
    # than confident garbage.
    text_scored: list[tuple[int, JobPosting]] = []
    for posting in postings:
        score = len(meaningful_tokens(posting.text) & target_tokens)
        if score:
            text_scored.append((score, posting))
    text_scored.sort(
        key=lambda item: (
            item[0],
            item[1].created or datetime.min.replace(tzinfo=UTC),
        ),
        reverse=True,
    )
    return [posting for _, posting in text_scored]


def annualize_salary(value: float, period: str) -> float | None:
    if value is None:
        return None
    multipliers = {"year": 1.0, "month": 12.0, "day": 260.0, "hour": 2080.0}
    multiplier = multipliers.get((period or "unknown").lower())
    if multiplier is None:
        return None
    return float(value) * multiplier


def convert_currency(
    amount: float, from_currency: str, to_currency: str
) -> float | None:
    from_rate = USD_PER_UNIT.get((from_currency or "").upper())
    to_rate = USD_PER_UNIT.get((to_currency or "").upper())
    if not from_rate or not to_rate:
        return None
    return amount * from_rate / to_rate


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def salary_stats(postings: Sequence[JobPosting], report_currency: str) -> SalaryStats:
    """Compute pay from disclosed salaries; use predicted pay only as a labelled fallback.

    Disclosed and predicted salaries are never mixed: a predicted band must not look
    like evidence that employers published pay.
    """

    report_currency = (report_currency or "USD").upper()
    disclosed_values: list[float] = []
    predicted_values: list[float] = []
    disclosed_converted: set[str] = set()
    predicted_converted: set[str] = set()

    for posting in postings:
        low = posting.salary_min
        high = posting.salary_max
        if low is None and high is None:
            continue
        if (
            posting.salary_currency
            and posting.salary_currency.upper() not in USD_PER_UNIT
        ):
            continue
        period = posting.salary_period
        if period == "unknown":
            continue
        low_annual = annualize_salary(low, period) if low is not None else None
        high_annual = annualize_salary(high, period) if high is not None else None
        candidates = [value for value in (low_annual, high_annual) if value is not None]
        if not candidates:
            continue
        midpoint = sum(candidates) / len(candidates)
        source_currency = (posting.salary_currency or report_currency).upper()
        converted_value = convert_currency(midpoint, source_currency, report_currency)
        if converted_value is None:
            continue

        if posting.salary_is_predicted:
            predicted_values.append(converted_value)
            if source_currency != report_currency:
                predicted_converted.add(source_currency)
        else:
            disclosed_values.append(converted_value)
            if source_currency != report_currency:
                disclosed_converted.add(source_currency)

    total = len(postings)
    if disclosed_values:
        basis = "disclosed"
        values = disclosed_values
        converted = disclosed_converted
    elif predicted_values:
        basis = "predicted"
        values = predicted_values
        converted = predicted_converted
    else:
        basis = "none"
        values = []
        converted = set()

    disclosed = len(disclosed_values)
    predicted = len(predicted_values)
    stats = SalaryStats(
        currency=report_currency,
        period="year",
        basis=basis,
        disclosed_count=disclosed,
        disclosed_share=(disclosed / total) if total else 0.0,
        predicted_count=predicted,
        predicted_share=(predicted / total) if total else 0.0,
        converted_currencies=sorted(converted),
    )
    if values:
        stats.median = percentile(values, 0.5)
        stats.p25 = percentile(values, 0.25)
        stats.p75 = percentile(values, 0.75)
    return stats


def extract_skills(postings: Sequence[JobPosting]) -> SkillStats:
    counts: Counter[str] = Counter()
    with_skills = 0
    for posting in postings:
        text = f"{posting.title} {posting.description}"
        found = {
            name for name, pattern in _COMPILED_SKILLS.items() if pattern.search(text)
        }
        if found:
            with_skills += 1
            counts.update(found)

    total = len(postings)
    top = [
        SkillCount(skill=name, postings=count, share=(count / total) if total else 0.0)
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
            :10
        ]
    ]
    return SkillStats(postings_with_skills=with_skills, top_skills=top)


def demand_stats(postings: Sequence[JobPosting]) -> DemandStats:
    total = len(postings)
    if not total:
        return DemandStats()

    employer_counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    recent = 0
    dated = 0
    senior = 0
    cutoff = datetime.now(UTC) - timedelta(days=30)

    for posting in postings:
        key = _normalize_company(posting.company) or "unknown employer"
        employer_counts[key] += 1
        display_names.setdefault(key, posting.company or "Unknown employer")
        if posting.created:
            dated += 1
            created = posting.created
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            if created >= cutoff:
                recent += 1
        if {"senior", "sr", "lead", "principal", "staff", "head", "director"} & set(
            tokenize(posting.title)
        ):
            senior += 1

    top = employer_counts.most_common(5)
    top3 = sum(count for _, count in employer_counts.most_common(3))
    return DemandStats(
        postings=total,
        unique_employers=len(employer_counts),
        recent_share=(recent / dated) if dated else None,
        top_employers=[
            EmployerCount(name=display_names[key], postings=count) for key, count in top
        ],
        top3_employer_share=(top3 / total) if total else None,
        senior_share=(senior / total) if total else None,
    )


def compute_market_stats(
    postings: Sequence[JobPosting],
    report_currency: str,
    batch_size: int = 40,
) -> MarketStats:
    stats = MarketStats(
        postings_analysed=len(postings),
        demand=demand_stats(postings),
        compensation=salary_stats(postings, report_currency),
        skills=extract_skills(postings),
        batches=max(1, (len(postings) + batch_size - 1) // batch_size),
    )
    return stats


def confidence_for(evidence: int) -> str:
    if evidence >= HIGH_EVIDENCE:
        return "High"
    if evidence >= MEDIUM_EVIDENCE:
        return "Medium"
    return "Low"


def _fmt_money(value: float | None, currency: str) -> str:
    if value is None:
        return "n/a"
    return f"{currency} {value:,.0f}"


def deterministic_insights(stats: MarketStats, min_postings: int) -> list[Insight]:
    total = stats.postings_analysed
    demand = stats.demand
    comp = stats.compensation
    skills = stats.skills
    insights: list[Insight] = []

    if total:
        recent = (
            f"{demand.recent_share:.0%}"
            if demand.recent_share is not None
            else "unknown"
        )
        top_employer = demand.top_employers[0].name if demand.top_employers else "n/a"
        insights.append(
            Insight(
                dimension="Demand",
                text=(
                    f"{total} relevant postings across {demand.unique_employers} employers; "
                    f"{recent} of dated postings are from the last 30 days. "
                    f"Largest single employer: {top_employer}."
                ),
                confidence=confidence_for(total),
                evidence_count=total,
            )
        )

    if comp.disclosed_count:
        insights.append(
            Insight(
                dimension="Compensation",
                text=(
                    f"Disclosed pay has a median of {_fmt_money(comp.median, comp.currency)} per year "
                    f"(middle 50%: {_fmt_money(comp.p25, comp.currency)} to {_fmt_money(comp.p75, comp.currency)}). "
                    f"{comp.disclosed_share:.0%} of postings disclose pay."
                ),
                confidence=confidence_for(comp.disclosed_count),
                evidence_count=comp.disclosed_count,
            )
        )
    elif comp.predicted_count:
        insights.append(
            Insight(
                dimension="Compensation",
                text=(
                    f"No postings disclosed pay. Adzuna predicted salaries suggest a median of "
                    f"{_fmt_money(comp.median, comp.currency)} per year (middle 50%: "
                    f"{_fmt_money(comp.p25, comp.currency)} to {_fmt_money(comp.p75, comp.currency)}) "
                    f"across {comp.predicted_count} postings; treat this band as directional only."
                ),
                confidence="Low",
                evidence_count=comp.predicted_count,
            )
        )
    else:
        insights.append(
            Insight(
                dimension="Compensation",
                text="No postings disclosed or predicted usable salary data, so no pay range can be reported.",
                confidence="Low",
                evidence_count=0,
            )
        )

    if skills.top_skills:
        top_text = ", ".join(
            f"{item.skill} ({item.postings})" for item in skills.top_skills[:5]
        )
        insights.append(
            Insight(
                dimension="Skills",
                text=f"Most requested skills by posting count: {top_text}.",
                confidence=confidence_for(skills.postings_with_skills),
                evidence_count=skills.postings_with_skills,
            )
        )

    if total:
        top3 = demand.top3_employer_share or 0.0
        senior = demand.senior_share or 0.0
        insights.append(
            Insight(
                dimension="Competition",
                text=(
                    f"The top three employers account for {top3:.0%} of postings; "
                    f"{senior:.0%} of titles are senior/lead level."
                ),
                confidence=confidence_for(total),
                evidence_count=total,
            )
        )

    if total and comp.disclosed_share < 0.5:
        if comp.basis == "predicted":
            text = (
                f"Only {comp.disclosed_share:.0%} of postings disclose pay; the salary band uses "
                f"{comp.predicted_count} Adzuna-predicted salaries and is directional, not disclosed evidence."
            )
            confidence = "Low"
            evidence = comp.predicted_count
        elif comp.basis == "disclosed":
            text = (
                f"Only {comp.disclosed_share:.0%} of postings disclose pay, so the salary band is "
                "directional rather than a precise benchmark."
            )
            confidence = "Low" if comp.disclosed_count < MEDIUM_EVIDENCE else "Medium"
            evidence = comp.disclosed_count
        else:
            text = (
                f"Only {comp.disclosed_share:.0%} of postings disclose pay, and no predicted "
                "salaries were available, so no salary band is reported."
            )
            confidence = "Low"
            evidence = 0
        insights.append(
            Insight(
                dimension="Data quality",
                text=text,
                confidence=confidence,
                evidence_count=evidence,
            )
        )

    if total < min_postings:
        insights.append(
            Insight(
                dimension="Data quality",
                text=(
                    f"Thin evidence: only {total} relevant postings were found after broadening. "
                    "Treat all findings as directional."
                ),
                confidence="Low",
                evidence_count=total,
            )
        )

    return insights


def hiring_outlook(stats: MarketStats) -> tuple[str, str]:
    total = stats.postings_analysed
    demand = stats.demand
    concentration = demand.top3_employer_share or 0.0
    senior = demand.senior_share or 0.0

    if total < 8:
        return (
            "Hard to fill",
            f"Only {total} relevant postings were found, so the local pipeline looks thin and sourcing may take longer.",
        )
    if concentration >= 0.55 or (concentration >= 0.4 and senior >= 0.3):
        return (
            "Hard to fill",
            (
                f"The top three employers own {concentration:.0%} of postings and {senior:.0%} of titles are "
                "senior, which points to a narrow, contested talent pool."
            ),
        )
    if total >= 20 and demand.unique_employers >= 8:
        return (
            "Competitive",
            (
                f"{total} postings from {demand.unique_employers} employers means plenty of choice for candidates; "
                "pay and ad quality will decide outcomes."
            ),
        )
    return (
        "Favourable",
        (
            f"Demand is steady ({total} postings across {demand.unique_employers} employers) without heavy "
            "employer concentration, so a standard, well-written offer should be competitive."
        ),
    )


def nice_round(value: float | None) -> float | None:
    if value is None:
        return None
    if value >= 1_000_000:
        step = 50_000
    elif value >= 100_000:
        step = 5_000
    elif value >= 10_000:
        step = 500
    else:
        step = 100
    return float(round(value / step) * step)


def recommended_title(request: HiringRequest) -> str:
    base = " ".join(request.role.split()).title()
    if request.seniority and request.seniority.lower() not in base.lower():
        return f"{request.seniority.title()} {base}"
    return base


def deterministic_recommendation(
    stats: MarketStats, request: HiringRequest
) -> Recommendation:
    comp = stats.compensation
    top_skills = [item.skill for item in stats.skills.top_skills[:5]]
    if comp.median is not None and comp.basis == "predicted":
        low = nice_round(comp.p25 if comp.p25 is not None else comp.median * 0.9)
        high = nice_round(comp.p75 if comp.p75 is not None else comp.median * 1.1)
        note = (
            f"No postings disclosed pay; band is from {comp.predicted_count} Adzuna-predicted "
            "salaries and is directional."
        )
    elif comp.median is not None:
        low = nice_round(comp.p25 if comp.p25 is not None else comp.median * 0.9)
        high = nice_round(comp.p75 if comp.p75 is not None else comp.median * 1.1)
        note = f"Band is the observed middle 50% of {comp.disclosed_count} disclosed salaries."
    else:
        low = high = None
        note = "Not enough disclosed or predicted salaries to recommend a band; collect pay expectations directly."
    return Recommendation(
        job_title=recommended_title(request),
        salary_band_low=low,
        salary_band_high=high,
        currency=comp.currency,
        period="year",
        salary_basis=comp.basis,
        top_skills=top_skills,
        note=note,
    )


def deterministic_summary(stats: MarketStats, request: HiringRequest) -> str:
    total = stats.postings_analysed
    comp = stats.compensation
    top = (
        ", ".join(item.skill for item in stats.skills.top_skills[:3])
        or "no dominant skill"
    )
    if comp.median is None:
        pay = "little disclosed or predicted pay"
    elif comp.basis == "predicted":
        pay = (
            f"no disclosed pay and a directional predicted median of "
            f"{_fmt_money(comp.median, comp.currency)}"
        )
    else:
        pay = f"a disclosed median of {_fmt_money(comp.median, comp.currency)}"
    return (
        f"I found {total} relevant postings for {request.role} in {request.location}, with {pay}. "
        f"Employers most often ask for {top}. "
        f"Competition looks {'thin' if total < 8 else 'active but workable'} based on posting volume and employer spread."
    )


def chunked(items: Sequence[JobPosting], size: int) -> list[list[JobPosting]]:
    size = max(1, size)
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


def pretty_confidence_note(insights: Sequence[Insight]) -> str:
    high = sum(1 for insight in insights if insight.confidence == "High")
    return (
        f"{high}/{len(insights)} insights are high confidence."
        if insights
        else "No insights."
    )


def render_markdown(brief) -> str:
    """Render the brief as readable Markdown (the JSON remains the source of truth)."""

    lines: list[str] = []
    lines.append(f"# Talent market brief: {brief.role} in {brief.location}")
    lines.append("")
    lines.append(
        f"*Generated {brief.generated_at} Â· {brief.evidence_postings} relevant postings analysed*"
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(brief.summary)
    lines.append("")
    lines.append("## Hiring outlook")
    lines.append("")
    lines.append(f"**{brief.hiring_outlook}** â€” {brief.outlook_reason}")
    lines.append("")
    lines.append("## Insights")
    lines.append("")
    lines.append("| Confidence | Dimension | Finding | Postings |")
    lines.append("| --- | --- | --- | --- |")
    for insight in brief.insights:
        text = insight.text.replace("|", "/")
        lines.append(
            f"| {insight.confidence} | {insight.dimension} | {text} | {insight.evidence_count} |"
        )
    lines.append("")
    lines.append("## Recommendations")
    lines.append("")
    rec = brief.recommendations
    lines.append(f"- **Suggested title:** {rec.job_title}")
    if rec.salary_band_low is not None and rec.salary_band_high is not None:
        basis_label = " (predicted)" if rec.salary_basis == "predicted" else ""
        lines.append(
            f"- **Salary band:** {rec.currency} {rec.salary_band_low:,.0f} to "
            f"{rec.salary_band_high:,.0f} per {rec.period}{basis_label}"
        )
    else:
        lines.append(
            "- **Salary band:** insufficient disclosed or predicted salary data to recommend one"
        )
    if rec.top_skills:
        lines.append(
            f"- **Lead the job description with:** {', '.join(rec.top_skills)}"
        )
    if rec.note:
        lines.append(f"- {rec.note}")
    lines.append("")
    lines.append("## Run notes")
    lines.append("")
    notes = brief.run_notes
    if notes.questions_asked:
        lines.append("**Questions asked**")
        lines.append("")
        for question, answer in zip(notes.questions_asked, notes.answers):
            lines.append(f"- {question} â€” *{answer}*")
        lines.append("")
    else:
        lines.append("No clarifying questions were needed.")
        lines.append("")
    fallback = " (fallback: synthetic fixture)" if notes.fallback_used else ""
    lines.append(
        f"- Provider: `{notes.provider}`{fallback}; LLM used: {notes.llm_used}"
    )
    lines.append(
        f"- Postings fetched: {notes.postings_fetched}; after dedupe: {notes.postings_after_dedupe}; analysed: {notes.postings_analysed}"
    )
    lines.append(f"- Broadened search: {'yes' if notes.broadening_used else 'no'}")
    for search in notes.searches:
        lines.append(
            f"- Attempt {search.attempt + 1}: {', '.join(search.titles)} near {search.location} "
            f"({search.days_old} days) â†’ {search.fetched} fetched, {search.relevant} relevant"
        )
    if notes.assumptions:
        lines.append("")
        lines.append("**Assumptions**")
        lines.append("")
        for assumption in notes.assumptions:
            lines.append(f"- {assumption}")
    if notes.warnings:
        lines.append("")
        lines.append("**Warnings**")
        lines.append("")
        for warning in notes.warnings:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def build_run_notes(
    *,
    questions: Sequence[str],
    answers: Sequence[str],
    searches,
    fetched: int,
    after_dedupe: int,
    analysed: int,
    broadened: bool,
    fallback_used: bool,
    assumptions: Sequence[str],
    warnings: Sequence[str],
    provider: str,
    llm_used: bool,
) -> RunNotes:
    return RunNotes(
        questions_asked=list(questions),
        answers=list(answers),
        searches=list(searches),
        postings_fetched=fetched,
        postings_after_dedupe=after_dedupe,
        postings_analysed=analysed,
        broadening_used=broadened,
        fallback_used=fallback_used,
        assumptions=list(assumptions),
        warnings=list(warnings),
        provider=provider,
        llm_used=llm_used,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    )
