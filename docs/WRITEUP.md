# Talent Market Scout — one-page write-up

## Architecture

The agent is an explicit LangGraph `StateGraph` with twelve nodes and explicit conditional edges. I chose graph nodes over a single agent executor because the two
decisions the task cares about — clarify or skip, fetch again or continue — are easier
to reason about, test and explain as edges than as prompt instructions.

The flow is: `load_preferences → intake → (clarify) → plan_search → (approve_plan) →
fetch_postings → assess_sufficiency → (broaden_search → fetch_postings)* →
market_stats → (analyze_batch × N via Send) → write_brief → save_preferences`.

`ScoutState` is a typed `TypedDict`. Inputs and outputs (`HiringRequest`, `SearchPlan`,
`JobPosting`, `MarketStats`, `MarketBrief`) are Pydantic models. Reducers are used only
where necessary: `postings` merges and dedupes across broadening attempts, `insights`
merges deterministic and per-batch LLM findings, and notes/warnings accumulate.
`MemorySaver` checkpoints the thread.

The jobs API is a LangChain `@tool` (`search_jobs`) built with the configured provider.
When an LLM is available, `fetch_postings` binds the tool to the model, lets the model
choose title/location/date arguments, executes its calls, and falls back to the search
plan if the model makes no calls or the calls fail. This keeps the model in charge
without making the graph depend on it.

The brief is produced through Pydantic schemas (`BriefDraft` → `MarketBrief`), never by
parsing prose. `MarketBrief` is written as JSON and rendered to Markdown.

## Human-in-the-loop

The clarification pause is its own node. Ambiguity is detected deterministically:
single generic titles (`Engineer`, `Analyst`) and state/country-level locations trigger
1–3 questions; an LLM only rewrites the wording when one is configured. The node calls
`interrupt()` with structured questions. The runner prints them, collects answers, and
resumes on the same checkpoint thread with `Command(resume=answers)`. Answers are mapped
back to role/location/details, so the original request is updated rather than discarded.
If the user gives a vague answer, the original value is kept and the assumption is
recorded in the run notes.

A second opt-in pause (`ENABLE_PLAN_APPROVAL=true`) lets the user approve or edit the
search plan before fetching. Both the CLI and the Streamlit UI handle both pauses; the
graph itself is unchanged.

## Failure modes

- **Synthetic samples.** The two bundled runs use the fixture provider because no keys
  were available here. They exercise the same graph and analysis code, but their pay
  numbers are illustrative, not live market evidence. This is stated in the README and
  in every sample's run notes.
- **Salary blindness.** Only structured salary fields are used. Postings that mention
  pay in prose are counted as non-disclosing, which can understate disclosure and skew
  the band. Hourly conversions assume 2,080 hours; static FX rates are approximate.
- **Thin markets.** When Adzuna returns few relevant postings, two broadenings may not
  be enough. The brief then reports low confidence, but the outlook can only be as good
  as the sample. Very niche roles may fetch adjacent titles that pass the title filter
  without being true matches.
- **Skill dictionary bias.** Alias merging is reliable, but the curated dictionary
  misses uncommon tools and counts skills mentioned in boilerplate equally with skills
  in requirements.
- **LLM narrative drift.** Batch insights are constrained and their evidence count and
  confidence are recomputed, but the prose itself is not fact-checked. A model could
  still phrase a qualitative claim too strongly. Numbers in the brief are deterministic,
  which limits the damage.
- **State coverage.** `MemorySaver` and `InMemoryStore` are process-local, and the
  title-based relevance filter is a heuristic, not semantic matching.

## What's next

With more time I would add a persistent checkpointer and Store (Postgres) so paused runs
and user preferences survive restarts; salary extraction from free text with an
LLM-assisted parser plus a proper FX source; embedding-based relevance and dedupe;
per-insight links back to the exact posting IDs; a second, deliberately different jobs
provider for cross-checking; and an evaluation set of hiring requests with expected
bands to regression-test prompt and threshold changes. I would also deploy the Streamlit
UI and record the walkthrough against a live Adzuna run.

