# Talent Market Scout — one-page write-up

## Architecture

The agent is an explicit LangGraph `StateGraph` with twelve nodes and explicit conditional edges. I chose graph nodes over a single agent executor because the two
decisions the task cares about — clarify or skip, fetch again or continue — are easier
to reason about, test and explain as edges than as prompt instructions.

```mermaid
flowchart TD
    S([START]) --> LP[load_preferences<br/>Store]
    LP --> I[intake]
    I -->|ambiguous| C[clarify<br/>interrupt: 1-3 questions]
    I -->|clear| P[plan_search]
    C -->|Command resume=answers| P
    P -->|approval enabled| A[approve_plan<br/>interrupt: approve/edit]
    P -->|default| F[fetch_postings<br/>model tool calls]
    A --> F
    F --> AS[assess_sufficiency]
    AS -->|too few and retries left| B[broaden_search]
    B --> F
    AS -->|enough or retries used| M[market_stats]
    M -->|LLM on| AB[analyze_batch xN<br/>Send fan-out]
    M -->|LLM off| W[write_brief]
    AB --> W
    W --> SP[save_preferences]
    SP --> E([END])
```

ASCII fallback for Google Docs/PDF:

```text
START
  → load_preferences
  → intake
      ├─ ambiguous → clarify (interrupt) ─┐
      └─ clear ────────────────────────────┤
                                          ▼
                                    plan_search
                                          │
                              (optional approve_plan pause)
                                          ▼
                                   fetch_postings
                                          ▼
                                 assess_sufficiency
                     ┌────────────────────┴────────────────────┐
          too few & retries left                  enough / retries used
                     ▼                                         ▼
              broaden_search                             market_stats
                     │                              ┌────────┴────────┐
                     └──→ fetch_postings            ▼                 ▼
                                             write_brief ← analyze_batch ×N
                                                   │          (Send fan-out)
                                                   ▼
                                            save_preferences → END
```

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
parsing prose. `MarketBrief` is written as JSON and rendered to Markdown. Confidence is
volume-based and explained in the README: 15+ supporting postings is High, 5–14 Medium,
under 5 Low. The hiring outlook uses fixed thresholds, so the same evidence cannot be
described two different ways.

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

- **Synthetic samples and fallback.** The two bundled runs use the fixture provider
  because no keys were available here. The UI has no provider switch: if the live Adzuna
  fetch fails or returns nothing, the agent falls back to the same fixture data, marks
  the brief and run notes as a fallback, and never labels synthetic figures as live
  market evidence.
- **Salary blindness.** Only structured salary fields are used. Postings that mention
  pay in prose are counted as non-disclosing, which can understate disclosure and skew
  the band. When nothing is disclosed, an Adzuna-predicted band is shown as a labelled
  fallback and is always Low confidence; it is never mixed with disclosed pay. Hourly
  conversions assume 2,080 hours; static FX rates are approximate.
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
bands to regression-test prompt and threshold changes. The Streamlit UI is already
deployed on Fly.io in fixture mode; the remaining step is recording the walkthrough
against a live Adzuna run.

