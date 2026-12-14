# Talent Market Scout

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills employers ask
for, and how hard the role will be to hire.

It is an explicit `StateGraph` — not a wrapper around an off-the-shelf labour-market
product. A real jobs API (Adzuna) is exposed as a LangChain tool that the model calls,
the agent pauses with `interrupt()` to ask 1–3 clarifying questions, resumes from a
checkpointer, broadens the search when postings are thin, and writes the brief through
Pydantic models rather than parsing free text.

## Contents

- [Live demo](#live-demo)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [State](#state)
- [Human-in-the-loop](#human-in-the-loop)
- [How numbers are produced](#how-numbers-are-produced)
- [Setup](#setup)
- [Run it](#run-it)
- [Configuration](#configuration)
- [Samples](#samples)
- [Tests](#tests)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Known limitations](#known-limitations)
- [Write-up](#write-up)

## Live demo

**https://kumudzimal-talent-scout.fly.dev/**

The hosted Streamlit app uses the **live Adzuna API** (credentials stored as encrypted
Fly secrets) with the deterministic brief writer, so you can try the pauses, graph and
real postings without an LLM key. Add an LLM key as described in
[Deploy your own copy](#deploy-your-own-copy) for LLM-written narratives.

There is no provider selector in the UI. If Adzuna credentials are missing or the live
fetch returns no usable postings, the agent automatically falls back to the bundled
synthetic fixtures and labels the brief and run notes as a fallback; it never presents
synthetic numbers as live market evidence.

## What it does

Input:

```text
Role: Data Analyst
Location: Bangalore
Details: (optional)
```

Output: `brief.json` and `brief.md` containing a summary, confidence-tagged insights,
recommendations (title, salary band, skills to lead the job description with), one
hiring outlook (`Favourable` / `Competitive` / `Hard to fill`) and run notes with the
questions asked, postings analysed, search attempts and assumptions.

The graph implements the two routing decisions explicitly:

1. **Is the request clear?** If not, pause and ask. `Engineer, Texas` pauses; `Data
   Analyst, Bangalore` does not.
2. **Are there enough postings?** If not, broaden (date window, title variants, then
   geography) at most twice, then continue and say the evidence is thin.

## Architecture

```mermaid
flowchart TD
    START([START]) --> P[load_preferences<br/>LangGraph Store]
    P --> I[intake<br/>validate + ambiguity check]
    I -->|ambiguous| C[clarify<br/>interrupt: 1-3 questions]
    I -->|clear| PL[plan_search]
    C -->|Command resume=answers| PL
    PL -->|ENABLE_PLAN_APPROVAL=true| A[approve_plan<br/>interrupt: approve/edit]
    PL -->|default| F[fetch_postings<br/>model chooses tool calls]
    A --> F
    F --> AS[assess_sufficiency]
    AS -->|too few AND retries left| B[broaden_search]
    B --> F
    AS -->|enough OR retries used| MS[market_stats<br/>deterministic numbers]
    MS -->|LLM on and postings exist| AB[analyze_batch xN<br/>LangGraph Send fan-out]
    MS -->|LLM off or no postings| WB[write_brief]
    AB --> WB
    WB --> SP[save_preferences]
    SP --> END([END])
```

The same graph exported directly from the compiled `StateGraph` is in
[docs/architecture.png](docs/architecture.png); regenerate it with
`python scripts/export_graph.py`.

The code is split so each part can be explained on its own:

| File | Responsibility |
| --- | --- |
| `talent_scout/state.py` | Typed `ScoutState`, reducers for postings, insights and notes |
| `talent_scout/nodes.py` | One method per graph node, including both interrupts |
| `talent_scout/graph.py` | Nodes, conditional edges, `MemorySaver` checkpointer, Store |
| `talent_scout/providers.py` | Adzuna client, fixture provider, `@tool` search tool |
| `talent_scout/analysis.py` | Dedupe, salary normalisation, skills, percentiles, outlook |
| `talent_scout/llm.py` | Model construction, structured output, retries, fallback model |
| `talent_scout/schemas.py` | Pydantic models for state, tool output and the brief |
| `talent_scout/runner.py` | Pause/resume loop, CLI, output files |
| `app.py` | Optional Streamlit UI that handles the pauses |

## State

`ScoutState` is a `TypedDict` with the fields below. Reducers are used only where a
node can run more than once:

| Field | Type | Why it exists |
| --- | --- | --- |
| `request` | `HiringRequest` | Role, location, details, seniority, mode, currency |
| `user_id` | `str` | Key for long-term preference memory |
| `needs_clarification` | `bool` | Routing decision 1 |
| `clarifying_questions` | `list[ClarifyingQuestion]` | Payload for the interrupt |
| `clarifications` | `list[QuestionAnswer]` | Audit trail used in run notes |
| `plan` | `SearchPlan` | Title variants, location, country, days old, target |
| `search_attempts` | `int` | Counts broadenings (max 2) |
| `postings` | `list[JobPosting]` (merged + deduped) | Evidence from every attempt |
| `relevant_postings` | `list[JobPosting]` | Title-filtered evidence for the brief |
| `raw_fetched` | `int` (sum) | Run-note count before cross-attempt dedupe |
| `attempts` | `list[SearchAttempt]` (append) | Per-attempt audit trail |
| `needs_broadening` | `bool` | Routing decision 2 |
| `stats` | `MarketStats` | Deterministic demand, pay and skill numbers |
| `insights` | `list[Insight]` (append) | Deterministic findings |
| `llm_insights` | `list[Insight]` (append) | Per-batch LLM findings |
| `brief` | `MarketBrief` | Final structured output |
| `assumptions`, `warnings`, `errors` | `list[str]` (append) | Honest run notes |

## Human-in-the-loop

The clarification pause is a dedicated node:

```python
resume_value = interrupt({"type": "clarify", "questions": [...]})
```

The graph is compiled with `MemorySaver`. The runner invokes it with a fixed
`thread_id`, sees `__interrupt__` in the returned state, asks the user, and resumes on
the same thread:

```python
state = app.invoke(initial_state(...), config)
while state.get("__interrupt__"):
    payload = state["__interrupt__"][0].value
    state = app.invoke(Command(resume=answer), config)
```

Because the checkpointer restores state at the interrupt, the graph resumes at the same
point; earlier nodes are not re-run. `ENABLE_PLAN_APPROVAL=true` adds a second pause
that lets the user approve or edit the plan before anything is fetched. The Streamlit
UI handles both pauses.

The Store remembers the reporting currency and last location per `user_id` across runs
within the process (`load_preferences` / `save_preferences`). Point it at a database
store for cross-process persistence.

## How numbers are produced

- Postings are normalised into `JobPosting`, deduplicated on normalised
  title + employer + location, preferring records with salary and richer descriptions.
- Salaries are annualised (hour × 2080, month × 12, day × 260) and mixed currencies
  are converted with static approximate rates. Disclosed and predicted salaries are
  never mixed: disclosed pay is always preferred, and an Adzuna-predicted band is used
  only when no posting discloses pay. Predicted bands are labelled and always `Low`
  confidence; the disclosed-pay share stays the true share.
- **Confidence thresholds:** a finding backed by 15+ postings is `High` (counts and
  medians are reasonably stable), 5-14 is `Medium` (partial/noisy), and fewer than 5 is
  `Low` (directional only). Compensation counts disclosed postings, or predicted
  postings when the labelled fallback is used.
- **Hiring outlook rules:** fewer than 8 relevant postings is `Hard to fill`; a top-three
  employer share of 55%+ (or 40%+ with 30%+ senior titles) is `Hard to fill`; 20+
  postings across 8+ employers is `Competitive`; otherwise it is `Favourable`.
- Skills are counted once per posting using a curated alias dictionary, so
  `Postgres` / `PostgreSQL` and `K8s` / `Kubernetes` merge.
- Demand, recency, employer concentration and senior-title share are computed directly
  from the retrieved postings.
- The LLM writes narrative around these numbers; it is not asked to compute them. If
  the LLM returns malformed structured output, the node retries once, optionally tries
  `LLM_FALLBACK_MODEL`, then falls back to deterministic text. The graph still
  completes.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

- **Live jobs data:** create a free Adzuna key at <https://developer.adzuna.com/> and
  set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`. Set `JOBS_PROVIDER=adzuna`.
- **LLM:** set `OPENAI_API_KEY` and optionally `LLM_MODEL`. Any OpenAI-compatible
  endpoint works via `LLM_BASE_URL` (Azure, OpenRouter, Groq, local vLLM, ...).
- **No keys?** Leave `JOBS_PROVIDER=fixture` and `LLM_PROVIDER=none`; the agent runs
  end-to-end with deterministic analysis over the bundled synthetic dataset.

Never commit `.env`; only `.env.example` is tracked.

## Run it

```bash
# No keys needed: fixture provider + deterministic analyser
python -m talent_scout "Data Analyst" "Bangalore"

# Ambiguous request: supply answers to the clarifying pause in order
python -m talent_scout "Engineer" "Texas" --answers "Software Engineer (backend)|Austin, Texas"

# Live Adzuna + LLM
JOBS_PROVIDER=adzuna python -m talent_scout "Data Analyst" "Bangalore"

# Pause for plan approval as well
python -m talent_scout "Data Analyst" "Bangalore" --plan-approval

# Optional web UI (handles both pauses)
streamlit run app.py
```

Outputs are written to `runs/latest/` by default (`brief.json`, `brief.md`,
`run_meta.json`). Use `--out` to change the directory. If no `--answers` are supplied
and the agent pauses, the CLI prompts interactively.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `JOBS_PROVIDER` | `adzuna` if keys exist, else `fixture` | Jobs data source |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | — | Adzuna credentials |
| `ADZUNA_COUNTRY` | `us` | Default country code |
| `LLM_PROVIDER` | `openai` (auto-disabled without a key) | `openai` or `none` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_FALLBACK_MODEL` | — | Optional fallback for malformed output |
| `LLM_BASE_URL` | — | OpenAI-compatible endpoint |
| `LLM_TEMPERATURE` | `0` | Sampling temperature |
| `TARGET_POSTINGS` | `40` | Desired sample size |
| `MIN_POSTINGS` | `8` | Below this, broaden the search |
| `MAX_BROADEN_ATTEMPTS` | `2` | Retry cap |
| `BATCH_SIZE` | `40` | Postings per LLM analysis batch |
| `ENABLE_PLAN_APPROVAL` | `false` | Second human pause |
| `REPORT_CURRENCY` | inferred from location | Reporting currency |

## Samples

Two complete runs live in `samples/`, each with `brief.json`, `brief.md`,
`run_meta.json` and `questions_and_answers.md`:

- `samples/clear_data_analyst_bangalore/` — clear request, no pause.
- `samples/ambiguous_engineer_texas/` — `Engineer, Texas`, clarifying pause, resumed
  with `Software Engineer (backend)` / `Austin, Texas`, one broadening pass.

For transparency: these were generated with `JOBS_PROVIDER=fixture` and
`LLM_PROVIDER=none` because no API keys were available in the build environment. The
fixture records are synthetic and Adzuna-shaped (fictional employers), so the sample
pay figures are illustrative, not live market evidence. Re-run the commands above with
Adzuna and an LLM key to produce live, LLM-written briefs with the same code path.

## Deploy your own copy

The repo includes a `Dockerfile` and `fly.toml` for [Fly.io](https://fly.io). With the
Fly CLI logged in:

```bash
flyctl apps create <your-app-name>
flyctl deploy --remote-only --yes
flyctl scale count 1 --yes
```

`fly.toml` uses the Singapore region; change `primary_region` if needed. No secrets are
required for fixture mode. For live data and LLM-written narratives:

```bash
flyctl secrets set \
  JOBS_PROVIDER=adzuna ADZUNA_APP_ID=... ADZUNA_APP_KEY=... \
  LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini OPENAI_API_KEY=... \
  -a <your-app-name>
flyctl deploy --remote-only --yes
```

## Tests

```bash
pytest
```

The suite covers salary annualisation and currency conversion, percentile maths,
dedupe/alias behaviour, ambiguity detection, search planning, outlook thresholds,
predicted-salary fallback, fixture filtering and both end-to-end graph paths (clear and
ambiguous + resume).
Tests run offline in a few seconds.

## Design decisions and trade-offs

- **Deterministic numbers, LLM narrative.** Letting the model do arithmetic invites
  hallucinated medians. The model is used where it is strong: phrasing questions,
  choosing tool arguments, summarising qualitative signals and recommending a title
  and skills. Every figure is computed from postings and carried into the brief.
- **Rule-based ambiguity check with an LLM refinement.** The first routing decision
  must be reliable and cheap. Deterministic checks catch single-word roles and
  state-level locations; when an LLM is available it only rewrites the questions.
- **Explicit graph over an agent executor.** Nodes, routing and state are inspectable
  and testable; the retry loop and the pause are graph concerns, not prompt tricks.
- **Grounded salary band.** Recommendations are clamped to the observed middle 50%;
  predicted pay is a labelled, `Low`-confidence fallback used only when nothing is
  disclosed, and the share of postings that disclose pay is always reported.
- **Graceful degradation.** Missing keys, API failures, empty result sets and malformed
  LLM output all lead to a completed brief with warnings rather than a crash.

## Known limitations

- The fixture dataset is deliberately synthetic; it exists for tests, offline demos and
  review, not for market conclusions.
- Salary parsing relies on the provider's structured salary fields. Pay hidden in free
  text is not extracted, and static FX rates are approximate.
- Adzuna coverage and rate limits vary by country; broadening is bounded to two extra
  attempts by design.
- Skill extraction uses a curated dictionary. It is precise but will miss niche tools
  that are not in the dictionary.
- The LLM's qualitative batch insights are not independently fact-checked beyond
  confidence/evidence clamping; the numeric sections are.
- `MemorySaver` and `InMemoryStore` are process-local. Swap in a persistent
  checkpointer/store for production use.
- The hosted demo uses live Adzuna data but no LLM key, so narrative fields fall back to
  deterministic text. Salary disclosure is often sparse in live Adzuna data (especially
  in India); when nothing is disclosed the band comes from Adzuna predictions, is marked
  `predicted`, and is always `Low` confidence. If no predicted pay exists either, no band
  is shown.
- If the live jobs API is unavailable, the UI quietly falls back to synthetic fixture
  data for known roles and labels the brief prominently. That keeps the demo running, but
  those numbers are illustrative and must not be read as a live market sample.

## Write-up

A one-page write-up covering architecture, human-in-the-loop mechanics, failure modes
and next steps is in [`docs/WRITEUP.md`](docs/WRITEUP.md).
