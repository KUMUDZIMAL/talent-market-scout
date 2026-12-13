# Sample runs

Two complete runs, each with the final brief (`brief.json`, `brief.md`), the run notes
(`run_meta.json`) and the questions the agent asked (`questions_and_answers.md`):

| Folder | Request | What it demonstrates |
| --- | --- | --- |
| `clear_data_analyst_bangalore/` | Data Analyst, Bangalore | Clear request: no pause, direct fetch, full brief |
| `ambiguous_engineer_texas/` | Engineer, Texas | Clarifying pause resumed with answers, then one broadening pass |

## Important: these are fixture-mode runs

Both samples were generated with `JOBS_PROVIDER=fixture` and `LLM_PROVIDER=none` because
no API keys were available in the build environment. The fixture dataset is synthetic
(fictional employers, Adzuna-shaped records), so the salary figures illustrate the
pipeline rather than describe a live market. The notes inside each brief say the same.

Regenerate them with:

```bash
python scripts/generate_samples.py
```

To produce live, LLM-written versions, set `JOBS_PROVIDER=adzuna`, Adzuna credentials
and an LLM key in `.env`, then run:

```bash
python -m talent_scout "Data Analyst" "Bangalore" --out runs/live_data_analyst
python -m talent_scout "Engineer" "Texas" --answers "Software Engineer (backend)|Austin, Texas" --out runs/live_engineer
```
