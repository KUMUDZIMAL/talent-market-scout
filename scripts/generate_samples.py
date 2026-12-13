"""Regenerate the two sample runs in samples/ using the offline fixture provider."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from talent_scout.config import load_settings
from talent_scout.runner import run_agent, write_outputs

SAMPLES = ROOT / "samples"


def questions_markdown(brief, origin: str) -> str:
    notes = brief.run_notes
    lines = [f"# Clarifying questions — {origin}", ""]
    if not notes.questions_asked:
        lines.append(
            "No clarifying questions were needed; the request was specific enough to search directly."
        )
        return "\n".join(lines) + "\n"
    for index, (question, answer) in enumerate(
        zip(notes.questions_asked, notes.answers), 1
    ):
        lines.append(f"{index}. **{question}**")
        lines.append(f"   - Answer: *{answer}*")
    if notes.broadening_used:
        lines.append("")
        lines.append(
            "After the first fetch the relevant sample was below the minimum, so the agent broadened once."
        )
    return "\n".join(lines) + "\n"


def run(role: str, location: str, folder: str, answers, origin: str) -> None:
    settings = load_settings(jobs_provider="fixture", llm_provider="none")
    state = run_agent(
        settings, role=role, location=location, answers=answers, user_id="sample"
    )
    target = SAMPLES / folder
    write_outputs(state, target)
    (target / "questions_and_answers.md").write_text(
        questions_markdown(state["brief"], origin), encoding="utf-8"
    )
    print(f"wrote {target} ({state['brief'].evidence_postings} postings)")


def main() -> None:
    run(
        "Data Analyst",
        "Bangalore",
        "clear_data_analyst_bangalore",
        {},
        "Data Analyst, Bangalore",
    )
    run(
        "Engineer",
        "Texas",
        "ambiguous_engineer_texas",
        {"role": "Software Engineer (backend)", "location": "Austin, Texas"},
        "Engineer, Texas",
    )


if __name__ == "__main__":
    main()
