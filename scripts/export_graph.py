"""Export the compiled LangGraph graph as Mermaid source and a PNG image."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from talent_scout.config import load_settings
from talent_scout.graph import build_graph

DOCS = ROOT / "docs"


def main() -> None:
    app = build_graph(load_settings(jobs_provider="fixture", llm_provider="none"))
    graph = app.get_graph()

    DOCS.mkdir(parents=True, exist_ok=True)
    mermaid = graph.draw_mermaid()
    (DOCS / "architecture.mmd").write_text(mermaid, encoding="utf-8")

    png = graph.draw_mermaid_png(
        background_color="white",
        padding=24,
        frontmatter_config={
            "config": {
                "theme": "neutral",
                "themeVariables": {"fontSize": "18px"},
            }
        },
    )
    (DOCS / "architecture.png").write_bytes(png)
    print(f"wrote {DOCS / 'architecture.mmd'}")
    print(f"wrote {DOCS / 'architecture.png'} ({len(png)} bytes)")


if __name__ == "__main__":
    main()
