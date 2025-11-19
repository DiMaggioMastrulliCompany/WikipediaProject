"""
Generate "Examples of Recommendations with Explanations" section.

This script:
- Loads the processed dataset (Parquet preferred, CSV fallback)
- Selects 2–3 scenarios (pairs of input titles) available in the dataset
- For each scenario:
  - Produces top-5 recommendations via recommend.recommend
  - Saves a CSV table of results
  - Draws horizontal bar charts for top-terms contribution (rank #1 and #2)
  - Writes a short narrative explaining why the top item was recommended
- Aggregates everything into a markdown file to include in the report

Outputs under wikipedia_project/processed/:
- recommendation_examples.md (markdown section ready to paste in your report)
- recs_<scenario>.csv (tables per scenario)
- fig_example_<scenario>_rank1.png and rank2.png (bar charts)

Run:
    uv run wikipedia_project/examples_recommendations.py
"""
from __future__ import annotations

import os
import sys
import textwrap
from dataclasses import dataclass
from typing import List, Dict, Tuple

import pandas as pd

# Headless backend for plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Local imports from recommend.py
from recommend import (
    load_dataset,
    indices_from_inputs,
    recommend as compute_recommendations,
)


ROOT = os.path.dirname(__file__)
OUT_DIR = os.path.join(ROOT, "processed")
os.makedirs(OUT_DIR, exist_ok=True)


@dataclass
class Scenario:
    name: str
    titles: List[str]


def slugify(name: str) -> str:
    return (
        name.strip().lower()
        .replace(" ", "-")
        .replace("/", "-")
        .replace("\\", "-")
        .replace("--", "-")
    )


def pick_scenarios(df: pd.DataFrame, desired: List[Scenario], min_scenarios: int = 2, max_scenarios: int = 3) -> List[Scenario]:
    title_set = {str(t).strip().casefold() for t in df.get("title", pd.Series(dtype=str)) if isinstance(t, str) and t.strip()}

    def available(s: Scenario) -> bool:
        return all(t.strip().casefold() in title_set for t in s.titles)

    chosen: List[Scenario] = [s for s in desired if available(s)]
    if len(chosen) >= min_scenarios:
        return chosen[:max_scenarios]

    return chosen


def save_bar_chart(terms: List[Tuple[str, float]], title: str, out_path: str):
    # Take top 5–8 terms (already sorted by contribution)
    if not terms:
        return
    top = terms[: max(5, min(8, len(terms)))]
    labels = [t for t, _ in top][::-1]  # reverse for horizontal bar top-down
    values = [float(v) for _, v in top][::-1]

    plt.figure(figsize=(8, 4.5))
    bars = plt.barh(range(len(labels)), values, color="#4C78A8")
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Contribution score (c[i] * x[i])")
    plt.title(title)

    # Annotate bar values
    for idx, b in enumerate(bars):
        w = b.get_width()
        plt.text(w + max(values) * 0.02, b.get_y() + b.get_height() / 2.0, f"{values[idx]:.3f}", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def to_markdown_table(rows: List[Dict[str, object]], headers: List[str]) -> str:
    # Build a simple GitHub-flavored markdown table
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        vals = [r.get(h, "") for h in headers]
        out.append("| " + " | ".join(str(v) if v is not None else "" for v in vals) + " |")
    return "\n".join(out)


def narrative_for(reco_title: str, terms: List[Tuple[str, float]], scenario_titles: List[str]) -> str:
    key_terms = ", ".join([t for t, _ in terms[:3]]) if terms else "related terms"
    src = "; ".join(scenario_titles)
    return textwrap.fill(
        f"The model recommended '{reco_title}' because it shares key terms like {key_terms} with the user's interest profile derived from {src}.",
        width=100,
    )


def main() -> int:
    df = load_dataset(None)

    desired_scenarios: List[Scenario] = [
        Scenario(name="Uni", titles=["Texas Tech University System", "Google Scholar"]),
        Scenario(name="History", titles=["Ancient Egypt", "Bronze Age", "Mesopotamia"]),
    ]

    scenarios = pick_scenarios(df, desired_scenarios, min_scenarios=2, max_scenarios=3)
    if not scenarios:
        print("No suitable scenarios could be constructed from dataset titles.", file=sys.stderr)
        return 1

    section_lines: List[str] = []
    section_lines.append("## Examples of Recommendations with Explanations")
    section_lines.append("")
    section_lines.append("This section shows a few end-to-end recommendation examples. For each scenario, we specify the input titles, list the top-5 recommendations, plot the most influential terms for the top recommendations, and add a short explanation.")
    section_lines.append("")

    for s in scenarios:
        # Resolve indices for visited titles
        visited = indices_from_inputs(df, titles=s.titles, titles_file=None, urls=[], urls_file=None)
        if not visited:
            # Skip this scenario if nothing matches
            print(f"Skipping scenario (no matched titles): {s.name} -> {s.titles}", file=sys.stderr)
            continue

        results, _ = compute_recommendations(df, field="lemmas", visited_idxs=visited, k=5, lang=None, explain_top_terms=8)

        # Save table CSV
        slug = slugify(s.name)
        csv_path = os.path.join(OUT_DIR, f"recs_{slug}.csv")
        table_rows = [{"Rank": r["rank"], "Title": r.get("title"), "URL": r.get("url"), "Score": f"{r['score']:.4f}"} for r in results]
        pd.DataFrame(table_rows).to_csv(csv_path, index=False)

        # Markdown section
        section_lines.append(f"### {s.name}")
        section_lines.append("")
        section_lines.append(f"Input Titles: {', '.join(s.titles)}")
        section_lines.append("")
        section_lines.append(to_markdown_table(table_rows, headers=["Rank", "Title", "URL", "Score"]))
        section_lines.append("")

        # Explanations for top 1 or 2
        for top_rank in [1, 2]:
            if top_rank > len(results):
                break
            r = results[top_rank - 1]
            terms = r.get("top_terms", []) or []
            if not terms:
                continue
            fig_path = os.path.join(OUT_DIR, f"fig_example_{slug}_rank{top_rank}.png")
            save_bar_chart(terms, title=f"Term Contributions for Recommending '{r.get('title','')}'", out_path=fig_path)
            section_lines.append(f"Term Contributions (rank #{top_rank}) for '{r.get('title','')}':")
            section_lines.append("")
            section_lines.append(f"![Top terms for rank {top_rank}]({os.path.relpath(fig_path, ROOT).replace('\\', '/')})")
            section_lines.append("")
            # Narrative
            section_lines.append(narrative_for(r.get("title", "(unknown)"), terms, s.titles))
            section_lines.append("")

    # Write aggregated markdown
    md_path = os.path.join(OUT_DIR, "recommendation_examples.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(section_lines).strip() + "\n")

    print("Saved examples section:", os.path.abspath(md_path))
    # Print a brief pointer to CSVs and figures
    print("Assets written to:", os.path.abspath(OUT_DIR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
