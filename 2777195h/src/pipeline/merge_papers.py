"""Merge two papers.jsonl files with deduplication by bare arXiv ID."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def strip_version(arxiv_id: str) -> str:
    """Remove trailing vN version suffix from an arXiv ID."""
    return re.sub(r"v\d+$", "", arxiv_id)


def load_papers(path: Path) -> list[dict]:
    papers = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                papers.append(json.loads(line))
    return papers


def merge_and_dedup(existing: list[dict], new: list[dict]) -> list[dict]:
    """Merge two paper lists, deduplicating by bare arXiv ID.

    Existing papers take precedence over new ones on collision.
    """
    seen: dict[str, dict] = {}

    for paper in existing:
        aid = paper.get("arxiv_id", "")
        if not aid:
            continue
        bare = strip_version(aid)
        seen[bare] = paper

    new_added = 0
    for paper in new:
        aid = paper.get("arxiv_id", "")
        if not aid:
            continue
        bare = strip_version(aid)
        if bare not in seen:
            seen[bare] = paper
            new_added += 1

    merged = sorted(seen.values(), key=lambda p: p.get("arxiv_id", ""))
    return merged, new_added


def print_category_stats(papers: list[dict]) -> None:
    """Print distribution of primary arXiv categories."""
    cats = Counter()
    for paper in papers:
        # Try primary_category first, fall back to parsing arxiv_id prefix
        cat = paper.get("primary_category", "")
        if not cat:
            aid = paper.get("arxiv_id", "")
            # Old-style IDs like hep-th/0601001
            if "/" in aid:
                cat = aid.split("/")[0]
            else:
                # New-style: just use first two segments e.g. 1901.00001
                cat = "unknown"
        cats[cat] += 1

    # Group by domain
    domains = {"CS": [], "Physics": [], "Math": [], "Stats": [], "Other": []}
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        if cat.startswith("cs."):
            domains["CS"].append((cat, count))
        elif cat in ("hep-th", "hep-ph", "astro-ph", "cond-mat", "quant-ph", "gr-qc") or cat.startswith("astro-ph.") or cat.startswith("cond-mat."):
            domains["Physics"].append((cat, count))
        elif cat.startswith("math."):
            domains["Math"].append((cat, count))
        elif cat.startswith("stat."):
            domains["Stats"].append((cat, count))
        else:
            domains["Other"].append((cat, count))

    print("\nCategory distribution:")
    for domain, entries in domains.items():
        if not entries:
            continue
        total = sum(c for _, c in entries)
        print(f"\n  {domain} ({total} papers):")
        for cat, count in entries:
            print(f"    {cat}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and deduplicate papers.jsonl files")
    parser.add_argument("--existing", required=True, help="Path to existing papers.jsonl")
    parser.add_argument("--new", required=True, help="Path to new papers.jsonl")
    parser.add_argument("--output", required=True, help="Path for merged output")
    args = parser.parse_args()

    existing = load_papers(Path(args.existing))
    new = load_papers(Path(args.new))

    print(f"Existing papers: {len(existing)}")
    print(f"New papers: {len(new)}")

    merged, new_added = merge_and_dedup(existing, new)

    print(f"Unique merged papers: {len(merged)}")
    print(f"New papers added (not in existing): {new_added}")
    print(f"Duplicates removed: {len(existing) + len(new) - len(merged)}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for paper in merged:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    print(f"\nMerged output written to: {output_path}")
    print_category_stats(merged)


if __name__ == "__main__":
    main()
