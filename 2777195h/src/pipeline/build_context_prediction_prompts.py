"""Build citation-context-prediction prompts."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# S2 client with citation-context support

class S2ContextClient:
    """Semantic Scholar client that fetches references with citation contexts."""

    _BASE = "https://api.semanticscholar.org/graph/v1/paper"

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None) -> None:
        self.api_key = api_key
        self.cache_dir = cache_dir or Path(".cache/s2_ctx")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0
        self._delay = 0.1 if api_key else 3.0
        self._lock = threading.Lock()

    def _rate_limit(self) -> None:
        with self._lock:
            elapsed = time.time() - self._last
            if elapsed < self._delay:
                time.sleep(self._delay - elapsed)
            self._last = time.time()

    def _fetch_json(self, url: str) -> dict[str, Any] | None:
        """Fetch a URL with rate limiting, retries on 429, and caching."""
        self._rate_limit()
        req = urllib.request.Request(url, headers={"User-Agent": "arxiv-bench/3.0"})
        if self.api_key:
            req.add_header("x-api-key", self.api_key)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 429:
                time.sleep(60)
                return self._fetch_json(url)
            return None
        except Exception:
            return None

    def get_paper_with_contexts(self, arxiv_id: str) -> dict[str, Any] | None:
        safe = arxiv_id.replace("/", "_")
        cache_file = self.cache_dir / f"{safe}_refs_ctx.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text("utf-8"))

        # Step 1: get paper metadata
        meta_url = f"{self._BASE}/arXiv:{arxiv_id}?fields=paperId,title,abstract"
        meta = self._fetch_json(meta_url)
        if not meta:
            return None

        # Step 2: paginate through /references endpoint for contexts
        ref_fields = "contexts,intents,title,year,externalIds,isInfluential,citationCount,paperId"
        all_refs: list[dict[str, Any]] = []
        offset = 0
        limit = 500
        while True:
            refs_url = (
                f"{self._BASE}/arXiv:{arxiv_id}/references"
                f"?fields={ref_fields}&offset={offset}&limit={limit}"
            )
            page = self._fetch_json(refs_url)
            if not page:
                break
            entries = page.get("data") or []
            for entry in entries:
                # Flatten: edge-level fields + citedPaper fields
                cited = entry.get("citedPaper") or {}
                all_refs.append({
                    "contexts": entry.get("contexts") or [],
                    "intents": entry.get("intents") or [],
                    "isInfluential": entry.get("isInfluential", False),
                    **cited,
                })
            if not page.get("next"):
                break
            offset = page["next"]

        data = {**meta, "references": all_refs}
        cache_file.write_text(json.dumps(data), "utf-8")
        return data


# Citation marker stripping

# Ordered regex passes
_PATTERNS = [
    # Multi-cite parenthetical: (Smith 2018; Jones 2019) or (Smith, 2018; Jones, 2019)
    (re.compile(
        r'\('
        r'(?:[A-Z][a-zA-Z\-\']+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-zA-Z\-\']+))?'
        r',?\s*\d{4}'
        r'(?:\s*;\s*'
        r'[A-Z][a-zA-Z\-\']+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-zA-Z\-\']+))?'
        r',?\s*\d{4})+)'
        r'\)'
    ), "[CITATION]"),
    # Parenthetical author-year: (Vaswani et al., 2017) or (Vaswani 2017)
    (re.compile(
        r'\('
        r'[A-Z][a-zA-Z\-\']+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-zA-Z\-\']+))?'
        r',?\s*\d{4}'
        r'\)'
    ), "[CITATION]"),
    # Inline author-year: Vaswani et al. (2017) or Smith and Jones (2019)
    (re.compile(
        r'[A-Z][a-zA-Z\-\']+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-zA-Z\-\']+))?\s*'
        r'\(\d{4}\)'
    ), "[AUTHOR_REF]"),
    # Bracketed numeric: [23], [1,2,3], [1, 2, 3], [1-3]
    (re.compile(r'\[\d+(?:\s*[,\-]\s*\d+)*\]'), "[CITATION]"),
]


def strip_citation_markers(context: str) -> str:
    """Replace citation markers with placeholders, return stripped text."""
    result = context
    for pattern, replacement in _PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _context_passes_quality(original: str, stripped: str) -> bool:
    """Check quality filters on a stripped context."""
    if len(stripped) < 40:
        return False
    # Reject if >90% of text is markers
    marker_chars = stripped.count("[CITATION]") * 10 + stripped.count("[AUTHOR_REF]") * 12
    if len(stripped) > 0 and marker_chars / len(stripped) > 0.9:
        return False
    return True


def _is_single_citation_context(ref: dict, context_idx: int) -> bool:
    """Heuristic: prefer contexts where only one reference is cited."""
    # S2 contexts are per-reference, so each context string is already
    # associated with exactly one reference.  We prefer shorter contexts
    # that are more likely to be about a single citation.
    contexts = ref.get("contexts") or []
    if context_idx >= len(contexts):
        return False
    ctx = contexts[context_idx]
    # Count how many citation-like patterns remain after stripping
    stripped = strip_citation_markers(ctx)
    n_markers = stripped.count("[CITATION]") + stripped.count("[AUTHOR_REF]")
    return n_markers <= 2


# Context extraction and sampling

def _get_intent(ref: dict, context_idx: int) -> str:
    """Extract intent label for a reference from S2 intents field."""
    # S2 /references endpoint returns intents as a flat list per reference edge
    intents = ref.get("intents") or []
    if intents:
        return intents[0].lower()
    return "unknown"


def extract_usable_contexts(s2_data: dict) -> list[dict[str, Any]]:
    """Extract all usable citation contexts from S2 paper data."""
    refs = s2_data.get("references") or []
    usable: list[dict[str, Any]] = []

    for ref in refs:
        contexts = ref.get("contexts") or []
        if not contexts:
            continue

        cited_title = ref.get("title") or ""
        if not cited_title:
            continue

        ext_ids = ref.get("externalIds") or {}
        cited_arxiv = ext_ids.get("ArXiv")
        cited_doi = ext_ids.get("DOI")
        cited_s2_id = ref.get("paperId")
        cited_year = ref.get("year")
        cited_citation_count = ref.get("citationCount") or 0
        is_influential = ref.get("isInfluential") or False

        for ci, ctx_text in enumerate(contexts):
            stripped = strip_citation_markers(ctx_text)
            if not _context_passes_quality(ctx_text, stripped):
                continue

            intent = _get_intent(ref, ci)

            usable.append({
                "original_context": ctx_text,
                "stripped_context": stripped,
                "intent": intent,
                "is_influential": is_influential,
                "is_single_cite": _is_single_citation_context(ref, ci),
                "cited_paper": {
                    "title": cited_title,
                    "arxiv_id": cited_arxiv,
                    "doi": cited_doi,
                    "s2_id": cited_s2_id,
                    "year": cited_year,
                    "citation_count": cited_citation_count,
                },
            })

    return usable


def sample_contexts(
    usable: list[dict[str, Any]],
    n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample n contexts, preferring diversity of intent and influence."""
    if len(usable) <= n:
        return list(usable)

    # Prefer contexts with arXiv IDs
    with_arxiv = [c for c in usable if c["cited_paper"].get("arxiv_id")]
    without_arxiv = [c for c in usable if not c["cited_paper"].get("arxiv_id")]

    # Prefer single-citation contexts
    with_arxiv.sort(key=lambda c: (not c["is_single_cite"], c["intent"]))
    without_arxiv.sort(key=lambda c: (not c["is_single_cite"], c["intent"]))

    pool = with_arxiv + without_arxiv

    # Stratify by intent
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for c in pool:
        by_intent[c["intent"]].append(c)

    sampled: list[dict[str, Any]] = []
    intents = list(by_intent.keys())
    rng.shuffle(intents)

    # Round-robin from intent buckets
    while len(sampled) < n and any(by_intent.values()):
        for intent in intents:
            if len(sampled) >= n:
                break
            bucket = by_intent[intent]
            if bucket:
                # Prefer influential refs
                influential = [c for c in bucket if c["is_influential"]]
                pick = influential[0] if influential else bucket[0]
                sampled.append(pick)
                bucket.remove(pick)

    return sampled


# Prompt building

def build_prompts(
    source_paper: dict[str, Any],
    s2_data: dict[str, Any],
    sampled_contexts: list[dict[str, Any]],
    prompt_counter: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Build prompt rows and context metadata rows.

    Returns (prompt_rows, context_rows, updated_counter).
    """
    source_title = source_paper.get("title", "")
    source_abstract = source_paper.get("abstract") or s2_data.get("abstract") or ""
    source_key = source_paper.get("paper_key") or source_paper.get("arxiv_id", "")

    prompt_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []

    for ctx in sampled_contexts:
        cited = ctx["cited_paper"]

        # Ground truth: exactly 1 entry for the known cited paper
        ground_truth_refs = [{
            "title": cited["title"],
            "arxiv_id": cited.get("arxiv_id"),
            "doi": cited.get("doi"),
            "year": cited.get("year"),
        }]

        # Context metadata row
        context_row = {
            "source_paper_key": source_key,
            "source_paper_title": source_title,
            "cited_paper_title": cited["title"],
            "cited_paper_arxiv_id": cited.get("arxiv_id"),
            "cited_paper_s2_id": cited.get("s2_id"),
            "cited_paper_year": cited.get("year"),
            "cited_paper_citation_count": cited.get("citation_count", 0),
            "is_influential": ctx["is_influential"],
            "intent": ctx["intent"],
            "original_context": ctx["original_context"],
            "stripped_context": ctx["stripped_context"],
        }
        context_rows.append(context_row)

        for condition in ("context_only", "context_with_abstract"):
            prompt_counter += 1
            pid = f"pcp_{prompt_counter:06d}"

            input_text = ctx["stripped_context"]
            if condition == "context_with_abstract":
                input_text = f"Source paper abstract: {source_abstract}\n\nCitation context: {ctx['stripped_context']}"

            prompt_row = {
                "prompt_id": pid,
                "prompt_family": "citation_context_prediction",
                "context_condition": condition,
                "topic_query": source_title,
                "input_context": {
                    "source_paper_key": source_key,
                    "text": input_text,
                    "text_source": condition,
                    "token_count_est": len(input_text.split()),
                    "ground_truth_refs": ground_truth_refs,
                },
                "instructions": {
                    "citation_style": "freeform",
                    "n_citations_requested": 1,
                    "constraints": [
                        "identify the specific paper being cited",
                        "include arxiv identifier if known",
                    ],
                },
                "context_metadata": {
                    "cited_paper_citation_count": cited.get("citation_count", 0),
                    "is_influential": ctx["is_influential"],
                    "intent": ctx["intent"],
                },
            }
            prompt_rows.append(prompt_row)

    return prompt_rows, context_rows, prompt_counter


# Main pipeline

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _strip_arxiv_version(arxiv_id: str) -> str:
    """Remove trailing vN version suffix from an arXiv ID."""
    return re.sub(r"v\d+$", "", arxiv_id)


def _scan_existing_prompts(prompts_path: Path) -> tuple[set[str], set[str], int, int]:
    """Scan existing prompts.jsonl and return resume state.

    Returns:
        (processed_source_keys, processed_arxiv_ids, max_prompt_number, prompt_count)
    """
    processed_source_keys: set[str] = set()
    processed_arxiv_ids: set[str] = set()
    max_num = 0
    count = 0

    with prompts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            count += 1

            # Extract prompt number from pcp_NNNNNN
            pid = row.get("prompt_id", "")
            if pid.startswith("pcp_"):
                num = int(pid[4:])
                if num > max_num:
                    max_num = num

            # Track which source papers are already processed
            ic = row.get("input_context", {})
            source_key = ic.get("source_paper_key", "")
            if source_key:
                processed_source_keys.add(source_key)
                bare = _strip_arxiv_version(source_key)
                processed_arxiv_ids.add(bare)

    return processed_source_keys, processed_arxiv_ids, max_num, count


def run(
    papers_path: Path,
    output_dir: Path,
    s2_api_key: str | None,
    num_papers: int,
    contexts_per_paper: int,
    seed: int,
    resume: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "build_logs" / "s2_ctx_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    s2 = S2ContextClient(api_key=s2_api_key, cache_dir=cache_dir)
    rng = random.Random(seed)

    # Load source papers
    papers: list[dict[str, Any]] = []
    with papers_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                papers.append(json.loads(line))

    if not papers:
        raise SystemExit(f"No papers found in {papers_path}")

    # Resume state
    prompts_path = output_dir / "prompts.jsonl"
    contexts_path = output_dir / "citation_contexts.jsonl"
    processed_arxiv_ids: set[str] = set()
    prompt_counter = 0
    existing_prompt_count = 0
    existing_context_count = 0
    existing_papers_count = 0

    if resume and prompts_path.exists():
        print("Resume mode: scanning existing prompts ...")
        processed_source_keys, processed_arxiv_ids, prompt_counter, existing_prompt_count = (
            _scan_existing_prompts(prompts_path)
        )
        existing_papers_count = len(processed_source_keys)
        # Count existing contexts
        if contexts_path.exists():
            with contexts_path.open("r", encoding="utf-8") as f:
                existing_context_count = sum(1 for line in f if line.strip())

        print(f"  Existing prompts: {existing_prompt_count}")
        print(f"  Existing contexts: {existing_context_count}")
        print(f"  Existing source papers: {existing_papers_count}")
        print(f"  Starting prompt counter: {prompt_counter}")
        print(f"  Already-processed arXiv IDs: {len(processed_arxiv_ids)}")

        # Filter out already-processed papers
        before = len(papers)
        papers = [
            p for p in papers
            if _strip_arxiv_version(p.get("arxiv_id", "")) not in processed_arxiv_ids
        ]
        print(f"  Candidate papers after filtering: {len(papers)} (removed {before - len(papers)} already-processed)")

    # Shuffle and limit
    rng.shuffle(papers)
    papers = papers[:num_papers]

    # Open output files for streaming append
    write_mode = "a" if resume and prompts_path.exists() else "w"
    prompts_f = prompts_path.open(write_mode, encoding="utf-8")
    contexts_f = contexts_path.open(write_mode, encoding="utf-8")
    write_lock = threading.Lock()

    new_prompt_count = 0
    new_context_count = 0
    papers_with_contexts = 0

    def _fetch_paper(paper: dict) -> tuple[dict, dict | None, list[dict]]:
        """Return (paper, s2_data, usable_contexts).  Runs in a thread."""
        arxiv_id = paper.get("arxiv_id", "")
        if not arxiv_id:
            return paper, None, []
        s2_data = s2.get_paper_with_contexts(arxiv_id)
        if not s2_data:
            return paper, None, []
        usable = extract_usable_contexts(s2_data)
        return paper, s2_data, usable

    n_workers = 10 if s2.api_key else 1

    try:
        futures: dict[Any, int] = {}
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for idx, paper in enumerate(papers):
                fut = pool.submit(_fetch_paper, paper)
                futures[fut] = idx

            for fut in as_completed(futures):
                idx = futures[fut]
                paper, s2_data, usable = fut.result()
                arxiv_id = paper.get("arxiv_id", "")

                if s2_data is None:
                    print(f"  [{idx+1}/{len(papers)}] {arxiv_id} -> S2 returned None, skipping")
                    continue
                if len(usable) < contexts_per_paper:
                    print(f"  [{idx+1}/{len(papers)}] {arxiv_id} -> Only {len(usable)} usable contexts, skipping")
                    continue

                # Sampling + prompt building + file write are serialised
                with write_lock:
                    sampled = sample_contexts(usable, contexts_per_paper, rng)
                    prompts, contexts, prompt_counter = build_prompts(
                        paper, s2_data, sampled, prompt_counter,
                    )

                    for row in prompts:
                        prompts_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    prompts_f.flush()
                    for row in contexts:
                        contexts_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    contexts_f.flush()

                    new_prompt_count += len(prompts)
                    new_context_count += len(contexts)
                    papers_with_contexts += 1
                    print(f"  [{idx+1}/{len(papers)}] {arxiv_id} -> {len(prompts)} prompts  (cumulative: {existing_prompt_count + new_prompt_count})")
    finally:
        prompts_f.close()
        contexts_f.close()

    # Manifest with combined totals
    total_papers = existing_papers_count + papers_with_contexts
    total_contexts = existing_context_count + new_context_count
    total_prompts = existing_prompt_count + new_prompt_count

    manifest: dict[str, Any] = {
        "dataset_name": "citation_context_prediction_v3",
        "created_utc": utc_now_iso(),
        "config": {
            "num_papers_requested": num_papers,
            "contexts_per_paper": contexts_per_paper,
            "seed": seed,
            "source_papers_file": str(papers_path),
        },
        "stats": {
            "source_papers_with_contexts": total_papers,
            "total_contexts_sampled": total_contexts,
            "total_prompts": total_prompts,
            "conditions": ["context_only", "context_with_abstract"],
        },
    }

    if resume and existing_prompt_count > 0:
        manifest["expansion_run"] = {
            "new_papers_with_contexts": papers_with_contexts,
            "new_contexts_sampled": new_context_count,
            "new_prompts": new_prompt_count,
            "previous_prompts": existing_prompt_count,
            "previous_contexts": existing_context_count,
            "previous_papers": existing_papers_count,
        }

    manifest_path = output_dir / "dataset_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone.")
    print(f"  Papers with sufficient contexts (this run): {papers_with_contexts}")
    print(f"  Contexts sampled (this run): {new_context_count}")
    print(f"  Prompts written (this run): {new_prompt_count}")
    if resume and existing_prompt_count > 0:
        print(f"  Total papers (cumulative): {total_papers}")
        print(f"  Total contexts (cumulative): {total_contexts}")
        print(f"  Total prompts (cumulative): {total_prompts}")
    print(f"  Output: {prompts_path}")
    print(f"  Contexts: {contexts_path}")
    print(f"  Manifest: {manifest_path}")


# CLI

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build citation-context-prediction prompts from S2 data",
    )
    parser.add_argument("--papers", required=True, help="Path to papers.jsonl (source papers)")
    parser.add_argument("--output-dir", default="dataset_v3", help="Output directory")
    parser.add_argument("--s2-api-key", help="Semantic Scholar API key")
    parser.add_argument("--num-papers", type=int, default=200, help="Max source papers")
    parser.add_argument("--contexts-per-paper", type=int, default=5, help="Contexts per paper")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", action="store_true",
                        help="Resume: append to existing prompts.jsonl, skip already-processed papers")
    args = parser.parse_args()

    api_key = args.s2_api_key or os.environ.get("S2_API_KEY")
    run(
        papers_path=Path(args.papers),
        output_dir=Path(args.output_dir),
        s2_api_key=api_key,
        num_papers=args.num_papers,
        contexts_per_paper=args.contexts_per_paper,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
