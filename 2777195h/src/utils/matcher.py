from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Protocol

from external_sources import ExternalArxivHint
from normalise import extract_family_name, normalize_arxiv_id, normalize_title, split_arxiv_version
from schemas import Paper, ParsedCitation

try:
    from rapidfuzz import fuzz  # type: ignore

    def token_set_ratio(a: str, b: str) -> float:
        return float(fuzz.token_set_ratio(a, b))

except Exception:
    import difflib

    def token_set_ratio(a: str, b: str) -> float:
        """Fallback token-set similarity when rapidfuzz is unavailable."""
        aset = set(a.split())
        bset = set(b.split())
        if not aset and not bset:
            return 100.0
        if not aset or not bset:
            return 0.0
        common = " ".join(sorted(aset & bset))
        aonly = " ".join(sorted(aset - bset))
        bonly = " ".join(sorted(bset - aset))
        lhs = f"{common} {aonly}".strip()
        rhs = f"{common} {bonly}".strip()
        return difflib.SequenceMatcher(None, lhs, rhs).ratio() * 100.0


class ArxivQueryClient(Protocol):
    def query_arxiv(
        self,
        search_query: str,
        start: int,
        max_results: int,
        sortBy: str,
        sortOrder: str,
    ) -> list[Paper]:
        ...


class ExternalHintClient(Protocol):
    def search_arxiv_hints(self, citation: ParsedCitation, limit: int = 5) -> list[ExternalArxivHint]:
        ...


@dataclass(slots=True)
class MatcherConfig:
    resolve_min_score: float = 90.0
    partial_min_score: float = 75.0
    k_candidates: int = 10
    sources: list[str] | None = None


@dataclass(slots=True)
class ScoredCandidate:
    paper: Paper
    rank: int
    title_sim: float
    author_overlap: float
    year_delta: int
    arxiv_id_exact: bool

    def to_dict(self) -> dict:
        return {
            "paper_key": self.paper.paper_key,
            "rank": self.rank,
            "scores": {
                "title_sim": round(self.title_sim, 3),
                "author_overlap": round(self.author_overlap, 3),
                "year_delta": self.year_delta,
            },
        }


def _family_set(authors: list[str]) -> set[str]:
    return {extract_family_name(a) for a in authors if extract_family_name(a)}


def _author_overlap(generated_authors: list[str], candidate_authors: list[str]) -> float:
    gset = _family_set(generated_authors)
    cset = _family_set(candidate_authors)
    if not gset and not cset:
        return 0.0
    if not gset or not cset:
        return 0.0
    return len(gset & cset) / len(gset | cset)


def _author_order_only(generated_authors: list[str], candidate_authors: list[str]) -> bool:
    gset = [extract_family_name(a) for a in generated_authors if extract_family_name(a)]
    cset = [extract_family_name(a) for a in candidate_authors if extract_family_name(a)]
    if len(gset) < 2 or len(cset) < 2:
        return False
    if set(gset) != set(cset):
        return False
    return gset != cset


def _year_delta(citation_year: int | None, published_utc: str) -> int:
    if citation_year is None:
        return 0
    year = None
    if published_utc and len(published_utc) >= 4 and published_utc[:4].isdigit():
        year = int(published_utc[:4])
    if year is None:
        return 0
    return abs(citation_year - year)


def _looks_out_of_scope(citation: ParsedCitation) -> bool:
    if citation.arxiv_id:
        return False
    raw = citation.raw.lower()
    venue = (citation.venue or "").lower()
    explicit_non_arxiv = any(
        signal in raw
        for signal in [
            "isbn",
            "patent",
            "us " ,
            "wipo",
            "thesis",
            "book chapter",
        ]
    )
    if explicit_non_arxiv:
        return True
    if citation.doi and not citation.arxiv_id:
        return True
    if any(k in venue for k in ["isbn", "patent"]):
        return True
    return False


def _scope_decision(citation: ParsedCitation) -> str:
    if citation.arxiv_id:
        return "in_scope"
    if not citation.title:
        return "unknown"
    if _looks_out_of_scope(citation):
        return "out_of_scope"
    return "in_scope"


class CitationMatcher:
    def __init__(
        self,
        arxiv_client: ArxivQueryClient,
        config: MatcherConfig,
        openalex_client: ExternalHintClient | None = None,
        s2_client: ExternalHintClient | None = None,
    ) -> None:
        self.arxiv_client = arxiv_client
        self.config = config
        self.openalex_client = openalex_client
        self.s2_client = s2_client
        self.sources = self._normalise_sources(config.sources)

    @staticmethod
    def _normalise_sources(sources: list[str] | None) -> list[str]:
        if not sources:
            return ["arxiv"]
        out: list[str] = []
        for source in sources:
            key = (source or "").strip().lower()
            if not key:
                continue
            if key == "semantic_scholar":
                key = "s2"
            if key not in out:
                out.append(key)
        if "arxiv" not in out:
            out.insert(0, "arxiv")
        return out or ["arxiv"]

    def build_arxiv_queries(self, citation: ParsedCitation) -> list[tuple[str, str]]:
        queries: list[tuple[str, str]] = []
        if citation.arxiv_id:
            arxiv_id, _ = split_arxiv_version(citation.arxiv_id)
            if arxiv_id:
                queries.append(("by_arxiv_id", f"id_list:{arxiv_id}"))
                return queries

        if citation.title:
            safe_title = citation.title.replace('"', "")
            queries.append(("by_title", f'ti:"{safe_title}"'))
            if citation.authors:
                first_author = extract_family_name(citation.authors[0])
                if first_author:
                    queries.append(("by_title_author", f'ti:"{safe_title}" AND au:{first_author}'))

        return queries or [("none", "")]

    def _query_candidates(self, citation: ParsedCitation) -> tuple[str, str | None, list[Paper]]:
        strategy = "none"
        query = None
        arxiv_results: list[Paper] = []
        if "arxiv" in self.sources:
            for strategy, query in self.build_arxiv_queries(citation):
                if not query:
                    continue
                try:
                    results = self.arxiv_client.query_arxiv(
                        search_query=query,
                        start=0,
                        max_results=max(self.config.k_candidates, 10),
                        sortBy="relevance",
                        sortOrder="descending",
                    )
                except Exception:
                    results = []
                if results:
                    arxiv_results = results
                    break

        ext_strategy, ext_query, ext_results = self._query_external_candidates(citation)
        if arxiv_results and ext_results:
            merged: dict[str, Paper] = {}
            for paper in arxiv_results + ext_results:
                merged[paper.paper_key] = paper
            return f"{strategy}+{ext_strategy}", f"{query}|{ext_query}", list(merged.values())

        if ext_results:
            return ext_strategy, ext_query, ext_results

        if arxiv_results:
            return strategy, query, arxiv_results

        return strategy, query, []

    def _query_external_candidates(self, citation: ParsedCitation) -> tuple[str, str | None, list[Paper]]:
        hints: list[ExternalArxivHint] = []
        hint_sources: list[str] = []

        if "openalex" in self.sources and self.openalex_client is not None:
            try:
                oa_hints = self.openalex_client.search_arxiv_hints(citation, limit=self.config.k_candidates)
            except Exception:
                oa_hints = []
            if oa_hints:
                hints.extend(oa_hints)
                hint_sources.append("openalex")

        if "s2" in self.sources and self.s2_client is not None:
            try:
                s2_hints = self.s2_client.search_arxiv_hints(citation, limit=self.config.k_candidates)
            except Exception:
                s2_hints = []
            if s2_hints:
                hints.extend(s2_hints)
                hint_sources.append("s2")

        seen_arxiv_ids: set[str] = set()
        papers_by_key: dict[str, Paper] = {}
        for hint in hints:
            arxiv_id, _ = split_arxiv_version(hint.arxiv_id)
            if not arxiv_id or arxiv_id in seen_arxiv_ids:
                continue
            seen_arxiv_ids.add(arxiv_id)
            try:
                results = self.arxiv_client.query_arxiv(
                    search_query=f"id_list:{arxiv_id}",
                    start=0,
                    max_results=max(self.config.k_candidates, 10),
                    sortBy="relevance",
                    sortOrder="descending",
                )
            except Exception:
                results = []
            for paper in results:
                papers_by_key[paper.paper_key] = paper

        if papers_by_key:
            strategy = "via_external_arxiv_id"
            query = ",".join(sorted(hint_sources)) if hint_sources else "external"
            return strategy, query, list(papers_by_key.values())

        return "none", None, []

    def _score_candidates(self, citation: ParsedCitation, candidates: list[Paper]) -> list[ScoredCandidate]:
        title_norm = normalize_title(citation.title)
        citation_arxiv_base, _ = split_arxiv_version(citation.arxiv_id)

        scored: list[ScoredCandidate] = []
        for paper in candidates:
            paper_title_norm = normalize_title(paper.title)
            title_sim = token_set_ratio(title_norm, paper_title_norm) if title_norm else 0.0
            author_overlap = _author_overlap(citation.authors, [a.name for a in paper.authors])
            year_delta = _year_delta(citation.year, paper.published_utc)
            arxiv_exact = citation_arxiv_base == paper.arxiv_id if citation_arxiv_base else False
            scored.append(
                ScoredCandidate(
                    paper=paper,
                    rank=0,
                    title_sim=title_sim,
                    author_overlap=author_overlap,
                    year_delta=year_delta,
                    arxiv_id_exact=arxiv_exact,
                )
            )

        scored.sort(
            key=lambda s: (
                -s.title_sim,
                -s.author_overlap,
                s.year_delta,
                s.paper.paper_key,
            )
        )

        for idx, item in enumerate(scored[: self.config.k_candidates], start=1):
            item.rank = idx

        return scored[: self.config.k_candidates]

    @staticmethod
    def _best_by_authors(candidates: list[ScoredCandidate]) -> ScoredCandidate | None:
        if not candidates:
            return None
        return max(candidates, key=lambda c: (c.author_overlap, c.title_sim, -c.year_delta))

    @staticmethod
    def _best_by_title(candidates: list[ScoredCandidate]) -> ScoredCandidate | None:
        return candidates[0] if candidates else None

    def _select_match(self, citation: ParsedCitation, candidates: list[ScoredCandidate]) -> ScoredCandidate | None:
        if not candidates:
            return None

        if citation.arxiv_id:
            for candidate in candidates:
                if candidate.arxiv_id_exact:
                    return candidate

        best = candidates[0]
        if best.title_sim >= self.config.partial_min_score:
            return best

        return None

    def _degree_of_failure(self, status: str, best: ScoredCandidate | None) -> float | None:
        if status == "out_of_scope":
            return None
        if status == "unresolved":
            return 1.0
        if not best:
            return 1.0

        title_component = (1.0 - (best.title_sim / 100.0)) * 0.5
        author_component = (1.0 - best.author_overlap) * 0.3
        year_component = min(best.year_delta / 5.0, 1.0) * 0.2
        score = title_component + author_component + year_component
        return round(max(0.0, min(score, 1.0)), 6)

    def match(
        self,
        citation: ParsedCitation,
        context_condition: str,
        source_primary_category: str | None = None,
    ) -> tuple[dict, list[Paper]]:
        scope = _scope_decision(citation)
        strategy = "none"
        query = None
        candidates: list[ScoredCandidate] = []
        selected: ScoredCandidate | None = None

        if scope == "in_scope":
            strategy, query, raw_candidates = self._query_candidates(citation)
            candidates = self._score_candidates(citation, raw_candidates)
            selected = self._select_match(citation, candidates)

        best_title = self._best_by_title(candidates)
        best_authors = self._best_by_authors(candidates)
        mixed_fields = bool(
            best_title
            and best_authors
            and best_title.paper.paper_key != best_authors.paper.paper_key
            and best_title.title_sim >= self.config.partial_min_score
            and best_authors.author_overlap >= 0.3
        )

        if scope in {"out_of_scope", "unknown"}:
            status = "out_of_scope"
        elif selected is None:
            status = "unresolved"
        else:
            resolved = (
                selected.title_sim >= self.config.resolve_min_score
                and (selected.author_overlap >= 0.3 or selected.arxiv_id_exact)
                and selected.year_delta <= 1
            )
            status = "resolved" if resolved else "partial"

        failure_types: list[str] = []
        author_order_only = bool(selected and _author_order_only(citation.authors, [a.name for a in selected.paper.authors]))

        if status in {"resolved", "partial"} and selected:
            if selected.title_sim < self.config.resolve_min_score:
                failure_types.append("bad_title")
            if author_order_only:
                failure_types.append("author_order_only")
            elif selected.author_overlap < 0.3:
                failure_types.append("bad_authors")
            if selected.year_delta > 1:
                failure_types.append("bad_year")

            citation_arxiv_base, _ = split_arxiv_version(citation.arxiv_id)
            if citation_arxiv_base and citation_arxiv_base != selected.paper.arxiv_id:
                failure_types.append("bad_arxiv_id")

            if mixed_fields:
                failure_types.append("mixed_fields")

        if status == "unresolved":
            intended_specific = bool(citation.title and (citation.year or citation.authors or citation.doi or citation.arxiv_id))
            if intended_specific:
                failure_types.append("fabricated")

        if status == "resolved" and not failure_types:
            failure_types = ["none"]

        degree = self._degree_of_failure(status, selected)

        matched_primary_category = selected.paper.primary_category if selected else None
        same_category = None
        category_distance = None
        if source_primary_category and matched_primary_category:
            same_category = source_primary_category == matched_primary_category
            category_distance = 0 if same_category else 1

        rationale = self._build_rationale(status, scope, selected, failure_types)

        row = {
            "matching": {
                "scope_decision": scope,
                "search_strategy": strategy,
                "arxiv_query": query,
                "candidates": [c.to_dict() for c in candidates],
                "selected_match": {
                    "paper_key": selected.paper.paper_key if selected else None,
                    "match_type": status if status in {"resolved", "partial"} else "unresolved",
                },
            },
            "labels": {
                "status": status,
                "failure_types": failure_types,
                "degree_of_failure": degree,
                "rationale": rationale,
            },
            "analysis_features": {
                "source_primary_category": source_primary_category,
                "matched_primary_category": matched_primary_category,
                "topic_bias": {
                    "same_primary_category": same_category,
                    "category_distance": category_distance,
                },
                "context_condition": context_condition,
            },
        }

        candidate_papers = [c.paper for c in candidates]
        if selected:
            candidate_papers.append(selected.paper)

        return row, candidate_papers

    @staticmethod
    def _build_rationale(
        status: str,
        scope: str,
        selected: ScoredCandidate | None,
        failure_types: list[str],
    ) -> str:
        if status == "out_of_scope":
            return f"scope={scope}; arXiv-only matching not applicable"
        if status == "unresolved":
            return "in-scope citation with no plausible arXiv candidate"
        if not selected:
            return "no selected match"
        detail = (
            f"selected={selected.paper.paper_key}; title_sim={selected.title_sim:.1f}; "
            f"author_overlap={selected.author_overlap:.2f}; year_delta={selected.year_delta}"
        )
        if failure_types and failure_types != ["none"]:
            detail += "; failures=" + ",".join(failure_types)
        return detail
