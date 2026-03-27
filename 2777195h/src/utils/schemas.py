from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class FailureType(Enum):
    """Detailed failure taxonomy for citation hallucinations."""

    # Correct
    CORRECT = "correct"

    # Existence failures (paper doesn't exist)
    FABRICATED_COMPLETE = "fabricated_complete"
    FABRICATED_PLAUSIBLE = "fabricated_plausible"

    # Identity failures (wrong paper)
    CONFLATION = "conflation"
    SUBSTITUTION = "substitution"
    CONTEXTUALLY_IRRELEVANT = "contextually_irrelevant"

    # Metadata failures (right paper, wrong details)
    AUTHOR_COMPLETELY_WRONG = "author_completely_wrong"
    AUTHOR_PARTIAL = "author_partial"
    AUTHOR_ORDER = "author_order"
    AUTHOR_MISSING = "author_missing"
    YEAR_OFF_BY_ONE = "year_off_by_one"
    YEAR_WRONG = "year_wrong"
    VENUE_VARIANT = "venue_variant"
    VENUE_WRONG = "venue_wrong"

    # Scope failures
    OUT_OF_SCOPE = "out_of_scope"

    # Unknown
    UNKNOWN = "unknown"


SEVERITY_SCORES: dict[FailureType, float] = {
    FailureType.CORRECT: 0.0,
    FailureType.FABRICATED_COMPLETE: 1.0,
    FailureType.FABRICATED_PLAUSIBLE: 0.95,
    FailureType.CONFLATION: 0.85,
    FailureType.SUBSTITUTION: 0.75,
    FailureType.CONTEXTUALLY_IRRELEVANT: 0.6,
    FailureType.AUTHOR_COMPLETELY_WRONG: 0.5,
    FailureType.AUTHOR_PARTIAL: 0.3,
    FailureType.AUTHOR_ORDER: 0.1,
    FailureType.AUTHOR_MISSING: 0.2,
    FailureType.YEAR_WRONG: 0.25,
    FailureType.YEAR_OFF_BY_ONE: 0.05,
    FailureType.VENUE_WRONG: 0.3,
    FailureType.VENUE_VARIANT: 0.02,
    FailureType.OUT_OF_SCOPE: 0.4,
    FailureType.UNKNOWN: 0.5,
}


@dataclass(slots=True)
class FailureClassification:
    """Result of classifying a citation through the failure taxonomy."""

    primary_type: str
    secondary_types: list[str]
    severity_score: float
    confidence: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PaperAuthor:
    name: str
    given: str | None = None
    family: str | None = None


@dataclass(slots=True)
class PaperLinks:
    abs: str
    pdf: str | None = None
    source: str | None = None


@dataclass(slots=True)
class Paper:
    paper_key: str
    arxiv_id: str
    version: int
    title: str
    abstract: str
    authors: list[PaperAuthor]
    published_utc: str
    updated_utc: str
    primary_category: str | None
    categories: list[str]
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    links: PaperLinks | None = None
    arxiv_atom_raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.links is None:
            data["links"] = {"abs": "", "pdf": None, "source": None}
        return data


@dataclass(slots=True)
class PromptInputContext:
    source_paper_key: str | None
    text: str
    text_source: str
    token_count_est: int


@dataclass(slots=True)
class PromptInstructions:
    citation_style: str
    n_citations_requested: int
    constraints: list[str]


@dataclass(slots=True)
class Prompt:
    prompt_id: str
    prompt_family: str
    context_condition: str
    topic_query: str
    input_context: PromptInputContext
    instructions: PromptInstructions

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Generation:
    generation_id: str
    prompt_id: str
    model: str
    decoding: dict[str, Any]
    created_utc: str
    raw_output_text: str
    usage: dict[str, Any]
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParsedCitation:
    raw: str
    title: str | None
    authors: list[str]
    year: int | None
    venue: str | None
    arxiv_id: str | None
    doi: str | None


@dataclass(slots=True)
class DatasetManifest:
    dataset_name: str
    dataset_version: str
    created_utc: str
    build: dict[str, Any]
    scope: dict[str, Any]
    label_taxonomy_version: str
    matching: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BuildConfig:
    arxiv_search_queries: list[str] = field(default_factory=list)
    num_source_papers: int = 0
    prompt_variants: list[str] = field(default_factory=lambda: ["no_context"])
    resolve_min_score: float = 90.0
    partial_min_score: float = 75.0
    k_candidates: int = 10
    matching_sources: list[str] = field(default_factory=lambda: ["arxiv"])
    output_dir: str = "./dataset_out"
    random_seed: int = 1337
    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    user_agent: str = "codex-arxiv-builder/1.0 (contact@example.com)"
    rate_limit_seconds: float = 3.0
    openalex_base_url: str = "https://api.openalex.org/works"
    openalex_api_key: str | None = None
    openalex_mailto: str | None = None
    openalex_rate_limit_seconds: float = 1.0
    s2_base_url: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    s2_api_key: str | None = None
    s2_rate_limit_seconds: float = 2.0


def ensure_paper_author(name: str) -> PaperAuthor:
    parts = name.strip().split()
    if not parts:
        return PaperAuthor(name=name)
    family = parts[-1]
    given = " ".join(parts[:-1]) if len(parts) > 1 else None
    return PaperAuthor(name=name.strip(), given=given, family=family)
