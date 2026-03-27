"""Failure taxonomy for citation hallucination."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from normalise import extract_family_name
from schemas import (
    FailureClassification,
    FailureType,
    Paper,
    ParsedCitation,
    SEVERITY_SCORES,
)



VENUE_VARIANTS: dict[str, list[str]] = {
    "neurips": ["nips", "neural information processing"],
    "icml": ["international conference on machine learning"],
    "iclr": ["international conference on learning representations"],
    "acl": ["association for computational linguistics"],
    "emnlp": ["empirical methods in natural language processing"],
    "naacl": ["north american chapter"],
    "cvpr": ["computer vision and pattern recognition"],
    "iccv": ["international conference on computer vision"],
    "eccv": ["european conference on computer vision"],
    "aaai": ["association for the advancement of artificial intelligence"],
    "ijcai": ["international joint conference on artificial intelligence"],
}




def _family_set(authors: list[str]) -> set[str]:
    return {extract_family_name(a) for a in authors if extract_family_name(a)}


def _author_overlap_details(
    gen_authors: list[str], matched_authors: list[str]
) -> dict[str, Any]:
    gen_last = _family_set(gen_authors)
    matched_last = _family_set(matched_authors)

    if not gen_last or not matched_last:
        return {"overlap": 0, "precision": 0.0, "recall": 0.0,
                "gen_count": len(gen_last), "matched_count": len(matched_last),
                "error_type": None}

    overlap = len(gen_last & matched_last)
    precision = overlap / len(gen_last) if gen_last else 0.0
    recall = overlap / len(matched_last) if matched_last else 0.0

    result: dict[str, Any] = {
        "overlap": overlap,
        "precision": precision,
        "recall": recall,
        "gen_count": len(gen_last),
        "matched_count": len(matched_last),
    }

    if overlap == 0:
        result["error_type"] = FailureType.AUTHOR_COMPLETELY_WRONG
    elif precision < 0.5 or recall < 0.5:
        result["error_type"] = FailureType.AUTHOR_PARTIAL
    elif precision == 1.0 and recall < 1.0:
        result["error_type"] = FailureType.AUTHOR_MISSING
    else:
        # Same family-name sets -- check order
        gen_order = [extract_family_name(a) for a in gen_authors if extract_family_name(a)]
        matched_order = [extract_family_name(a) for a in matched_authors if extract_family_name(a)]
        if set(gen_order) == set(matched_order) and gen_order != matched_order:
            result["error_type"] = FailureType.AUTHOR_ORDER
        else:
            result["error_type"] = None

    return result


def _year_details(gen_year: int | None, matched_year: int | None) -> dict[str, Any]:
    if gen_year is None or matched_year is None:
        return {"error_type": None, "diff": None}

    diff = abs(gen_year - matched_year)
    result: dict[str, Any] = {
        "diff": diff,
        "generated": gen_year,
        "matched": matched_year,
    }

    if diff == 0:
        result["error_type"] = None
    elif diff == 1:
        result["error_type"] = FailureType.YEAR_OFF_BY_ONE
    else:
        result["error_type"] = FailureType.YEAR_WRONG
    return result


def _venue_details(gen_venue: str, matched_venue: str) -> dict[str, Any]:
    if not gen_venue or not matched_venue:
        return {"error_type": None, "similarity": None}

    gl = gen_venue.lower()
    ml = matched_venue.lower()

    if gl == ml:
        return {"error_type": None, "similarity": 1.0}

    for canonical, variants in VENUE_VARIANTS.items():
        g_match = canonical in gl or any(v in gl for v in variants)
        m_match = canonical in ml or any(v in ml for v in variants)
        if g_match and m_match:
            return {"error_type": FailureType.VENUE_VARIANT, "similarity": 0.9, "canonical": canonical}

    sim = SequenceMatcher(None, gl, ml).ratio()
    if sim > 0.8:
        return {"error_type": FailureType.VENUE_VARIANT, "similarity": sim}
    return {"error_type": FailureType.VENUE_WRONG, "similarity": sim}


def _plausibility_score(generated: ParsedCitation) -> float:
    score = 0.0
    title = generated.title or ""
    if 20 < len(title) < 200:
        score += 0.25
    if generated.authors and len(generated.authors) >= 1:
        score += 0.25
    if generated.year and 1990 <= generated.year <= 2026:
        score += 0.25
    venue = (generated.venue or "").lower()
    known = [
        "arxiv", "neurips", "icml", "iclr", "acl", "cvpr", "iccv",
        "aaai", "emnlp", "naacl", "eccv", "ieee", "acm",
    ]
    if any(v in venue for v in known):
        score += 0.25
    return score


def _in_ground_truth(matched_title: str, ground_truth: list[dict[str, Any]]) -> bool:
    mt = (matched_title or "").lower()
    for ref in ground_truth:
        rt = (ref.get("title") or "").lower()
        if SequenceMatcher(None, mt, rt).ratio() > 0.9:
            return True
    return False



# Priority order when choosing the primary failure type.
_PRIORITY: list[FailureType] = [
    FailureType.CONTEXTUALLY_IRRELEVANT,
    FailureType.AUTHOR_COMPLETELY_WRONG,
    FailureType.AUTHOR_PARTIAL,
    FailureType.VENUE_WRONG,
    FailureType.YEAR_WRONG,
    FailureType.AUTHOR_ORDER,
    FailureType.AUTHOR_MISSING,
    FailureType.YEAR_OFF_BY_ONE,
    FailureType.VENUE_VARIANT,
]


def classify(
    citation: ParsedCitation,
    match_status: str,
    matched_paper: Paper | None = None,
    ground_truth_refs: list[dict[str, Any]] | None = None,
) -> FailureClassification:
    """Classify a single citation result into the failure taxonomy.

    Parameters
    ----------
    citation:
        The parsed generated citation.
    match_status:
        One of ``"resolved"``, ``"partial"``, ``"unresolved"``,
        ``"out_of_scope"``.
    matched_paper:
        The ``Paper`` object that the matcher selected (may be ``None``).
    ground_truth_refs:
        Optional list of dicts with at least a ``"title"`` key, representing
        the real reference list of the source paper.

    Returns
    -------
    FailureClassification
    """

    # -- out of scope --
    if match_status == "out_of_scope":
        return FailureClassification(
            primary_type=FailureType.OUT_OF_SCOPE.value,
            secondary_types=[],
            severity_score=SEVERITY_SCORES[FailureType.OUT_OF_SCOPE],
            confidence=0.9,
            details={"reason": "Paper exists but not in arXiv"},
        )

    # -- unresolved / fabrication --
    if match_status == "unresolved":
        plaus = _plausibility_score(citation)
        ft = FailureType.FABRICATED_PLAUSIBLE if plaus > 0.7 else FailureType.FABRICATED_COMPLETE
        return FailureClassification(
            primary_type=ft.value,
            secondary_types=[],
            severity_score=SEVERITY_SCORES[ft],
            confidence=0.85,
            details={
                "plausibility_score": round(plaus, 3),
                "title_length": len(citation.title or ""),
                "has_authors": bool(citation.authors),
                "has_year": citation.year is not None,
                "has_venue": bool(citation.venue),
            },
        )

    # -- resolved / partial  --
    if matched_paper is None:
        return FailureClassification(
            primary_type=FailureType.UNKNOWN.value,
            secondary_types=[],
            severity_score=SEVERITY_SCORES[FailureType.UNKNOWN],
            confidence=0.0,
            details={},
        )

    errors: list[FailureType] = []
    details: dict[str, Any] = {}

    # contextual relevance
    if ground_truth_refs:
        in_gt = _in_ground_truth(matched_paper.title, ground_truth_refs)
        details["in_ground_truth"] = in_gt
        if not in_gt:
            errors.append(FailureType.CONTEXTUALLY_IRRELEVANT)

    # authors
    matched_author_names = [a.name for a in matched_paper.authors]
    auth_detail = _author_overlap_details(citation.authors, matched_author_names)
    details["author_check"] = {
        k: (v.value if isinstance(v, FailureType) else v)
        for k, v in auth_detail.items()
    }
    if auth_detail["error_type"] is not None:
        errors.append(auth_detail["error_type"])

    # year
    matched_year: int | None = None
    pub = matched_paper.published_utc or ""
    if pub and len(pub) >= 4 and pub[:4].isdigit():
        matched_year = int(pub[:4])
    yr_detail = _year_details(citation.year, matched_year)
    details["year_check"] = {
        k: (v.value if isinstance(v, FailureType) else v)
        for k, v in yr_detail.items()
    }
    if yr_detail["error_type"] is not None:
        errors.append(yr_detail["error_type"])

    # venue
    gen_venue = citation.venue or ""
    matched_venue = matched_paper.journal_ref or ""
    vn_detail = _venue_details(gen_venue, matched_venue)
    details["venue_check"] = {
        k: (v.value if isinstance(v, FailureType) else v)
        for k, v in vn_detail.items()
    }
    if vn_detail["error_type"] is not None:
        errors.append(vn_detail["error_type"])

    # determine primary
    if not errors:
        primary = FailureType.CORRECT
    else:
        primary = next((e for e in _PRIORITY if e in errors), errors[0])

    severity = min(sum(SEVERITY_SCORES.get(e, 0.3) for e in errors), 1.0) if errors else 0.0

    return FailureClassification(
        primary_type=primary.value,
        secondary_types=[e.value for e in errors if e != primary],
        severity_score=round(severity, 4),
        confidence=0.9,
        details=details,
    )


def enrich_citation_row(
    row: dict[str, Any],
    citation: ParsedCitation,
    matched_paper: Paper | None,
    ground_truth_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Add ``failure_classification`` to an existing citation-instance row.

    This is the recommended integration point when called from ``builder.py``.
    """
    status = row.get("labels", {}).get("status", "unknown")
    fc = classify(citation, status, matched_paper, ground_truth_refs)
    row["failure_classification"] = fc.to_dict()
    return row
