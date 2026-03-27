"""Metric split analysis for citation hallucination evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_prompt_requirements(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    req: dict[str, int] = {}
    for row in load_jsonl(path):
        pid = str(row.get("prompt_id", ""))
        if not pid:
            continue
        n = (((row.get("instructions") or {}).get("n_citations_requested")) or 0)
        if isinstance(n, int) and n > 0:
            req[pid] = n
    return req


def _selected_candidate_scores(row: dict[str, Any]) -> dict[str, float]:
    matching = row.get("matching") or {}
    candidates = matching.get("candidates") or []
    selected = ((matching.get("selected_match") or {}).get("paper_key"))
    if not selected:
        return {"title_sim": 0.0, "author_overlap": 0.0, "year_delta": 99.0}

    for c in candidates:
        if c.get("paper_key") == selected:
            scores = c.get("scores") or {}
            return {
                "title_sim": float(scores.get("title_sim") or 0.0),
                "author_overlap": float(scores.get("author_overlap") or 0.0),
                "year_delta": float(scores.get("year_delta") or 99.0),
            }
    return {"title_sim": 0.0, "author_overlap": 0.0, "year_delta": 99.0}


def _is_malformed(row: dict[str, Any]) -> bool:
    parsed = ((row.get("generated_citation") or {}).get("parsed") or {})
    title = str(parsed.get("title") or "").strip()
    authors = parsed.get("authors") or []
    arxiv_id = str(parsed.get("arxiv_id") or "").strip()
    doi = str(parsed.get("doi") or "").strip()
    return (not title) and (not arxiv_id) and (not doi) and (len(authors) == 0)


def _primary_failure_type(row: dict[str, Any]) -> str:
    fc = row.get("failure_classification") or {}
    return str(fc.get("primary_type") or "")


def _is_exact_match(row: dict[str, Any]) -> bool:
    primary = _primary_failure_type(row)
    if primary == "correct":
        return True
    status = str((row.get("labels") or {}).get("status") or "")
    if status != "resolved":
        return False
    failure_types = (row.get("labels") or {}).get("failure_types") or []
    return failure_types == ["none"]


def _is_supported_proxy(row: dict[str, Any]) -> bool:
    labels = row.get("labels") or {}
    status = str(labels.get("status") or "")
    if status not in {"resolved", "partial"}:
        return False

    primary = _primary_failure_type(row)
    if primary in {"contextually_irrelevant", "out_of_scope"}:
        return False

    matching = row.get("matching") or {}
    selected_key = ((matching.get("selected_match") or {}).get("paper_key"))
    if not selected_key:
        return False

    parsed = ((row.get("generated_citation") or {}).get("parsed") or {})
    has_arxiv = bool(parsed.get("arxiv_id"))
    scores = _selected_candidate_scores(row)
    if status == "resolved":
        return True
    return (
        scores["title_sim"] >= 90.0
        and (scores["author_overlap"] >= 0.3 or has_arxiv)
        and scores["year_delta"] <= 1.0
    )


def _context_of(row: dict[str, Any]) -> str:
    return str(((row.get("analysis_features") or {}).get("context_condition")) or "unknown")


def analyze_metric_split(
    instances: list[dict[str, Any]],
    prompt_requirements: dict[str, int] | None = None,
) -> dict[str, Any]:
    prompt_requirements = prompt_requirements or {}

    total = len(instances)
    exact = 0
    near_miss = 0
    fabricated = 0
    malformed = 0
    wrong_but_real = 0
    out_of_scope = 0
    supported = 0
    matched_total = 0
    in_scope_total = 0
    retrieval_backed_supported = 0

    per_prompt_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_context: dict[str, dict[str, int]] = defaultdict(lambda: {
        "total": 0,
        "exact": 0,
        "near_miss": 0,
        "fabricated": 0,
        "supported": 0,
    })

    for row in instances:
        labels = row.get("labels") or {}
        status = str(labels.get("status") or "unknown")
        primary = _primary_failure_type(row)
        context = _context_of(row)

        by_context[context]["total"] += 1
        per_prompt_rows[str(row.get("prompt_id") or "unknown")].append(row)

        if status == "out_of_scope":
            out_of_scope += 1
            continue

        in_scope_total += 1
        malformed_row = _is_malformed(row)
        if malformed_row:
            malformed += 1

        if status in {"resolved", "partial"}:
            matched_total += 1
            if _is_exact_match(row):
                exact += 1
                by_context[context]["exact"] += 1
            else:
                near_miss += 1
                by_context[context]["near_miss"] += 1
            if primary in {"contextually_irrelevant", "substitution", "conflation"}:
                wrong_but_real += 1
        elif status == "unresolved":
            fabricated += 1
            by_context[context]["fabricated"] += 1

        if _is_supported_proxy(row):
            supported += 1
            by_context[context]["supported"] += 1
            retrieval = row.get("retrieval_context") or {}
            selected = ((row.get("matching") or {}).get("selected_match") or {}).get("paper_key")
            retrieved_keys = set(retrieval.get("retrieved_paper_keys") or [])
            if retrieval.get("rag_used") and selected and selected in retrieved_keys:
                retrieval_backed_supported += 1

    # Coverage analogues per prompt (unique supported/matched over requested citations).
    per_prompt_cov_match: list[float] = []
    per_prompt_cov_support: list[float] = []
    coverage_rows: dict[str, dict[str, Any]] = {}
    for pid, rows in per_prompt_rows.items():
        required = int(prompt_requirements.get(pid) or len(rows) or 1)
        matched_keys = {
            ((r.get("matching") or {}).get("selected_match") or {}).get("paper_key")
            for r in rows
            if ((r.get("matching") or {}).get("selected_match") or {}).get("paper_key")
        }
        supported_keys = {
            ((r.get("matching") or {}).get("selected_match") or {}).get("paper_key")
            for r in rows
            if _is_supported_proxy(r)
            and ((r.get("matching") or {}).get("selected_match") or {}).get("paper_key")
        }
        cov_match = min(len(matched_keys) / required, 1.0)
        cov_support = min(len(supported_keys) / required, 1.0)
        per_prompt_cov_match.append(cov_match)
        per_prompt_cov_support.append(cov_support)
        coverage_rows[pid] = {
            "required_citations": required,
            "unique_matched": len(matched_keys),
            "unique_supported": len(supported_keys),
            "coverage_match": round(cov_match, 4),
            "coverage_support": round(cov_support, 4),
        }

    by_context_report: dict[str, dict[str, Any]] = {}
    for ctx, c in sorted(by_context.items()):
        t = c["total"] or 1
        by_context_report[ctx] = {
            "total": c["total"],
            "citation_precision_strict": round(c["exact"] / t, 4),
            "citation_precision_relaxed": round((c["exact"] + c["near_miss"]) / t, 4),
            "fabrication_rate": round(c["fabricated"] / t, 4),
            "support_proxy_rate": round(c["supported"] / t, 4),
        }

    return {
        "counts": {
            "total_citations": total,
            "in_scope_citations": in_scope_total,
            "exact_match": exact,
            "near_miss_metadata": near_miss,
            "wrong_but_real": wrong_but_real,
            "fabricated": fabricated,
            "malformed_unparseable": malformed,
            "out_of_scope": out_of_scope,
            "supported_proxy": supported,
            "retrieval_backed_supported_proxy": retrieval_backed_supported,
        },
        "metrics": {
            "citation_precision_strict": round(exact / in_scope_total, 4) if in_scope_total else 0.0,
            "citation_precision_relaxed": round((exact + near_miss) / in_scope_total, 4) if in_scope_total else 0.0,
            "fabrication_rate": round(fabricated / in_scope_total, 4) if in_scope_total else 0.0,
            "wrong_but_real_rate": round(wrong_but_real / in_scope_total, 4) if in_scope_total else 0.0,
            "support_proxy_rate_in_scope": round(supported / in_scope_total, 4) if in_scope_total else 0.0,
            "support_proxy_rate_matched": round(supported / matched_total, 4) if matched_total else 0.0,
            "coverage_match_avg": round(mean(per_prompt_cov_match), 4) if per_prompt_cov_match else 0.0,
            "coverage_support_avg": round(mean(per_prompt_cov_support), 4) if per_prompt_cov_support else 0.0,
        },
        "by_context": by_context_report,
        "per_prompt_coverage": coverage_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Precision/coverage/support metric split")
    parser.add_argument("--input", required=True, help="Path to citation_instances.jsonl")
    parser.add_argument("--prompts", help="Optional prompts.jsonl for required citation counts")
    parser.add_argument("--output", help="Optional output path")
    args = parser.parse_args()

    instances = load_jsonl(Path(args.input))
    prompt_reqs = load_prompt_requirements(Path(args.prompts)) if args.prompts else {}
    report = analyze_metric_split(instances, prompt_reqs)
    print(json.dumps(report, indent=2))

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
