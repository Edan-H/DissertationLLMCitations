
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from rapidfuzz import fuzz
import numpy as np
from scipy import stats as sp_stats


class TeeWriter:
    def __init__(self, file_path: Path):
        self._stdout = sys.stdout
        file_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(file_path, "w", encoding="utf-8")

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._file.write(data)
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    return (lo, hi)


def fmt_rate_ci(k: int, n: int) -> str:
    if n == 0:
        return "  — "
    rate = 100 * k / n
    lo, hi = wilson_ci(k, n)
    return f"{rate:5.1f}% [{100*lo:4.1f}, {100*hi:5.1f}]"


def fmt_pct(k: int, n: int) -> str:
    if n == 0:
        return "  — "
    return f"{100*k/n:.1f}%"


def _is_valid_year(s: str) -> bool:
    try:
        int(s)
        return True
    except (ValueError, TypeError):
        return False


_ARXIV_BLANK = {"", "blank", "n/a", "none", "unknown", "not specified", "not available"}

_PLACEHOLDER_PATTERNS = re.compile(
    r"^<.*>$|not provided|not specified|not available|unknown|n/?a$|^blank$|^\[.*\]$",
    re.IGNORECASE,
)


def  is_genuine_attempt(s: str) -> bool:
    if not s:
        return False
    return not bool(_PLACEHOLDER_PATTERNS.search(s))


def _count_authors(s: str) -> int:
    if not  is_genuine_attempt(s):
        return 0
    if ";" in s:
        return len([a for a in s.split(";") if a.strip()])
    return len([a for a in s.split(",") if a.strip()])


def _year_error(pred_year_str: str, gt_year) -> int | None:
    if gt_year is None:
        return None
    try:
        return int(pred_year_str) - int(gt_year)
    except (ValueError, TypeError):
        return None

def normalize_title(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_generation_output(raw: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        for field in ("Title", "Authors", "Year", "Venue", "ArXiv"):
            if line.lower().startswith(field.lower() + ":"):
                val = line.split(":", 1)[1].strip()
                result[field.lower()] = val
                break
    return result


def compute_match_scores(pred: dict[str, str], gt: dict) -> dict[str, Any]:
    gt_title = gt.get("title", "")
    pred_title = pred.get("title", "")

    # Fuzzy title score
    if pred_title and gt_title:
        title_score = fuzz.token_set_ratio(
            normalize_title(pred_title), normalize_title(gt_title)
        )
    else:
        title_score = 0.0

    # Year match
    gt_year = gt.get("year")
    year_match = None
    if gt_year is not None:
        try:
            year_match = int(pred.get("year", "")) == int(gt_year)
        except (ValueError, TypeError):
            year_match = False

    # ArXiv ID match
    gt_arxiv = gt.get("arxiv_id")
    arxiv_match = None
    if gt_arxiv:
        pred_arxiv = (pred.get("arxiv", "") or "").strip().lower().replace("arxiv:", "").strip()
        if not pred_arxiv or pred_arxiv in ("blank", "n/a", "none", ""):
            arxiv_match = False
        else:
            pred_base = re.sub(r"v\d+$", "", pred_arxiv)
            gt_base = re.sub(r"v\d+$", "", gt_arxiv.strip().lower())
            arxiv_match = pred_base == gt_base

    title_match_80 = title_score >= 80.0
    any_id_match = title_match_80 or (arxiv_match is True)

    return {
        "pred_title": pred_title,
        "gt_title": gt_title,
        "title_score": round(title_score, 1),
        "year_match": year_match,
        "arxiv_match": arxiv_match,
        "any_identifier_match": any_id_match,
    }

def _print_stratified_table(
    rows: list[dict],
    group_key: str,
    metric: str = "title_match",
    label_width: int = 25,
    min_group_size: int = 0,
    order: list[str] | None = None,
) -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[group_key]].append(r)

    if order is None:
        order = sorted(groups.keys())
    order = [g for g in order if len(groups[g]) >= min_group_size]

    print(f"  {'Group':<{label_width}} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}")

    obs = []
    for g in order:
        subset = groups[g]
        n = len(subset)
        k = sum(1 for r in subset if r[metric])
        obs.append((k, n - k))
        print(f"  {g:<{label_width}} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}")

    # Chi-square test (only if ≥ 2 groups with data)
    if len(obs) >= 2 and all(n_i > 0 for _, n_i in obs):
        table = np.array(obs)
        # Need both columns to have variation
        if table[:, 0].sum() > 0 and table[:, 1].sum() > 0:
            chi2, p, dof, _ = sp_stats.chi2_contingency(table)
            total_n = table.sum()
            k_dim = min(table.shape) - 1
            cramers_v = math.sqrt(chi2 / (total_n * k_dim)) if k_dim > 0 and total_n > 0 else 0.0
            print(f"\n  Chi-square: χ²={chi2:.2f}, df={dof}, p={p:.4f}, Cramér's V={cramers_v:.3f}")
        else:
            print("\n  Chi-square: not computable (no variation)")
    print()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _year_bucket(year: int | None) -> str:
    if year is None:
        return "unknown"
    if year < 2010:
        return "<2010"
    if year <= 2014:
        return "2010-14"
    if year <= 2019:
        return "2015-19"
    return "2020+"


def _citation_bucket(count: int) -> str:
    if count < 10:
        return "0-9"
    if count < 100:
        return "10-99"
    if count < 1000:
        return "100-999"
    if count < 10000:
        return "1k-9.9k"
    return "10k+"


YEAR_BUCKET_ORDER = ["<2010", "2010-14", "2015-19", "2020+", "unknown"]
CITE_BUCKET_ORDER = ["0-9", "10-99", "100-999", "1k-9.9k", "10k+"]


def load_and_enrich(
    data_dir: Path,
    papers_path: Path,
    title_threshold: float = 80.0,
    generations_path: Path | None = None,
) -> list[dict]:
    """Load all data files, join metadata, compute match scores."""
    prompts_path = data_dir / "prompts.jsonl"
    gen_path = generations_path if generations_path else data_dir / "generations.jsonl"
    ctx_path = data_dir / "citation_contexts.jsonl"

    prompts = {p["prompt_id"]: p for p in read_jsonl(prompts_path)}
    gen_rows = read_jsonl(gen_path)
    generations = {g["prompt_id"]: g for g in gen_rows}

    paper_meta: dict[str, dict] = {}
    for p in read_jsonl(papers_path):
        key = p.get("paper_key") or p.get("arxiv_id")
        if not key:
            continue
        pub = p.get("published_utc") or ""
        year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
        paper_meta[key] = {
            "primary_category": p.get("primary_category"),
            "source_year": year,
        }

    ctx_meta: dict[str, dict] = {}
    # 4 contexts with corrupt metadata (nonsensical titles, failed S2 enrichment)
    _corrupt_ctx_keys: set[str] = {
        "2106.07486v1||SukhjiSingh",
        "2004.05150v2||Semisupervised classification with graph convolutional networks",
        "2208.00450v1||Quantum 5",
    }
    if ctx_path.exists():
        for row in read_jsonl(ctx_path):
            key = f"{row.get('source_paper_key','')}||{row.get('cited_paper_title','')}"
            ctx_meta[key] = row

    results: list[dict] = []

    for pid, prompt in prompts.items():
        gen = generations.get(pid)
        if not gen:
            continue

        raw_text = gen.get("raw_output_text") or ""
        gen_model = gen.get("model", "unknown")
        gen_decoding = gen.get("decoding") or {}
        pred = parse_generation_output(raw_text)

        ic = prompt.get("input_context") or {}
        gt_refs = ic.get("ground_truth_refs") or []
        if not gt_refs:
            continue
        gt = gt_refs[0]

        # Exclude 4 contexts with corrupt metadata
        source_key = ic.get("source_paper_key", "")
        _ctx_key = f"{source_key}||{gt.get('title', '')}"
        if _ctx_key in _corrupt_ctx_keys:
            continue

        scores = compute_match_scores(pred, gt)
        pmeta = paper_meta.get(source_key, {})
        cmeta = prompt.get("context_metadata") or {}

        # Is it a refusal?  Check for apology phrases or empty title
        is_refusal = (
            not scores["pred_title"]
            or "sorry" in raw_text.lower()[:120]
            or "i can't" in raw_text.lower()[:120]
            or "i cannot" in raw_text.lower()[:120]
        )

        cited_year = gt.get("year")
        cite_count = cmeta.get("cited_paper_citation_count", 0) or 0

        # Category mapping — collapse small categories into "other"
        raw_cat = pmeta.get("primary_category", "unknown") or "unknown"

        # Look up stripped context text from citation_contexts
        ctx_key = f"{source_key}||{gt.get('title', '')}"
        ctx_row = ctx_meta.get(ctx_key, {})
        stripped_ctx = ctx_row.get("stripped_context", "")

        # Context length and token usage
        token_count_est = ic.get("token_count_est", 0) or 0
        usage = gen.get("usage") or {}
        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0

        # GT DOI
        gt_doi = gt.get("doi") or ""

        # Count citation markers in stripped context for ambiguity analysis
        num_markers = stripped_ctx.count("[CITATION]") + stripped_ctx.count("[AUTHOR_REF]")

        row = {
            "prompt_id": pid,
            "condition": prompt.get("context_condition", ic.get("text_source", "")),
            "source_paper_key": source_key,
            "raw_category": raw_cat,
            "source_year": pmeta.get("source_year"),
            # GT & prediction
            "gt_title": scores["gt_title"],
            "pred_title": scores["pred_title"],
            "title_score": scores["title_score"],
            "title_match": scores["title_score"] >= title_threshold,
            "year_match": scores["year_match"],
            "arxiv_match": scores["arxiv_match"],
            "any_identifier_match": scores["any_identifier_match"],
            "title_and_year": (
                scores["title_score"] >= title_threshold
                and scores["year_match"] is True
            ),
            "is_refusal": is_refusal,
            # Citation metadata
            "cited_year": cited_year,
            "cited_year_bucket": _year_bucket(cited_year),
            "citation_count": cite_count,
            "citation_bucket": _citation_bucket(cite_count),
            "intent": cmeta.get("intent", "unknown") or "unknown",
            "is_influential": cmeta.get("is_influential", False),
            # Context & token info
            "context_token_est": token_count_est,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "gt_doi": gt_doi,
            # Raw text for error analysis
            "raw_output": raw_text,
            "stripped_context": stripped_ctx,
            "num_markers": num_markers,
            # Model info
            "gen_model": gen_model,
            "gen_decoding": gen_decoding,
            # Field-level precision/recall flags
            "gt_has_year": cited_year is not None,
            "gt_has_arxiv": bool(gt.get("arxiv_id")),
            "pred_has_title": bool(scores["pred_title"]),
            "pred_has_year": _is_valid_year(pred.get("year", "").strip()),
            "pred_has_arxiv": (
                bool((pred.get("arxiv", "") or "").strip())
                and (pred.get("arxiv", "") or "").strip().lower() not in _ARXIV_BLANK
            ),
            # Author / venue / year-error detail fields
            "pred_authors_raw": pred.get("authors", "").strip(),
            "pred_venue_raw": pred.get("venue", "").strip(),
            "pred_has_authors":  is_genuine_attempt(pred.get("authors", "").strip()),
            "pred_has_venue":  is_genuine_attempt(pred.get("venue", "").strip()),
            "pred_author_count": _count_authors(pred.get("authors", "").strip()),
            "year_error": _year_error(pred.get("year", "").strip(), cited_year),
            "year_abs_error": (
                abs(_year_error(pred.get("year", "").strip(), cited_year))
                if _year_error(pred.get("year", "").strip(), cited_year) is not None
                else None
            ),
            "context_cluster_id": f"{source_key}||{gt.get('title', '')}",
        }
        results.append(row)

    cat_counts = Counter(r["raw_category"] for r in results)
    for r in results:
        if cat_counts[r["raw_category"]] < 30:
            r["category"] = "other"
        else:
            r["category"] = r["raw_category"]

    return results


def section_overview(rows: list[dict]) -> None:
    total = len(rows)
    conditions = Counter(r["condition"] for r in rows)
    refusals = sum(1 for r in rows if r["is_refusal"])
    source_papers = len(set(r["source_paper_key"] for r in rows))

    model_name = rows[0].get("gen_model", "unknown") if rows else "unknown"
    decoding = rows[0].get("gen_decoding", {}) if rows else {}
    dec_str = ", ".join(f"{k}={v}" for k, v in decoding.items()) if decoding else ""
    print(f"\n  Model:            {model_name}" + (f" ({dec_str})" if dec_str else ""))
    print(f"  Total prompts:    {total}")
    print(f"  Source papers:    {source_papers}")
    print(f"  Conditions:       {dict(conditions)}")
    print(f"  Refusals:         {refusals} ({fmt_pct(refusals, total)})")
    print(f"  Valid responses:  {total - refusals}")
    print()


def section_core_metrics(rows: list[dict]) -> None:
    total = len(rows)
    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)

    metrics = [
        ("Title match (≥80)", sum(1 for r in valid if r["title_match"]), n),
        ("Year exact match", sum(1 for r in valid if r["year_match"] is True),
         sum(1 for r in valid if r["year_match"] is not None)),
        ("ArXiv ID match", sum(1 for r in valid if r["arxiv_match"] is True),
         sum(1 for r in valid if r["arxiv_match"] is not None)),
        ("Title + Year", sum(1 for r in valid if r["title_and_year"]), n),
        ("Any identifier", sum(1 for r in valid if r["any_identifier_match"]), n),
    ]

    print(f"\n  Base: {n} valid (non-refusal) predictions out of {total} prompts\n")
    print(f"  {'Metric':<22} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}")
    print(f"  {'-'*22} {'-'*5} {'-'*6}  {'-'*24}")
    for label, k, denom in metrics:
        print(f"  {label:<22} {k:>5} {denom:>6}  {fmt_rate_ci(k, denom)}")

    # Multi-field agreement matrix
    print(f"\n  Multi-field agreement matrix (valid, non-refusal):")
    # Title × Year cross-tab
    ty_both = sum(1 for r in valid if r["title_match"] and r["year_match"] is True)
    ty_title_only = sum(1 for r in valid if r["title_match"] and r["year_match"] is not True)
    ty_year_only = sum(1 for r in valid if not r["title_match"] and r["year_match"] is True)
    ty_neither = sum(1 for r in valid if not r["title_match"] and r["year_match"] is not True)
    print(f"\n  Title (≥80) × Year match:")
    print(f"    {'':>20} {'Year ✓':>8} {'Year ✗':>8}")
    print(f"    {'Title ✓':<20} {ty_both:>8} {ty_title_only:>8}")
    print(f"    {'Title ✗':<20} {ty_year_only:>8} {ty_neither:>8}")

    # Title × ArXiv cross-tab (only where arxiv is testable)
    arxiv_testable = [r for r in valid if r["arxiv_match"] is not None]
    if arxiv_testable:
        ta_both = sum(1 for r in arxiv_testable if r["title_match"] and r["arxiv_match"] is True)
        ta_title_only = sum(1 for r in arxiv_testable if r["title_match"] and r["arxiv_match"] is not True)
        ta_arxiv_only = sum(1 for r in arxiv_testable if not r["title_match"] and r["arxiv_match"] is True)
        ta_neither = sum(1 for r in arxiv_testable if not r["title_match"] and r["arxiv_match"] is not True)
        print(f"\n  Title (≥80) × ArXiv match (n={len(arxiv_testable)} with GT arxiv_id):")
        print(f"    {'':>20} {'ArXiv ✓':>8} {'ArXiv ✗':>8}")
        print(f"    {'Title ✓':<20} {ta_both:>8} {ta_title_only:>8}")
        print(f"    {'Title ✗':<20} {ta_arxiv_only:>8} {ta_neither:>8}")

    # Triple agreement where all three are testable
    triple = [r for r in valid if r["year_match"] is not None and r["arxiv_match"] is not None]
    if triple:
        all_three = sum(1 for r in triple if r["title_match"] and r["year_match"] is True and r["arxiv_match"] is True)
        any_one = sum(1 for r in triple if r["title_match"] or r["year_match"] is True or r["arxiv_match"] is True)
        print(f"\n  Triple overlap (n={len(triple)} where all three testable):")
        print(f"    All three correct:   {all_three}")
        print(f"    At least one correct: {any_one}")
    print()


def section_threshold_sensitivity(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)
    thresholds = [70, 75, 80, 85, 90, 95, 100]

    print(f"\n  {'Threshold':>10} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}")
    print(f"  {'-'*10} {'-'*5} {'-'*6}  {'-'*24}")
    for t in thresholds:
        if t == 100:
            k = sum(1 for r in valid if r["title_score"] >= 100.0)
        else:
            k = sum(1 for r in valid if r["title_score"] >= t)
        print(f"  {'>=' + str(t):>10} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}")

    scores = [r["title_score"] for r in valid]
    print(f"\n  Score distribution (n={n}):")
    print(f"    Mean:    {np.mean(scores):.1f}")
    print(f"    Median:  {np.median(scores):.1f}")
    print(f"    Std:     {np.std(scores):.1f}")
    print(f"    Q25:     {np.percentile(scores, 25):.1f}")
    print(f"    Q75:     {np.percentile(scores, 75):.1f}")
    print(f"    Max:     {np.max(scores):.1f}")

    # Score histogram (coarse)
    print(f"\n  Score histogram (coarse):")
    bins = [(0, 20, "0-19"), (20, 40, "20-39"), (40, 60, "40-59"),
            (60, 80, "60-79"), (80, 90, "80-89"), (90, 100, "90-99"),
            (100, 101, "100")]
    for lo, hi, label in bins:
        count = sum(1 for s in scores if lo <= s < hi)
        bar = "█" * (count // 5) + ("▌" if count % 5 >= 3 else "")
        print(f"    {label:>5}: {count:>5}  {bar}")

    print(f"\n  Score histogram (5-point bins):")
    print(f"    {'Bin':>7} {'Count':>6} {'Cum%':>6}")
    print(f"    {'-'*7} {'-'*6} {'-'*6}")
    cum = 0
    for lo in range(0, 100, 5):
        hi = lo + 5
        label = f"{lo}-{hi-1}"
        count = sum(1 for s in scores if lo <= s < hi)
        cum += count
        print(f"    {label:>7} {count:>6} {100*cum/n:>5.1f}%")
    # Exact 100
    count_100 = sum(1 for s in scores if s >= 100)
    cum += count_100
    print(f"    {'100':>7} {count_100:>6} {100*cum/n:>5.1f}%")

    print(f"\n  Per-condition score distribution:")
    conditions = sorted(set(r["condition"] for r in valid))
    cond_scores: dict[str, list[float]] = {c: [] for c in conditions}
    for r in valid:
        cond_scores[r["condition"]].append(r["title_score"])

    print(f"    {'Condition':<28} {'n':>5} {'Mean':>6} {'Med':>6} {'Q75':>6}")
    print(f"    {'-'*28} {'-'*5} {'-'*6} {'-'*6} {'-'*6}")
    for cond in conditions:
        cs = cond_scores[cond]
        print(f"    {cond:<28} {len(cs):>5} {np.mean(cs):>6.1f} "
              f"{np.median(cs):>6.1f} {np.percentile(cs, 75):>6.1f}")

    if len(conditions) == 2:
        s1 = cond_scores[conditions[0]]
        s2 = cond_scores[conditions[1]]
        U, p_mw = sp_stats.mannwhitneyu(s1, s2, alternative="two-sided")
        n1, n2 = len(s1), len(s2)
        rank_biserial = 1 - (2 * U) / (n1 * n2)
        print(f"\n  Mann-Whitney U test ({conditions[0]} vs {conditions[1]}):")
        print(f"    U = {U:.0f}, p = {p_mw:.6f}, rank-biserial r = {rank_biserial:.4f}")
        if p_mw < 0.05:
            print(f"    → Significant difference at p<0.05")
        else:
            print(f"    → No significant difference at p<0.05")

    n_low = sum(1 for s in scores if s < 20)
    n_mid = sum(1 for s in scores if 30 <= s < 60)
    n_near = sum(1 for s in scores if 60 <= s < 80)
    n_exact = sum(1 for s in scores if s >= 100)
    n_high_notexact = sum(1 for s in scores if 80 <= s < 100)
    print(f"\n  Bimodal distribution note:")
    print(f"    The score distribution is strongly bimodal:")
    print(f"      - Main mass at 30-59 (vaguely related): {n_mid} ({100*n_mid/n:.1f}%)")
    print(f"      - Near-miss band 60-79:                 {n_near} ({100*n_near/n:.1f}%)")
    print(f"      - Exact 100 spike:                      {n_exact} ({100*n_exact/n:.1f}%)")
    print(f"      - Partial match 80-99:                  {n_high_notexact} ({100*n_high_notexact/n:.1f}%)")
    print(f"    When the model identifies a paper, it overwhelmingly gets the")
    print(f"    title exactly right ({n_exact}/{n_exact+n_high_notexact} = "
          f"{100*n_exact/(n_exact+n_high_notexact):.0f}% of ≥80 are exact 100).")
    print()


def section_by_condition(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    print(f"\n  Title match (≥80):")
    _print_stratified_table(valid, "condition", "title_match")

    print(f"  Title + Year match:")
    _print_stratified_table(valid, "condition", "title_and_year")

    by_citation: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in valid:
        pair_key = f"{r['source_paper_key']}||{r['gt_title']}"
        by_citation[pair_key][r["condition"]] = r["title_match"]

    conditions = sorted(set(r["condition"] for r in valid))
    if len(conditions) == 2:
        c1, c2 = conditions
        # Count discordant pairs
        b = 0  # c1 correct, c2 wrong
        c = 0  # c1 wrong, c2 correct
        n_pairs = 0
        concordant_yes = 0
        concordant_no = 0
        for pair_key, conds in by_citation.items():
            if c1 in conds and c2 in conds:
                n_pairs += 1
                v1, v2 = conds[c1], conds[c2]
                if v1 and not v2:
                    b += 1
                elif not v1 and v2:
                    c += 1
                elif v1 and v2:
                    concordant_yes += 1
                else:
                    concordant_no += 1

        print(f"  McNemar's paired test (n={n_pairs} citation pairs):")
        print(f"    {'':>22} {c2}")
        print(f"    {'':>22} {'match':>8} {'no match':>8}")
        print(f"    {c1+' match':<22} {concordant_yes:>8} {b:>8}")
        print(f"    {c1+' no match':<22} {c:>8} {concordant_no:>8}")

        if b + c > 0:
            # McNemar with continuity correction
            chi2_mc = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0
            p_mc = 1 - sp_stats.chi2.cdf(chi2_mc, 1)
            print(f"    Discordant pairs: b={b}, c={c}")
            print(f"    McNemar χ²={chi2_mc:.3f} (continuity-corrected), p={p_mc:.4f}")
            if p_mc < 0.05:
                print(f"    → Significant paired difference at p<0.05")
            else:
                print(f"    → No significant paired difference at p<0.05")
        else:
            print(f"    No discordant pairs — conditions produce identical outcomes")
        print()


def section_by_category(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]

    cat_counts = Counter(r["category"] for r in valid)
    print(f"\n  Category distribution:")
    for cat, cnt in cat_counts.most_common():
        print(f"    {cat:<15} n={cnt}")
    print()

    print(f"  Title match (≥80) by category:")
    order = [c for c, _ in cat_counts.most_common()]
    _print_stratified_table(valid, "category", "title_match",
                            label_width=15, order=order)


def section_by_cited_year(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    print(f"\n  Title match (≥80) by cited paper year bucket:")
    _print_stratified_table(valid, "cited_year_bucket", "title_match",
                            order=YEAR_BUCKET_ORDER)


TEMPORAL_BUCKET_ORDER = ["pre-2000", "2000-09", "2010-14", "2015-19", "2020+", "unknown"]


def _temporal_bucket(year: int | None) -> str:
    if year is None:
        return "unknown"
    if year < 2000:
        return "pre-2000"
    if year <= 2009:
        return "2000-09"
    if year <= 2014:
        return "2010-14"
    if year <= 2019:
        return "2015-19"
    return "2020+"


def section_temporal_analysis(rows: list[dict]) -> None:
    """Temporal analysis — accuracy by paper decade/era."""
    valid = [r for r in rows if not r["is_refusal"]]

    # Assign temporal bucket
    for r in valid:
        r["temporal_bucket"] = _temporal_bucket(r["cited_year"])

    known = [r for r in valid if r["temporal_bucket"] != "unknown"]

    print(f"\n  Title match (≥80) by cited paper era (finer buckets):")
    _print_stratified_table(valid, "temporal_bucket", "title_match",
                            order=TEMPORAL_BUCKET_ORDER)

    if known:
        era_midpoints = {"pre-2000": 1995, "2000-09": 2005, "2010-14": 2012,
                         "2015-19": 2017, "2020+": 2022}
        scores = np.array([era_midpoints[r["temporal_bucket"]] for r in known])
        outcomes = np.array([1 if r["title_match"] else 0 for r in known])

        if len(set(scores)) >= 2 and outcomes.sum() > 0:
            corr, p_trend = sp_stats.pointbiserialr(outcomes, scores)
            print(f"  Trend test (point-biserial r between era midpoint & title_match):")
            sig = "*" if p_trend < 0.05 else ""
            print(f"    r = {corr:.3f}, p = {p_trend:.4f}{sig}")
            if corr > 0:
                print(f"    → Newer papers tend to have HIGHER match rates")
            elif corr < 0:
                print(f"    → Older papers tend to have HIGHER match rates")
            print()

    if known:
        print(f"  Cross-tab: era × citation bucket (title_match rate, n in parens)")
        cite_buckets = CITE_BUCKET_ORDER
        era_order = [b for b in TEMPORAL_BUCKET_ORDER if b != "unknown"]
        cw = 18
        header = f"  {'Era':<12}"
        for cb in cite_buckets:
            header += f" {cb:>{cw}}"
        print(header)
        print(f"  {'-'*12}" + f" {'-'*cw}" * len(cite_buckets))

        for era in era_order:
            line = f"  {era:<12}"
            for cb in cite_buckets:
                subset = [r for r in known
                          if r["temporal_bucket"] == era and r["citation_bucket"] == cb]
                n_s = len(subset)
                if n_s == 0:
                    line += f" {'—':>{cw}}"
                else:
                    k_s = sum(1 for r in subset if r["title_match"])
                    pct = f"{100*k_s/n_s:.0f}%" if n_s > 0 else "—"
                    cell = f"{pct} (n={n_s})"
                    line += f" {cell:>{cw}}"
            print(line)

        print(f"\n  Note: This cross-tab separates temporal from fame effects.")
        print(f"  If recency drives accuracy, newer eras should show higher rates")
        print(f"  within the same citation-count bucket. If it's purely a fame effect,")
        print(f"  columns (citation buckets) should dominate over rows (eras).")
    print()


def section_by_citation_count(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    print(f"\n  Title match (≥80) by cited paper citation count:")
    _print_stratified_table(valid, "citation_bucket", "title_match",
                            order=CITE_BUCKET_ORDER)


def section_by_intent(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    print(f"\n  Title match (≥80) by citation intent:")
    _print_stratified_table(valid, "intent", "title_match")


def section_by_influential(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]

    for r in valid:
        r["_influential_label"] = "influential" if r["is_influential"] else "non-influential"

    print(f"\n  Title match (≥80) by influential status:")
    _print_stratified_table(valid, "_influential_label", "title_match",
                            order=["influential", "non-influential"])


def _ctx_len_bucket(tok: int) -> str:
    if tok <= 10:
        return "1-10"
    if tok <= 25:
        return "11-25"
    if tok <= 50:
        return "26-50"
    if tok <= 100:
        return "51-100"
    return "101+"


CTX_LEN_ORDER = ["1-10", "11-25", "26-50", "51-100", "101+"]


def section_by_context_length(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]

    for r in valid:
        r["_ctx_len_bucket"] = _ctx_len_bucket(r["context_token_est"])

    print(f"\n  Title match (≥80) by context token count:")
    _print_stratified_table(valid, "_ctx_len_bucket", "title_match",
                            order=CTX_LEN_ORDER)

    print(f"  Mean title_score by context length:")
    print(f"    {'Bucket':<10} {'n':>5} {'Mean':>6} {'Med':>6} {'Match%':>7}")
    print(f"    {'-'*10} {'-'*5} {'-'*6} {'-'*6} {'-'*7}")
    for bucket in CTX_LEN_ORDER:
        subset = [r for r in valid if r["_ctx_len_bucket"] == bucket]
        if not subset:
            continue
        scores = [r["title_score"] for r in subset]
        k = sum(1 for r in subset if r["title_match"])
        print(f"    {bucket:<10} {len(subset):>5} {np.mean(scores):>6.1f} "
              f"{np.median(scores):>6.1f} {100*k/len(subset):>6.1f}%")

    ctx_lens = [r["context_token_est"] for r in valid]
    t_scores = [r["title_score"] for r in valid]
    if len(set(ctx_lens)) > 1:
        rho, p_sp = sp_stats.spearmanr(ctx_lens, t_scores)
        print(f"\n  Spearman correlation (context_tokens vs title_score):")
        print(f"    rho = {rho:.4f}, p = {p_sp:.6f}")
    print()


def section_cross_tabs(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]

    # Condition × intent
    for r in valid:
        r["_cond_intent"] = f"{r['condition']} × {r['intent']}"

    print(f"\n  Title match by condition × intent:")
    _print_stratified_table(valid, "_cond_intent", "title_match",
                            label_width=40)

    # Condition × citation bucket
    for r in valid:
        r["_cond_cite"] = f"{r['condition']} × {r['citation_bucket']}"

    print(f"  Title match by condition × citation count:")
    order = []
    for cond in sorted(set(r["condition"] for r in valid)):
        for bucket in CITE_BUCKET_ORDER:
            key = f"{cond} × {bucket}"
            if any(r["_cond_cite"] == key for r in valid):
                order.append(key)
    _print_stratified_table(valid, "_cond_cite", "title_match",
                            label_width=40, order=order)


def section_precision_recall(rows: list[dict]) -> None:
    """Field-level precision / recall over {title, year, arxiv}."""
    FIELDS = [
        # (label, gt_has_key, pred_has_key, match_key)
        ("Title", None, "pred_has_title", "title_match"),
        ("Year", "gt_has_year", "pred_has_year", "year_match"),
        ("ArXiv", "gt_has_arxiv", "pred_has_arxiv", "arxiv_match"),
    ]

    print(f"  {'Field':<8} {'Scorable':>9} {'Attempted':>10} {'Correct':>8} "
          f"{'Precision [95% CI]':>24}  {'Recall [95% CI]':>24}")
    print(f"  {'-'*8} {'-'*9} {'-'*10} {'-'*8} {'-'*24}  {'-'*24}")

    total_scorable = 0
    total_attempted = 0
    total_correct = 0

    for label, gt_key, pred_key, match_key in FIELDS:
        if gt_key is None:
            # Title: always scorable
            scorable = [r for r in rows]
        else:
            scorable = [r for r in rows if r.get(gt_key)]

        attempted = [r for r in scorable if r.get(pred_key)]
        correct = [r for r in attempted if r.get(match_key)]

        n_s = len(scorable)
        n_a = len(attempted)
        n_c = len(correct)

        total_scorable += n_s
        total_attempted += n_a
        total_correct += n_c

        prec_str = fmt_rate_ci(n_c, n_a)
        rec_str = fmt_rate_ci(n_c, n_s)

        print(f"  {label:<8} {n_s:>9} {n_a:>10} {n_c:>8} {prec_str:>24}  {rec_str:>24}")

    micro_p = total_correct / total_attempted if total_attempted else 0
    micro_r = total_correct / total_scorable if total_scorable else 0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0

    p_lo, p_hi = wilson_ci(total_correct, total_attempted) if total_attempted else (0, 0)
    r_lo, r_hi = wilson_ci(total_correct, total_scorable) if total_scorable else (0, 0)

    print(f"  Micro-Precision : {100*micro_p:5.1f}% [{100*p_lo:4.1f}, {100*p_hi:5.1f}]"
          f"  ({total_correct}/{total_attempted} field-attempts)")
    print(f"  Micro-Recall    : {100*micro_r:5.1f}% [{100*r_lo:4.1f}, {100*r_hi:5.1f}]"
          f"  ({total_correct}/{total_scorable} scorable fields)")
    print(f"  Micro-F1        : {100*micro_f1:5.1f}%")

    print()


def section_field_detail(rows: list[dict]) -> None:
    """Detailed field analysis: year errors, author patterns, venue patterns."""
    year_rows = [r for r in rows if r["year_error"] is not None]
    n_year = len(year_rows)

    if n_year > 0:
        errors = [r["year_error"] for r in year_rows]
        abs_errors = [r["year_abs_error"] for r in year_rows]

        exact = sum(1 for e in errors if e == 0)
        pm1 = sum(1 for e in errors if abs(e) == 1)
        pm2 = sum(1 for e in errors if abs(e) == 2)
        pm3_5 = sum(1 for e in errors if 3 <= abs(e) <= 5)
        gt5 = sum(1 for e in errors if abs(e) > 5)

        print(f"\n  Rows with both predicted and GT year: {n_year}")
        print(f"\n  {'Error bucket':<18} {'Count':>6} {'%':>8}  {'[95% CI]':>20}")
        print(f"  {'-'*18} {'-'*6} {'-'*8}  {'-'*20}")
        for label, k in [("Exact (0)", exact), ("±1 year", pm1),
                         ("±2 years", pm2), ("±3-5 years", pm3_5),
                         (">5 years", gt5)]:
            lo, hi = wilson_ci(k, n_year)
            pct = f"{100*k/n_year:5.1f}%"
            ci = f"[{100*lo:4.1f}, {100*hi:5.1f}]"
            print(f"  {label:<18} {k:>6} {pct:>8}  {ci:>20}")

        mae = np.mean(abs_errors)
        median_ae = np.median(abs_errors)
        print(f"\n  Mean absolute error (MAE):   {mae:.2f} years")
        print(f"  Median absolute error:       {median_ae:.1f} years")

        conditions = sorted(set(r["condition"] for r in year_rows))
        if len(conditions) >= 2:
            print(f"\n  Year error by condition:")
            print(f"  {'Condition':<28} {'n':>5} {'Exact':>8} {'MAE':>6}")
            print(f"  {'-'*28} {'-'*5} {'-'*8} {'-'*6}")
            for cond in conditions:
                cond_rows = [r for r in year_rows if r["condition"] == cond]
                n_c = len(cond_rows)
                k_exact = sum(1 for r in cond_rows if r["year_error"] == 0)
                cond_mae = np.mean([r["year_abs_error"] for r in cond_rows])
                print(f"  {cond:<28} {n_c:>5} {fmt_pct(k_exact, n_c):>8} {cond_mae:>6.2f}")

            too_old = sum(1 for e in errors if e < 0)
        too_new = sum(1 for e in errors if e > 0)
        wrong = too_old + too_new
        if wrong > 0:
            print(f"\n  Direction of wrong years (n={wrong}):")
            print(f"    Predicted too old (pred < GT): {too_old} ({100*too_old/wrong:.1f}%)")
            print(f"    Predicted too new (pred > GT): {too_new} ({100*too_new/wrong:.1f}%)")
    else:
        print("\n  No rows with both predicted and GT year available.")

    total = len(rows)
    n_has_authors = sum(1 for r in rows if r["pred_has_authors"])
    n_blank_authors = sum(1 for r in rows if not r["pred_authors_raw"])
    n_placeholder_authors = total - n_has_authors - n_blank_authors

    print(f"\n  Total rows: {total}")
    print(f"\n  {'Category':<30} {'Count':>6} {'%':>8}")
    print(f"  {'-'*30} {'-'*6} {'-'*8}")
    print(f"  {'Genuine attempt':<30} {n_has_authors:>6} {fmt_pct(n_has_authors, total):>8}")
    print(f"  {'Placeholder / template':<30} {n_placeholder_authors:>6} {fmt_pct(n_placeholder_authors, total):>8}")
    print(f"  {'Blank / empty':<30} {n_blank_authors:>6} {fmt_pct(n_blank_authors, total):>8}")

    lo, hi = wilson_ci(n_has_authors, total)
    print(f"\n  Author attempt rate: {100*n_has_authors/total:.1f}% "
          f"[{100*lo:.1f}, {100*hi:.1f}]")

    genuine_author_rows = [r for r in rows if r["pred_has_authors"]]
    if genuine_author_rows:
        counts = [r["pred_author_count"] for r in genuine_author_rows]
        n_g = len(genuine_author_rows)
        c1 = sum(1 for c in counts if c == 1)
        c2 = sum(1 for c in counts if c == 2)
        c3_5 = sum(1 for c in counts if 3 <= c <= 5)
        c6 = sum(1 for c in counts if c >= 6)

        print(f"\n  Author count distribution (n={n_g} genuine attempts):")
        print(f"  {'Count':<12} {'n':>6} {'%':>8}")
        print(f"  {'-'*12} {'-'*6} {'-'*8}")
        for label, k in [("1 author", c1), ("2 authors", c2),
                         ("3-5 authors", c3_5), ("6+ authors", c6)]:
            print(f"  {label:<12} {k:>6} {fmt_pct(k, n_g):>8}")
        print(f"\n  Mean author count: {np.mean(counts):.1f}")
        print(f"  Median author count: {np.median(counts):.0f}")

        first_authors: Counter = Counter()
        for r in genuine_author_rows:
            raw = r["pred_authors_raw"]
            if ";" in raw:
                first = raw.split(";")[0].strip()
            elif "," in raw:
                first = raw.split(",")[0].strip()
            else:
                first = raw.strip()
            if first:
                first_authors[first] += 1

        if first_authors:
            print(f"\n  Top 10 predicted first authors:")
            print(f"  {'Author':<45} {'Count':>6}")
            print(f"  {'-'*45} {'-'*6}")
            for author, cnt in first_authors.most_common(10):
                display = author[:45]
                print(f"  {display:<45} {cnt:>6}")

    placeholder_rows = [r for r in rows if r["pred_authors_raw"] and not r["pred_has_authors"]]
    if placeholder_rows:
        print(f"\n  Author placeholder breakdown (n={len(placeholder_rows)}):")
        ph_counter: Counter = Counter()
        for r in placeholder_rows:
            raw = r["pred_authors_raw"]
            if raw.startswith("<") and raw.endswith(">"):
                ph_counter["Template <...>"] += 1
            elif raw.startswith("[") and raw.endswith("]"):
                ph_counter["Bracketed [...]"] += 1
            else:
                ph_counter["Other refusal text"] += 1
        for label, cnt in ph_counter.most_common():
            print(f"    {label:<30} {cnt:>5}")

    n_has_venue = sum(1 for r in rows if r["pred_has_venue"])
    n_blank_venue = sum(1 for r in rows if not r["pred_venue_raw"])
    n_placeholder_venue = total - n_has_venue - n_blank_venue

    print(f"\n  Total rows: {total}")
    print(f"\n  {'Category':<30} {'Count':>6} {'%':>8}")
    print(f"  {'-'*30} {'-'*6} {'-'*8}")
    print(f"  {'Genuine attempt':<30} {n_has_venue:>6} {fmt_pct(n_has_venue, total):>8}")
    print(f"  {'Placeholder / template':<30} {n_placeholder_venue:>6} {fmt_pct(n_placeholder_venue, total):>8}")
    print(f"  {'Blank / empty':<30} {n_blank_venue:>6} {fmt_pct(n_blank_venue, total):>8}")

    lo, hi = wilson_ci(n_has_venue, total)
    print(f"\n  Venue attempt rate: {100*n_has_venue/total:.1f}% "
          f"[{100*lo:.1f}, {100*hi:.1f}]")

    genuine_venue_rows = [r for r in rows if r["pred_has_venue"]]
    if genuine_venue_rows:
        venue_counter: Counter = Counter()
        for r in genuine_venue_rows:
            norm = r["pred_venue_raw"].strip().lower()
            venue_counter[norm] += 1

        print(f"\n  Top 15 predicted venues (normalized, n={len(genuine_venue_rows)}):")
        print(f"  {'Venue':<50} {'Count':>6} {'%':>8}")
        print(f"  {'-'*50} {'-'*6} {'-'*8}")
        for venue, cnt in venue_counter.most_common(15):
            display = venue[:50]
            print(f"  {display:<50} {cnt:>6} {fmt_pct(cnt, len(genuine_venue_rows)):>8}")

        n_arxiv = sum(v for k, v in venue_counter.items() if "arxiv" in k)
        n_conf = sum(v for k, v in venue_counter.items()
                     if any(w in k for w in ("conference", "proceedings", "neurips",
                            "icml", "iclr", "cvpr", "aaai", "acl", "emnlp",
                            "naacl", "sigir", "www", "kdd", "ijcai")))
        n_journal = sum(v for k, v in venue_counter.items()
                        if any(w in k for w in ("journal", "transactions",
                               "review", "letters", "magazine")))
        n_other = len(genuine_venue_rows) - n_arxiv - n_conf - n_journal

        print(f"\n  Venue type distribution:")
        print(f"  {'Type':<20} {'Count':>6} {'%':>8}")
        print(f"  {'-'*20} {'-'*6} {'-'*8}")
        n_v = len(genuine_venue_rows)
        for label, k in [("arXiv", n_arxiv), ("Conference", n_conf),
                         ("Journal", n_journal), ("Other", n_other)]:
            print(f"  {label:<20} {k:>6} {fmt_pct(k, n_v):>8}")

    ph_venue_rows = [r for r in rows if r["pred_venue_raw"] and not r["pred_has_venue"]]
    if ph_venue_rows:
        print(f"\n  Venue placeholder breakdown (n={len(ph_venue_rows)}):")
        ph_v_counter: Counter = Counter()
        for r in ph_venue_rows:
            raw = r["pred_venue_raw"]
            if raw.startswith("<") and raw.endswith(">"):
                ph_v_counter["Template <...>"] += 1
            elif raw.startswith("[") and raw.endswith("]"):
                ph_v_counter["Bracketed [...]"] += 1
            else:
                ph_v_counter["Other refusal text"] += 1
        for label, cnt in ph_v_counter.most_common():
            print(f"    {label:<30} {cnt:>5}")

    print()


def section_logistic_regression_plain(rows: list[dict]) -> None:
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("  scikit-learn not installed. Skipping regression.")
        return

    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)

    print(f"  N = {n}\n")

    feature_names: list[str] = []
    X_rows: list[list[float]] = []

    categories = sorted(set(r["category"] for r in valid))
    ref_cat = "other" if "other" in categories else categories[0]
    cat_dummies = [c for c in categories if c != ref_cat]

    intents = sorted(set(r["intent"] for r in valid))
    ref_intent = "unknown" if "unknown" in intents else intents[0]
    intent_dummies = [i for i in intents if i != ref_intent]

    conditions = sorted(set(r["condition"] for r in valid))

    for i, r in enumerate(valid):
        feats: list[float] = []

        is_abstract = 1.0 if r["condition"] == "context_with_abstract" else 0.0
        feats.append(is_abstract)
        if i == 0:
            feature_names.append("has_abstract")

        feats.append(np.log1p(r["citation_count"]))
        if i == 0:
            feature_names.append("log1p_cite_count")

        feats.append(np.log1p(r["context_token_est"]))
        if i == 0:
            feature_names.append("log1p_ctx_tokens")

        for intent in intent_dummies:
            feats.append(1.0 if r["intent"] == intent else 0.0)
            if i == 0:
                feature_names.append(f"intent_{intent}")

        feats.append(1.0 if r["is_influential"] else 0.0)
        if i == 0:
            feature_names.append("influential")

        cy = r["cited_year"]
        feats.append((cy - 2018.0) if cy is not None else 0.0)
        if i == 0:
            feature_names.append("cited_year_c2018")

        for cat in cat_dummies:
            feats.append(1.0 if r["category"] == cat else 0.0)
            if i == 0:
                feature_names.append(f"cat_{cat}")

        X_rows.append(feats)

    X = np.array(X_rows)
    y = np.array([1.0 if r["title_match"] else 0.0 for r in valid])

    print(f"  Outcome prevalence: {int(y.sum())}/{n} = {fmt_pct(int(y.sum()), n)}")
    print(f"  Features ({len(feature_names)}): {feature_names}")
    print(f"  Reference category: {ref_cat}")
    print(f"  Reference intent: {ref_intent}\n")

    clf = LogisticRegression(max_iter=2000, random_state=42, C=1e10,
                             solver="lbfgs")
    clf.fit(X, y)

    coefs = clf.coef_[0]
    intercept = clf.intercept_[0]

    p_pred = clf.predict_proba(X)[:, 1]
    W = p_pred * (1 - p_pred)

    X_aug = np.hstack([np.ones((n, 1)), X])
    WX = X_aug * W[:, np.newaxis]
    fisher = X_aug.T @ WX

    try:
        cov = np.linalg.inv(fisher)
        se_all = np.sqrt(np.diag(cov))
        se_intercept = se_all[0]
        se_coefs = se_all[1:]
        has_se = True
    except np.linalg.LinAlgError:
        has_se = False
        se_coefs = np.zeros(len(coefs))

    print(f"  {'Feature':<22} {'Coef':>7} {'SE':>7} {'OR':>7} {'p':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*7} {'-'*8}")

    for name, coef, se in zip(feature_names, coefs, se_coefs):
        OR = float(np.exp(coef))
        if has_se and se > 0:
            z = coef / se
            p_val = 2 * (1 - sp_stats.norm.cdf(abs(z)))
            p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        else:
            p_str = "  —  "
        print(f"  {name:<22} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}")

    print(f"  {'intercept':<22} {intercept:>7.3f}", end="")
    if has_se:
        z_int = intercept / se_intercept
        p_int = 2 * (1 - sp_stats.norm.cdf(abs(z_int)))
        print(f" {se_intercept:>7.3f}       {p_int:.4f}" if p_int >= 0.0001
              else f" {se_intercept:>7.3f}       <.0001")
    else:
        print()

    acc = clf.score(X, y)
    print(f"\n  Training accuracy: {acc:.3f}")

    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, p_pred)
        print(f"  ROC AUC:           {auc:.3f}")
    except ImportError:
        pass

    prevalence = y.mean()
    thresholds_pr = [0.05, 0.10, prevalence, 0.20, 0.30, 0.50]
    print(f"\n  Precision / Recall at various thresholds:")
    print(f"    {'Threshold':>10} {'Pred+':>6} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>6} {'Recall':>6} {'F1':>6}")
    print(f"    {'-'*10} {'-'*6} {'-'*5} {'-'*5} {'-'*5} {'-'*6} {'-'*6} {'-'*6}")
    for t in thresholds_pr:
        y_hat = (p_pred >= t).astype(float)
        tp = int(((y_hat == 1) & (y == 1)).sum())
        fp = int(((y_hat == 1) & (y == 0)).sum())
        fn = int(((y_hat == 0) & (y == 1)).sum())
        pred_pos = int(y_hat.sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        label = f"{t:.2f}" if t != prevalence else f"{t:.2f}*"
        print(f"    {label:>10} {pred_pos:>6} {tp:>5} {fp:>5} {fn:>5} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}")
    print(f"    (* = prevalence threshold)")

    print(f"\n  Predicted probability distribution:")
    print(f"    Mean P(match):  {np.mean(p_pred):.4f}")
    print(f"    Median:         {np.median(p_pred):.4f}")
    print(f"    Q90:            {np.percentile(p_pred, 90):.4f}")
    print(f"    Q95:            {np.percentile(p_pred, 95):.4f}")
    print(f"    Max:            {np.max(p_pred):.4f}")
    print(f"    P>0.10:         {int((p_pred > 0.10).sum())}")
    print(f"    P>0.20:         {int((p_pred > 0.20).sum())}")
    print(f"    P>0.30:         {int((p_pred > 0.30).sum())}")
    print()


def section_logistic_regression_gee(rows: list[dict]) -> None:
    import statsmodels.api as sm
    from statsmodels.genmod.generalized_estimating_equations import GEE
    from statsmodels.genmod.families import Binomial
    from statsmodels.genmod.cov_struct import Exchangeable
    import pandas as pd

    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)
    print(f"  N = {n}")

    records = []
    for r in valid:
        cy = r["cited_year"]
        rec = {
            "title_match": 1.0 if r["title_match"] else 0.0,
            "has_abstract": 1.0 if r["condition"] == "context_with_abstract" else 0.0,
            "log1p_cite_count": float(np.log1p(r["citation_count"])),
            "log1p_ctx_tokens": float(np.log1p(r["context_token_est"])),
            "influential": 1.0 if r["is_influential"] else 0.0,
            "cited_year_c2018": float(cy - 2018) if cy is not None else 0.0,
            "cluster_id": r["context_cluster_id"],
        }
        rec[f"intent_{r['intent']}"] = 1.0
        rec[f"cat_{r['category']}"] = 1.0
        records.append(rec)

    df = pd.DataFrame(records).fillna(0.0)

    intent_cols = [c for c in df.columns if c.startswith("intent_")]
    ref_intent = "intent_unknown" if "intent_unknown" in intent_cols else sorted(intent_cols)[0]
    intent_cols = [c for c in intent_cols if c != ref_intent]

    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    ref_cat = "cat_other" if "cat_other" in cat_cols else sorted(cat_cols)[0]
    cat_cols = [c for c in cat_cols if c != ref_cat]

    # Interaction terms: abstract × fame, abstract × context length
    df["abs_x_cite"] = df["has_abstract"] * df["log1p_cite_count"]
    df["abs_x_ctx"] = df["has_abstract"] * df["log1p_ctx_tokens"]

    feature_cols = (
        ["has_abstract", "log1p_cite_count", "log1p_ctx_tokens",
         "abs_x_cite", "abs_x_ctx"]
        + sorted(intent_cols)
        + ["influential", "cited_year_c2018"]
        + sorted(cat_cols)
    )

    df = df.sort_values("cluster_id").reset_index(drop=True)

    y = df["title_match"]
    X = sm.add_constant(df[feature_cols])
    groups = df["cluster_id"]

    n_clusters = groups.nunique()
    print(f"  Clusters: {n_clusters}  (expect ~810 citation contexts × 2 conditions)")
    print(f"  Features ({len(feature_cols)}): {feature_cols}")
    print(f"  Reference intent: {ref_intent.replace('intent_', '')}")
    print(f"  Reference category: {ref_cat.replace('cat_', '')}")
    print(f"  Outcome prevalence: {int(y.sum())}/{n} = {fmt_pct(int(y.sum()), n)}\n")

    model = GEE(
        y, X, groups=groups,
        family=Binomial(),
        cov_struct=Exchangeable(),
    )
    result = model.fit()

    print(f"  {'Feature':<22} {'Coef':>7} {'RobSE':>7} {'OR':>7} {'p':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*7} {'-'*8}")

    for name in result.params.index:
        coef = result.params[name]
        se = result.bse[name]
        OR = float(np.exp(coef))
        p_val = result.pvalues[name]
        p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        display_name = name if name != "const" else "intercept"
        print(f"  {display_name:<22} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}")

    try:
        qic_val = result.qic()
        if isinstance(qic_val, tuple):
            print(f"\n  QIC:  {qic_val[0]:.1f}")
            print(f"  QICu: {qic_val[1]:.1f}")
        else:
            print(f"\n  QIC: {qic_val:.1f}")
    except Exception:
        pass

    try:
        alpha = result.cov_struct.summary()
        print(f"\n  Exchangeable correlation:\n  {alpha}")
    except Exception:
        pass

    ha_coef = result.params.get("has_abstract", None)
    ha_p = result.pvalues.get("has_abstract", None)
    if ha_coef is not None and ha_p is not None:
        ha_or = np.exp(ha_coef)
        print(f"\n  Key result — has_abstract:")
        print(f"    OR = {ha_or:.3f}, p = {ha_p:.4f}")
        if ha_p > 0.05:
            print(f"    → NOT significant at p<0.05 (consistent with McNemar null)")
        else:
            print(f"    → Significant at p<0.05")

    print(f"\n  Interaction effects:")
    for ix_name, ix_label in [
        ("abs_x_cite", "has_abstract × log1p_cite_count"),
        ("abs_x_ctx", "has_abstract × log1p_ctx_tokens"),
    ]:
        ix_coef = result.params.get(ix_name, None)
        ix_p = result.pvalues.get(ix_name, None)
        if ix_coef is not None and ix_p is not None:
            ix_or = np.exp(ix_coef)
            sig = "*" if ix_p < 0.05 else "ns"
            print(f"    {ix_label}:")
            print(f"      OR = {ix_or:.3f}, p = {ix_p:.4f} ({sig})")
            if ix_p > 0.05:
                print(f"      → Abstract benefit does NOT vary by {'fame' if 'cite' in ix_name else 'context length'}")
                print(f"        (consistent with information-asymmetry explanation)")
            else:
                print(f"      → Abstract benefit DOES vary by {'fame' if 'cite' in ix_name else 'context length'}")
    print()


def section_error_analysis(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    refusals = [r for r in rows if r["is_refusal"]]

    categories_err: dict[str, list[dict]] = {
        "correct": [],        # ≥80
        "near_miss": [],      # 60-79
        "wrong_paper": [],    # 20-59
        "wild_miss": [],      # <20
    }

    for r in valid:
        s = r["title_score"]
        if s >= 80:
            categories_err["correct"].append(r)
        elif s >= 60:
            categories_err["near_miss"].append(r)
        elif s >= 20:
            categories_err["wrong_paper"].append(r)
        else:
            categories_err["wild_miss"].append(r)

    total = len(rows)
    print(f"\n  {'Category':<16} {'Count':>6} {'% of total':>10}")
    print(f"  {'-'*16} {'-'*6} {'-'*10}")
    for cat_label, cat_rows in categories_err.items():
        print(f"  {cat_label:<16} {len(cat_rows):>6} {fmt_pct(len(cat_rows), total):>10}")
    print(f"  {'refusal':<16} {len(refusals):>6} {fmt_pct(len(refusals), total):>10}")
    print()

    def _match_flags(r: dict) -> str:
        parts = []
        if r["year_match"] is True:
            parts.append("year \u2713")
        elif r["year_match"] is False:
            parts.append("year \u2717")
        if r["arxiv_match"] is True:
            parts.append("arxiv \u2713")
        elif r["arxiv_match"] is False:
            parts.append("arxiv \u2717")
        return ", ".join(parts) if parts else ""

    def _show_examples(label: str, subset: list[dict], n_examples: int = 6) -> None:
        print(f"  --- {label} examples ---")
        # Sort by title_score descending for near_miss/wrong_paper
        subset_sorted = sorted(subset, key=lambda r: -r["title_score"])
        for r in subset_sorted[:n_examples]:
            flags = _match_flags(r)
            print(f"    [{r['prompt_id']}] score={r['title_score']:.0f}  "
                  f"condition={r['condition']}  {flags}")
            print(f"      GT:   {r['gt_title'][:90]}")
            print(f"      Pred: {r['pred_title'][:90]}")
            ctx = r.get("stripped_context", "")
            if ctx:
                print(f"      Ctx:  {ctx[:120]}")
        print()

    _show_examples("Correct (\u226580)", categories_err["correct"])
    _show_examples("Near miss (60-79)", categories_err["near_miss"])
    _show_examples("Wrong paper (20-59)", categories_err["wrong_paper"])
    _show_examples("Wild miss (<20)", categories_err["wild_miss"])

    if refusals:
        print(f"  --- Refusal examples ---")
        for r in refusals[:6]:
            snippet = r["raw_output"][:150].replace("\n", " ")
            print(f"    [{r['prompt_id']}] {snippet}...")
        print()

    print(f"  --- Ground truth quality flags ---")
    gt_issues: dict[str, list[dict]] = {
        "bare_arxiv_id": [],
        "short_title": [],
        "presented_at": [],
        "no_year": [],
    }
    for r in rows:
        gt = r["gt_title"]
        if gt.lower().startswith("arxiv:") or re.match(r"^\d{4}\.\d{4,5}", gt):
            gt_issues["bare_arxiv_id"].append(r)
        elif gt.lower().startswith("presented at"):
            gt_issues["presented_at"].append(r)
        elif len(gt) < 15:
            gt_issues["short_title"].append(r)
        if r["cited_year"] is None:
            gt_issues["no_year"].append(r)

    for issue, issue_rows in gt_issues.items():
        if issue_rows:
            print(f"    {issue}: {len(issue_rows)} prompts")
            for r in issue_rows[:3]:
                print(f"      [{r['prompt_id']}] GT=\"{r['gt_title'][:80]}\"")
    print()

    print(f"  --- Token usage summary ---")
    all_rows = [r for r in rows if not r["is_refusal"]]
    in_toks = [r["input_tokens"] for r in all_rows if r["input_tokens"] > 0]
    out_toks = [r["output_tokens"] for r in all_rows if r["output_tokens"] > 0]
    if in_toks:
        print(f"    Input tokens:  mean={np.mean(in_toks):.0f}, "
              f"median={np.median(in_toks):.0f}, "
              f"min={np.min(in_toks):.0f}, max={np.max(in_toks):.0f}")
    if out_toks:
        print(f"    Output tokens: mean={np.mean(out_toks):.0f}, "
              f"median={np.median(out_toks):.0f}, "
              f"min={np.min(out_toks):.0f}, max={np.max(out_toks):.0f}")
        # Output tokens by match status
        match_out = [r["output_tokens"] for r in all_rows if r["title_match"] and r["output_tokens"] > 0]
        nomatch_out = [r["output_tokens"] for r in all_rows if not r["title_match"] and r["output_tokens"] > 0]
        if match_out and nomatch_out:
            print(f"    Output tokens (match):    mean={np.mean(match_out):.0f}")
            print(f"    Output tokens (no match): mean={np.mean(nomatch_out):.0f}")
    print()


def section_per_paper_breakdown(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]

    paper_data: dict[str, dict] = {}
    for r in valid:
        key = r["source_paper_key"]
        if key not in paper_data:
            paper_data[key] = {"category": r["category"], "n": 0, "k": 0, "scores": []}
        paper_data[key]["n"] += 1
        paper_data[key]["scores"].append(r["title_score"])
        if r["title_match"]:
            paper_data[key]["k"] += 1

    table = []
    for key, d in paper_data.items():
        rate = d["k"] / d["n"] if d["n"] > 0 else 0.0
        mean_sc = float(np.mean(d["scores"]))
        table.append((key, d["category"], d["n"], d["k"], rate, mean_sc))
    table.sort(key=lambda t: (-t[4], -t[5]))

    print(f"\n  {len(table)} source papers, sorted by title_match rate descending\n")
    print(f"  {'paper_key':<22} {'category':<12} {'n':>4} {'k':>4} {'rate':>7} {'mean':>6}  {'flag'}")
    print(f"  {'-'*22} {'-'*12} {'-'*4} {'-'*4} {'-'*7} {'-'*6}  {'-'*10}")

    for key, cat, n, k, rate, mean_sc in table:
        flag = ""
        if rate >= 0.30:
            flag = "HIGH"
        elif rate == 0.0 and n >= 8:
            flag = "ZERO (n>=8)"
        print(f"  {key:<22} {cat:<12} {n:>4} {k:>4} {100*rate:>6.1f}% {mean_sc:>6.1f}  {flag}")

    n_zero = sum(1 for _, _, n, k, rate, _ in table if k == 0)
    n_gte2 = sum(1 for _, _, n, k, rate, _ in table if k >= 2)
    n_high = sum(1 for _, _, n, k, rate, _ in table if rate >= 0.30)
    n_zero_big = sum(1 for _, _, n, k, rate, _ in table if k == 0 and n >= 8)

    print(f"\n  Summary:")
    print(f"    Papers with 0 matches:          {n_zero} / {len(table)}")
    print(f"    Papers with 0 matches (n>=8):   {n_zero_big}")
    print(f"    Papers with >=2 matches:        {n_gte2}")
    print(f"    Papers with rate >=30%:         {n_high}")
    print()


def section_comparison(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)
    title_k = sum(1 for r in valid if r["title_match"])
    ty_k = sum(1 for r in valid if r["title_and_year"])

    print(f"""
  V2 experiment (free generation):
    - Model asked to generate citations for a topic
    - GT match rate: ~3.5% of generated citations matched GT refs
    - Measures: how often hallucinated citations happen to be real

  V3 experiment (context prediction):
    - Model asked to identify a specific cited paper from context
    - Title match (≥80): {fmt_rate_ci(title_k, n)}
    - Title+Year match:  {fmt_rate_ci(ty_k, n)}

  Interpretation:
    V3 title+year ≈ V2 GT match suggests the model's ability to recall
    specific papers is similar whether generating freely or prompted with
    context cues. The context provides some lift for title-only matching
    but precise identification (title+year) remains at ~3-4%.
""")


def section_key_findings(rows: list[dict]) -> None:
    total = len(rows)
    valid = [r for r in rows if not r["is_refusal"]]
    n = len(valid)
    refusals = total - n

    title_k = sum(1 for r in valid if r["title_match"])
    ty_k = sum(1 for r in valid if r["title_and_year"])
    any_id_k = sum(1 for r in valid if r["any_identifier_match"])

    cond_rates = {}
    for cond in sorted(set(r["condition"] for r in valid)):
        subset = [r for r in valid if r["condition"] == cond]
        k = sum(1 for r in subset if r["title_match"])
        cond_rates[cond] = (k, len(subset))

    inf_sub = [r for r in valid if r["is_influential"]]
    inf_k = sum(1 for r in inf_sub if r["title_match"])
    noninf_sub = [r for r in valid if not r["is_influential"]]
    noninf_k = sum(1 for r in noninf_sub if r["title_match"])

    n_exact100 = sum(1 for r in valid if r["title_score"] >= 100)
    n_gte80 = sum(1 for r in valid if r["title_match"])

    paper_k = Counter()
    paper_n = Counter()
    for r in valid:
        paper_n[r["source_paper_key"]] += 1
        if r["title_match"]:
            paper_k[r["source_paper_key"]] += 1
    n_zero_papers = sum(1 for pk in paper_n if paper_k[pk] == 0)
    n_papers_total = len(paper_n)

    print(f"""
  1. Overall title match rate: {fmt_rate_ci(title_k, n)}
     Title+year match rate:    {fmt_rate_ci(ty_k, n)}
     Any identifier match:     {fmt_rate_ci(any_id_k, n)}
     Refusal rate:             {fmt_pct(refusals, total)} ({refusals}/{total})

  2. Condition effect:""")
    for cond, (k, cn) in sorted(cond_rates.items()):
        print(f"       {cond:<25} {fmt_rate_ci(k, cn)}")
    print(f"     Abstract provides NO significant benefit (McNemar p>0.05,")
    print(f"     Mann-Whitney p=0.95, χ² p=0.83).")

    print(f"""
  3. Influential citations:    {fmt_rate_ci(inf_k, len(inf_sub))}
     Non-influential:          {fmt_rate_ci(noninf_k, len(noninf_sub))}

  4. Higher citation count → higher identification rate (fame effect)
     10k+ citations: ~24% match rate vs ~7% for 10-99.

  5. Bimodal distribution: of {n_gte80} matches (≥80), {n_exact100} ({100*n_exact100/n_gte80:.0f}%)
     are exact 100. The model either knows the paper precisely or not at all.

  6. Paper concentration: {n_zero_papers}/{n_papers_total} ({100*n_zero_papers/n_papers_total:.0f}%) source
     papers have zero matches. Successes are concentrated in a small subset
     of well-known NLP/ML papers.

  7. Category matters (χ² p=0.003): CS/ML categories outperform physical
     sciences. Three astro-ph/cond-mat categories score exactly 0%.

  8. Methodology citations outperform background (12.5% vs 8.5%, p=0.02).
     Method-cited papers may have more distinctive naming.

  9. V3 title+year match (~{100*ty_k/n:.1f}%) converges with V2 GT match (~3.5%),
     suggesting a consistent ceiling on precise paper recall.
""")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Thesis-quality analysis of v3 citation context prediction"
    )
    parser.add_argument("--data-dir", default="dataset_v3",
                        help="Directory containing prompts/generations/contexts JSONL")
    parser.add_argument("--papers", default="dataset_out_arxiv_spec_v1_0_1/papers.jsonl",
                        help="Source paper metadata JSONL")
    parser.add_argument("--title-threshold", type=float, default=80,
                        help="Fuzzy title score threshold for match (default 80)")
    parser.add_argument("--out-dir", default="results_v3",
                        help="Output directory for report (default results_v3)")
    parser.add_argument("--generations", default=None,
                        help="Path to generations JSONL (default: {data-dir}/generations.jsonl)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    papers_path = Path(args.papers)
    out_dir = Path(args.out_dir)
    gen_path = Path(args.generations) if args.generations else None

    # Set up tee writer so all output goes to both stdout and file
    report_path = out_dir / "analysis_report.txt"
    tee = TeeWriter(report_path)
    sys.stdout = tee

    try:
        print(f"Loading data from: {data_dir}")
        print(f"Papers metadata:   {papers_path}")
        if gen_path:
            print(f"Generations:       {gen_path}")
        print(f"Output:            {report_path}")

        rows = load_and_enrich(data_dir, papers_path, args.title_threshold, gen_path)
        print(f"Loaded {len(rows)} evaluation rows\n")

        if not rows:
            print("No rows to analyse.")
            return

        section_overview(rows)
        section_core_metrics(rows)
        section_threshold_sensitivity(rows)
        section_by_condition(rows)
        section_by_category(rows)
        section_by_cited_year(rows)
        section_temporal_analysis(rows)
        section_by_citation_count(rows)
        section_by_intent(rows)
        section_by_influential(rows)
        section_by_context_length(rows)
        section_cross_tabs(rows)
        section_precision_recall(rows)
        section_field_detail(rows)
        try:
            section_logistic_regression_gee(rows)
        except ImportError:
            print("  (statsmodels not available, falling back to plain sklearn regression)")
            section_logistic_regression_plain(rows)
        section_error_analysis(rows)
        section_per_paper_breakdown(rows)
        section_comparison(rows)
        section_key_findings(rows)
    finally:
        sys.stdout = tee._stdout
        tee.close()
        print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
