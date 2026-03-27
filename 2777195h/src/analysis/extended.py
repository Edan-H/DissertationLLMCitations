"""Extended analyses: cross-model blind spots, influence density, team size, ambiguity, and recency decay."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

try:
    from rapidfuzz import fuzz
except ImportError:
    print("rapidfuzz required", file=sys.stderr)
    sys.exit(1)

from context_prediction import (
    TeeWriter,
    wilson_ci,
    fmt_rate_ci,
    fmt_pct,
    read_jsonl,
    parse_generation_output,
    compute_match_scores,
    normalize_title,
    _citation_bucket,
)


# Data loading

MODEL_FILES = {
    "gpt4o_mini": "generations.jsonl",
    "gpt4o": "generations_gpt4o.jsonl",
    "mistral": "generations_mistral.jsonl",
    "llama": "generations_llama31.jsonl",
    "qwen3": "generations_qwen3.jsonl",
}

TITLE_THRESHOLD = 80.0


def load_all_models(data_dir: Path, papers_path: Path) -> dict:
    """Load prompts, all model generations, and enriched contexts.

    Returns dict with:
      - prompts: {pid: prompt}
      - models: {model_name: {pid: generation}}
      - contexts: {ctx_key: enriched_context}
      - papers: {paper_key: paper_meta}
      - rows: {model_name: [row_dicts]}  — scored rows per model
      - paired: [paired_row_dicts] — one per (context, condition) with all model scores
    """
    prompts = {p["prompt_id"]: p for p in read_jsonl(data_dir / "prompts.jsonl")}

    # Source paper metadata
    paper_meta = {}
    for p in read_jsonl(papers_path):
        key = p.get("paper_key") or p.get("arxiv_id")
        if key:
            paper_meta[key] = p

    # Enriched contexts
    ctx_path = data_dir / "citation_contexts_enriched.jsonl"
    ctx_meta = {}
    if ctx_path.exists():
        for row in read_jsonl(ctx_path):
            key = f"{row.get('source_paper_key','')}||{row.get('cited_paper_title','')}"
            ctx_meta[key] = row

    # Enriched papers (for author count, influence, etc.)
    enriched_papers = {}
    ep_path = data_dir / "cited_papers_enriched.jsonl"
    if ep_path.exists():
        for row in read_jsonl(ep_path):
            enriched_papers[row["s2_id"]] = row

    # Load all model generations
    model_gens = {}
    for name, fname in MODEL_FILES.items():
        fpath = data_dir / fname
        if fpath.exists():
            model_gens[name] = {g["prompt_id"]: g for g in read_jsonl(fpath)}
            print(f"  {name}: {len(model_gens[name])} generations")
        else:
            print(f"  {name}: MISSING ({fpath})")

    # Score each model
    model_rows = {}
    for model_name, gens in model_gens.items():
        rows = []
        for pid, prompt in prompts.items():
            gen = gens.get(pid)
            if not gen:
                continue

            raw_text = gen.get("raw_output_text") or ""
            pred = parse_generation_output(raw_text)

            ic = prompt.get("input_context") or {}
            gt_refs = ic.get("ground_truth_refs") or []
            if not gt_refs:
                continue
            gt = gt_refs[0]
            scores = compute_match_scores(pred, gt)

            source_key = ic.get("source_paper_key", "")
            cmeta = prompt.get("context_metadata") or {}

            is_refusal = (
                not scores["pred_title"]
                or "sorry" in raw_text.lower()[:120]
                or "i can't" in raw_text.lower()[:120]
                or "i cannot" in raw_text.lower()[:120]
            )

            cited_year = gt.get("year")
            cite_count = cmeta.get("cited_paper_citation_count", 0) or 0

            ctx_key = f"{source_key}||{gt.get('title', '')}"
            ctx_row = ctx_meta.get(ctx_key, {})

            venue_info = ctx_row.get("cited_venue") or {}
            fields_info = ctx_row.get("cited_fields") or {}
            author_origins = ctx_row.get("cited_author_origins") or {}

            # Get enriched paper for extra fields
            s2_id = ctx_row.get("cited_paper_s2_id")
            ep = enriched_papers.get(s2_id, {}) if s2_id else {}

            inf_cite = ep.get("influential_citation_count") or 0
            author_count = len(ep.get("authors_raw", []))
            has_diverse = ep.get("author_origins", {}).get("has_diverse_team", False)
            pub_types = venue_info.get("publication_types", [])

            stripped = ctx_row.get("stripped_context", "")
            num_markers = stripped.count("[CITATION]") + stripped.count("[AUTHOR_REF]")

            token_est = ic.get("token_count_est", 0) or 0

            row = {
                "prompt_id": pid,
                "model": model_name,
                "condition": prompt.get("context_condition", ic.get("text_source", "")),
                "source_paper_key": source_key,
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= TITLE_THRESHOLD,
                "is_refusal": is_refusal,
                "gt_title": scores["gt_title"],
                "cited_year": cited_year,
                "citation_count": cite_count,
                "log_cite": float(np.log1p(cite_count)),
                "cite_stratum": _cite_stratum(cite_count),
                "influential_count": inf_cite,
                "influence_ratio": inf_cite / max(cite_count, 1),
                "author_count": author_count,
                "has_diverse_team": has_diverse,
                "num_markers": num_markers,
                "context_token_est": token_est,
                "primary_field": fields_info.get("primary_field", "Unknown"),
                "venue_name": venue_info.get("venue_name", "Unknown"),
                "venue_type": venue_info.get("venue_type", "unknown"),
                "first_author_region": author_origins.get("first_author_region", "Unknown"),
                "pub_types": pub_types,
                "is_review": "Review" in pub_types,
                "is_book": "Book" in pub_types,
                "context_cluster_id": f"{source_key}||{gt.get('title', '')}",
                "intent": cmeta.get("intent", "unknown") or "unknown",
            }
            rows.append(row)
        model_rows[model_name] = rows

    # Build paired structure: one entry per (prompt_id) with all model results
    paired = _build_paired(model_rows)

    return {
        "model_rows": model_rows,
        "paired": paired,
        "n_models": len(model_gens),
    }


def _cite_stratum(count):
    if count < 50: return "0-49"
    if count < 200: return "50-199"
    if count < 1000: return "200-999"
    return "1000+"


def _build_paired(model_rows: dict) -> list[dict]:
    """Build paired rows: one per prompt_id, with each model's match result."""
    # Index by prompt_id
    by_pid = defaultdict(dict)
    for model_name, rows in model_rows.items():
        for r in rows:
            by_pid[r["prompt_id"]][model_name] = r

    paired = []
    for pid, model_results in by_pid.items():
        if not model_results:
            continue
        # Use any model's row as base for shared fields
        base = next(iter(model_results.values()))
        entry = {k: v for k, v in base.items() if k not in ("model", "title_score", "title_match", "is_refusal")}
        for model_name in MODEL_FILES:
            mr = model_results.get(model_name)
            if mr:
                entry[f"{model_name}_match"] = mr["title_match"]
                entry[f"{model_name}_refusal"] = mr["is_refusal"]
                entry[f"{model_name}_score"] = mr["title_score"]
            else:
                entry[f"{model_name}_match"] = None
                entry[f"{model_name}_refusal"] = None
                entry[f"{model_name}_score"] = None

        # Oracle: any model got it
        matches = [entry.get(f"{m}_match") for m in MODEL_FILES if entry.get(f"{m}_match") is not None]
        entry["oracle_match"] = any(matches) if matches else False
        entry["n_models_correct"] = sum(1 for m in matches if m)
        entry["all_models_present"] = all(entry.get(f"{m}_match") is not None for m in MODEL_FILES)
        paired.append(entry)

    return paired


# Analysis sections

def section_cross_model_blindspots(data: dict) -> None:
    """Which dimensions predict model-specific success/failure?"""
    print("  When one model succeeds but another fails, is it systematic")
    print("  by field, region, or year?\n")

    paired = [p for p in data["paired"] if p["all_models_present"]]
    models = list(MODEL_FILES.keys())

    # Exclusive success rates by dimension
    for dim_key, dim_label, exclude_unk in [
        ("primary_field", "Field", True),
        ("first_author_region", "Region", True),
        ("cite_stratum", "Citation stratum", False),
    ]:
        print(f"  --- {dim_label}: Exclusive success rate per model ---")
        print(f"  (% of cases where ONLY this model got it right)\n")

        groups = defaultdict(list)
        for p in paired:
            val = p.get(dim_key, "Unknown")
            if exclude_unk and val == "Unknown":
                continue
            groups[val].append(p)

        ordered = sorted(groups.keys(), key=lambda g: -len(groups[g]))
        ordered = [g for g in ordered if len(groups[g]) >= 30]

        if len(ordered) < 2:
            print(f"  Too few groups. Skipping.\n")
            continue

        header = f"  {'Group':<20} {'n':>5}"
        for m in models:
            header += f" {m+' only':>12}"
        header += f" {'oracle':>8}"
        print(header)
        print(f"  {'-'*20} {'-'*5}" + f" {'-'*12}" * len(models) + f" {'-'*8}")

        for g in ordered:
            subset = groups[g]
            n = len(subset)
            oracle = sum(1 for p in subset if p["oracle_match"])
            line = f"  {g:<20} {n:>5}"
            for m in models:
                exclusive = sum(
                    1 for p in subset
                    if p.get(f"{m}_match") and not p.get(f"{m}_refusal")
                    and not any(p.get(f"{m2}_match") for m2 in models if m2 != m)
                )
                line += f" {fmt_pct(exclusive, n):>12}"
            line += f" {fmt_pct(oracle, n):>8}"
            print(line)
        print()

    # Pairwise: does model A beat model B more in certain fields?
    print("  --- Pairwise advantage: GPT-4o vs Qwen3 by field ---")
    print("  (cases where one model matches but the other doesn't)\n")

    for dim_key, dim_label in [("primary_field", "Field"), ("first_author_region", "Region")]:
        groups = defaultdict(list)
        for p in paired:
            val = p.get(dim_key, "Unknown")
            if val == "Unknown":
                continue
            groups[val].append(p)

        ordered = [g for g in sorted(groups.keys(), key=lambda g: -len(groups[g])) if len(groups[g]) >= 30]

        print(f"  {dim_label}:")
        print(f"  {'Group':<20} {'GPT>Qwen':>10} {'Qwen>GPT':>10} {'Both':>6} {'Neither':>8}")
        print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*6} {'-'*8}")

        for g in ordered:
            subset = groups[g]
            gpt_only = sum(1 for p in subset if p.get("gpt4o_match") and not p.get("qwen3_match"))
            qwen_only = sum(1 for p in subset if p.get("qwen3_match") and not p.get("gpt4o_match"))
            both = sum(1 for p in subset if p.get("gpt4o_match") and p.get("qwen3_match"))
            neither = sum(1 for p in subset if not p.get("gpt4o_match") and not p.get("qwen3_match"))
            n = len(subset)
            print(f"  {g:<20} {fmt_pct(gpt_only,n):>10} {fmt_pct(qwen_only,n):>10} {fmt_pct(both,n):>6} {fmt_pct(neither,n):>8}")
        print()


def section_influence_density(data: dict) -> None:
    """Does influential citation ratio predict accuracy better than raw count?"""
    print("  Influence ratio = influential_citations / total_citations")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"] and r["citation_count"] > 0]
        if not valid:
            continue

        # Bin by influence ratio
        for r in valid:
            ratio = r["influence_ratio"]
            if ratio == 0:
                r["inf_bin"] = "0%"
            elif ratio < 0.05:
                r["inf_bin"] = "1-4%"
            elif ratio < 0.15:
                r["inf_bin"] = "5-14%"
            elif ratio < 0.30:
                r["inf_bin"] = "15-29%"
            else:
                r["inf_bin"] = "30%+"

        bins = ["0%", "1-4%", "5-14%", "15-29%", "30%+"]

        print(f"  {model_name}:")
        print(f"  {'Inf. ratio':<12} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")
        print(f"  {'-'*12} {'-'*5} {'-'*6}  {'-'*24}  {'-'*10}")

        for b in bins:
            subset = [r for r in valid if r["inf_bin"] == b]
            if not subset:
                continue
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            med_cite = np.median([r["citation_count"] for r in subset])
            print(f"  {b:<12} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}  {med_cite:>10.0f}")

        # Spearman correlation: influence_ratio vs title_score
        ratios = [r["influence_ratio"] for r in valid]
        scores = [r["title_score"] for r in valid]
        rho, p = sp_stats.spearmanr(ratios, scores)
        print(f"  Spearman(influence_ratio, title_score): ρ={rho:.3f}, p={p:.4f}")

        # Partial correlation: influence_ratio vs title_match, controlling for log_cite
        # Quick approach: compare with/without influence ratio in logistic regression
        try:
            import statsmodels.api as sm
            import pandas as pd
            df = pd.DataFrame(valid)
            # Model with just log_cite
            X1 = sm.add_constant(df[["log_cite"]])
            r1 = sm.Logit(df["title_match"].astype(float), X1).fit(disp=0)
            # Model with log_cite + influence_ratio
            X2 = sm.add_constant(df[["log_cite", "influence_ratio"]])
            r2 = sm.Logit(df["title_match"].astype(float), X2).fit(disp=0)
            lr = -2 * (r1.llf - r2.llf)
            lr_p = 1 - sp_stats.chi2.cdf(lr, df=1)
            inf_or = float(np.exp(r2.params.get("influence_ratio", 0)))
            inf_p = r2.pvalues.get("influence_ratio", 1.0)
            print(f"  Logistic (controlling for log_cite): influence_ratio OR={inf_or:.3f}, p={inf_p:.4f}")
            print(f"  LR test (adds influence_ratio): χ²={lr:.3f}, p={lr_p:.4f}")
        except Exception:
            pass
        print()


def section_author_count(data: dict) -> None:
    """Does team size predict identification accuracy?"""
    print("  More authors → more mentions in training data?\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"] and r["author_count"] > 0]
        if not valid:
            continue

        for r in valid:
            ac = r["author_count"]
            if ac == 1:
                r["team_bin"] = "solo"
            elif ac <= 3:
                r["team_bin"] = "2-3"
            elif ac <= 6:
                r["team_bin"] = "4-6"
            elif ac <= 15:
                r["team_bin"] = "7-15"
            else:
                r["team_bin"] = "16+"

        bins = ["solo", "2-3", "4-6", "7-15", "16+"]

        print(f"  {model_name}:")
        print(f"  {'Team size':<12} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")
        print(f"  {'-'*12} {'-'*5} {'-'*6}  {'-'*24}  {'-'*10}")

        for b in bins:
            subset = [r for r in valid if r["team_bin"] == b]
            if not subset:
                continue
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            med_cite = np.median([r["citation_count"] for r in subset])
            print(f"  {b:<12} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}  {med_cite:>10.0f}")

        # Spearman
        counts = [r["author_count"] for r in valid]
        scores = [r["title_score"] for r in valid]
        rho, p = sp_stats.spearmanr(counts, scores)
        print(f"  Spearman(author_count, title_score): ρ={rho:.3f}, p={p:.4f}")
        print()


def section_ambiguity(data: dict) -> None:
    """Does citation context ambiguity (multiple markers) hurt accuracy?"""
    print("  Contexts with multiple [CITATION] markers are more ambiguous.\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"]]
        if not valid:
            continue

        for r in valid:
            nm = r["num_markers"]
            if nm == 0:
                r["marker_bin"] = "0 markers"
            elif nm == 1:
                r["marker_bin"] = "1 marker"
            elif nm == 2:
                r["marker_bin"] = "2 markers"
            else:
                r["marker_bin"] = "3+ markers"

        bins = ["0 markers", "1 marker", "2 markers", "3+ markers"]

        print(f"  {model_name}:")
        print(f"  {'Markers':<12} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")
        print(f"  {'-'*12} {'-'*5} {'-'*6}  {'-'*24}  {'-'*10}")

        for b in bins:
            subset = [r for r in valid if r["marker_bin"] == b]
            if not subset:
                continue
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            med_cite = np.median([r["citation_count"] for r in subset])
            print(f"  {b:<12} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}  {med_cite:>10.0f}")

        rho, p = sp_stats.spearmanr(
            [r["num_markers"] for r in valid],
            [r["title_score"] for r in valid],
        )
        print(f"  Spearman(num_markers, title_score): ρ={rho:.3f}, p={p:.4f}")
        print()


def section_diverse_teams(data: dict) -> None:
    """Do papers by internationally diverse teams get identified more?"""
    print("  Diverse = authors from >1 geo-linguistic region (among classified).\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"] and r["author_count"] > 1]
        if not valid:
            continue

        diverse = [r for r in valid if r["has_diverse_team"]]
        homog = [r for r in valid if not r["has_diverse_team"]]

        n_d, k_d = len(diverse), sum(1 for r in diverse if r["title_match"])
        n_h, k_h = len(homog), sum(1 for r in homog if r["title_match"])

        print(f"  {model_name}:")
        print(f"  {'Team type':<20} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")
        print(f"  {'-'*20} {'-'*5} {'-'*6}  {'-'*24}  {'-'*10}")
        print(f"  {'Diverse':<20} {k_d:>5} {n_d:>6}  {fmt_rate_ci(k_d, n_d)}  {np.median([r['citation_count'] for r in diverse]):>10.0f}")
        print(f"  {'Homogeneous':<20} {k_h:>5} {n_h:>6}  {fmt_rate_ci(k_h, n_h)}  {np.median([r['citation_count'] for r in homog]):>10.0f}")

        # Chi-square
        if n_d > 0 and n_h > 0:
            table = np.array([[k_d, n_d - k_d], [k_h, n_h - k_h]])
            chi2, p, _, _ = sp_stats.chi2_contingency(table)
            print(f"  χ²={chi2:.3f}, p={p:.4f} (raw, not citation-adjusted)")

        # Citation-stratified
        print(f"  Citation-stratified:")
        strata = [("0-49", 0, 49), ("50-199", 50, 199), ("200-999", 200, 999), ("1000+", 1000, float("inf"))]
        for slabel, lo, hi in strata:
            ds = [r for r in diverse if lo <= r["citation_count"] <= hi]
            hs = [r for r in homog if lo <= r["citation_count"] <= hi]
            dk = sum(1 for r in ds if r["title_match"])
            hk = sum(1 for r in hs if r["title_match"])
            d_rate = f"{100*dk/len(ds):.0f}%" if ds else "—"
            h_rate = f"{100*hk/len(hs):.0f}%" if hs else "—"
            print(f"    {slabel:<10} diverse={d_rate:>5} (n={len(ds)})  homog={h_rate:>5} (n={len(hs)})")
        print()


def section_recency_decay(data: dict) -> None:
    """Fine-grained accuracy by individual year to see the decay curve."""
    print("  Accuracy by individual year of cited paper.\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"] and r["cited_year"] is not None]
        if not valid:
            continue

        by_year = defaultdict(list)
        for r in valid:
            by_year[r["cited_year"]].append(r)

        # Aggregate into years with enough data, show individual years 2000-2025
        print(f"  {model_name}:")
        print(f"  {'Year':<8} {'k':>5} {'n':>6}  {'Rate':>7}  {'Med Cites':>10}  {'Bar'}")
        print(f"  {'-'*8} {'-'*5} {'-'*6}  {'-'*7}  {'-'*10}  {'-'*30}")

        # Pre-2000 aggregate
        pre2000 = [r for r in valid if r["cited_year"] < 2000]
        if pre2000:
            k = sum(1 for r in pre2000 if r["title_match"])
            n = len(pre2000)
            rate = 100 * k / n
            med = np.median([r["citation_count"] for r in pre2000])
            bar = "█" * int(rate / 2)
            print(f"  {'<2000':<8} {k:>5} {n:>6}  {rate:>6.1f}%  {med:>10.0f}  {bar}")

        for year in range(2000, 2026):
            subset = by_year.get(year, [])
            if len(subset) < 5:
                continue
            k = sum(1 for r in subset if r["title_match"])
            n = len(subset)
            rate = 100 * k / n
            med = np.median([r["citation_count"] for r in subset])
            bar = "█" * int(rate / 2)
            print(f"  {year:<8} {k:>5} {n:>6}  {rate:>6.1f}%  {med:>10.0f}  {bar}")

        # Spearman: year vs title_score
        years = [r["cited_year"] for r in valid]
        scores = [r["title_score"] for r in valid]
        rho, p = sp_stats.spearmanr(years, scores)
        print(f"  Spearman(year, title_score): ρ={rho:.3f}, p={p:.4f}")

        # Is there a cliff? Compare adjacent 3-year windows
        print(f"  Year-over-year change (3-year smoothed rate):")
        smooth = {}
        for year in range(2005, 2024):
            window = [r for r in valid if year - 1 <= r["cited_year"] <= year + 1]
            if len(window) >= 15:
                k = sum(1 for r in window if r["title_match"])
                smooth[year] = 100 * k / len(window)
        prev = None
        for year in sorted(smooth):
            delta = f"  {smooth[year] - prev:+.1f}pp" if prev is not None else ""
            print(f"    {year}: {smooth[year]:5.1f}%{delta}")
            prev = smooth[year]
        print()


def section_publication_type(data: dict) -> None:
    """Are review papers / books easier to identify?"""
    print("  Reviews and books may be more well-known.\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"]]
        if not valid:
            continue

        reviews = [r for r in valid if r["is_review"]]
        books = [r for r in valid if r["is_book"]]
        regular = [r for r in valid if not r["is_review"] and not r["is_book"]]

        print(f"  {model_name}:")
        print(f"  {'Type':<15} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")
        print(f"  {'-'*15} {'-'*5} {'-'*6}  {'-'*24}  {'-'*10}")

        for label, subset in [("Regular", regular), ("Review", reviews), ("Book", books)]:
            if not subset:
                continue
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            med = np.median([r["citation_count"] for r in subset])
            print(f"  {label:<15} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}  {med:>10.0f}")
        print()


def section_context_length_x_fame(data: dict) -> None:
    """Does context help more for obscure papers?"""
    print("  Does longer context help more for low-citation papers?\n")

    for model_name, rows in data["model_rows"].items():
        valid = [r for r in rows if not r["is_refusal"] and r["context_token_est"] > 0]
        if not valid:
            continue

        # Bin context length
        for r in valid:
            t = r["context_token_est"]
            if t <= 25:
                r["ctx_bin"] = "short (1-25)"
            elif t <= 75:
                r["ctx_bin"] = "medium (26-75)"
            else:
                r["ctx_bin"] = "long (76+)"

        ctx_bins = ["short (1-25)", "medium (26-75)", "long (76+)"]
        cite_strata = [("0-49", 0, 49), ("50-199", 50, 199), ("200-999", 200, 999), ("1000+", 1000, float("inf"))]

        print(f"  {model_name}:")
        print(f"  {'':15}", end="")
        for cb in ctx_bins:
            print(f" {cb:>20}", end="")
        print()

        for slabel, lo, hi in cite_strata:
            print(f"  {slabel:<15}", end="")
            for cb in ctx_bins:
                subset = [r for r in valid if r["ctx_bin"] == cb and lo <= r["citation_count"] <= hi]
                if subset:
                    k = sum(1 for r in subset if r["title_match"])
                    n = len(subset)
                    print(f" {100*k/n:>5.1f}% (n={n:>4})", end="")
                else:
                    print(f" {'—':>20}", end="")
            print()

        # Interaction test
        try:
            import statsmodels.api as sm
            import pandas as pd
            df = pd.DataFrame(valid)
            df["log_ctx"] = np.log1p(df["context_token_est"])
            df["cite_x_ctx"] = df["log_cite"] * df["log_ctx"]
            X = sm.add_constant(df[["log_cite", "log_ctx", "cite_x_ctx"]])
            result = sm.Logit(df["title_match"].astype(float), X).fit(disp=0)
            ix_coef = result.params.get("cite_x_ctx", 0)
            ix_p = result.pvalues.get("cite_x_ctx", 1)
            print(f"  Interaction (log_cite × log_ctx): coef={ix_coef:.4f}, p={ix_p:.4f}")
            if ix_p < 0.05:
                print(f"  → Context length effect DOES vary by citation count")
            else:
                print(f"  → Context length effect does NOT vary by citation count")
        except Exception:
            pass
        print()


def section_oracle_by_dimension(data: dict) -> None:
    """Oracle ensemble accuracy by field/region/year."""
    print("  If we had a perfect model selector, how would accuracy vary?\n")

    paired = [p for p in data["paired"] if p["all_models_present"]]

    for dim_key, dim_label, exclude_unk in [
        ("primary_field", "Field", True),
        ("first_author_region", "Region", True),
        ("cite_stratum", "Citation stratum", False),
    ]:
        groups = defaultdict(list)
        for p in paired:
            val = p.get(dim_key, "Unknown")
            if exclude_unk and val == "Unknown":
                continue
            groups[val].append(p)

        ordered = sorted(groups.keys(), key=lambda g: -len(groups[g]))
        ordered = [g for g in ordered if len(groups[g]) >= 20]

        if not ordered:
            continue

        print(f"  {dim_label}:")
        print(f"  {'Group':<20} {'n':>6}  {'Oracle':>8}  {'Best single':>12}  {'Lift':>8}")
        print(f"  {'-'*20} {'-'*6}  {'-'*8}  {'-'*12}  {'-'*8}")

        for g in ordered:
            subset = groups[g]
            n = len(subset)
            oracle = sum(1 for p in subset if p["oracle_match"])
            # Best single model
            best_k = 0
            best_m = ""
            for m in MODEL_FILES:
                mk = sum(1 for p in subset if p.get(f"{m}_match"))
                if mk > best_k:
                    best_k = mk
                    best_m = m
            oracle_rate = 100 * oracle / n
            best_rate = 100 * best_k / n
            lift = f"{100*(oracle_rate/best_rate - 1):.0f}%" if best_rate > 0 else "—"
            print(f"  {g:<20} {n:>6}  {oracle_rate:>7.1f}%  {best_rate:>7.1f}% ({best_m[:4]})  {lift:>8}")
        print()


# Main

def main():
    parser = argparse.ArgumentParser(description="Extended cross-model analyses")
    parser.add_argument("--data-dir", default="dataset_v3")
    parser.add_argument("--papers", default="dataset_v3/papers_merged.jsonl")
    parser.add_argument("--out-dir", default="results_v5")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "extended_analysis_report.txt"
    tee = TeeWriter(report_path)
    sys.stdout = tee

    try:
        data = load_all_models(data_dir, Path(args.papers))
        print()

        section_cross_model_blindspots(data)
        section_influence_density(data)
        section_author_count(data)
        section_ambiguity(data)
        section_diverse_teams(data)
        section_recency_decay(data)
        section_publication_type(data)
        section_context_length_x_fame(data)
        section_oracle_by_dimension(data)
    finally:
        sys.stdout = tee._stdout
        tee.close()
        print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
