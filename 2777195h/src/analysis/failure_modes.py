"""Deep failure mode analysis: WHY do models get citations wrong?"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

try:
    from rapidfuzz import fuzz
except ImportError:
    print("rapidfuzz required: pip install rapidfuzz", file=sys.stderr)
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
    _is_genuine_attempt,
)

# Config

DATA_DIR = Path("dataset_v3")
PAPERS_PATH = Path("dataset_v3/papers_merged.jsonl")
OUT_DIR = Path("results_v6")
TITLE_THRESHOLD = 80.0

MODEL_FILES = {
    "gpt4o_mini": "generations.jsonl",
    "gpt4o": "generations_gpt4o.jsonl",
    "mistral": "generations_mistral.jsonl",
    "llama": "generations_llama31.jsonl",
    "qwen3": "generations_qwen3.jsonl",
}


# Data loading

def load_all():
    prompts = read_jsonl(DATA_DIR / "prompts.jsonl")
    prompts_by_id = {p["prompt_id"]: p for p in prompts}

    papers = {p.get("arxiv_id") or p.get("s2_id", ""): p
              for p in read_jsonl(PAPERS_PATH)}

    enriched_contexts = {}
    epath = DATA_DIR / "citation_contexts_enriched.jsonl"
    if epath.exists():
        for row in read_jsonl(epath):
            key = (row.get("source_paper_key", ""), row.get("cited_paper_s2_id", ""))
            enriched_contexts[key] = row

    enriched_papers = {}
    ppath = DATA_DIR / "cited_papers_enriched.jsonl"
    if ppath.exists():
        for row in read_jsonl(ppath):
            enriched_papers[row.get("s2_id", "")] = row

    # Build per-model scored rows
    all_models = {}
    for model_name, gen_file in MODEL_FILES.items():
        gen_path = DATA_DIR / gen_file
        if not gen_path.exists():
            continue
        gens = {g["prompt_id"]: g for g in read_jsonl(gen_path)}

        rows = []
        for prompt in prompts:
            pid = prompt["prompt_id"]
            gen = gens.get(pid)
            if not gen:
                continue

            raw = gen.get("raw_output_text", "") or ""
            ic = prompt.get("input_context") or {}
            gt_refs = ic.get("ground_truth_refs") or []
            if not gt_refs:
                continue
            gt = gt_refs[0]
            meta = prompt.get("context_metadata", {}) or {}
            gt_title = gt.get("title", "")
            gt_year = gt.get("year")
            gt_arxiv = gt.get("arxiv_id", "")
            gt_s2 = meta.get("cited_paper_s2_id", "")
            cite_count = meta.get("cited_paper_citation_count", 0) or 0

            pred = parse_generation_output(raw)
            scores = compute_match_scores(pred, {
                "title": gt_title,
                "year": gt_year,
                "arxiv_id": gt_arxiv,
            })

            is_refusal = not _is_genuine_attempt(raw)

            # Get enriched metadata
            source_key = ic.get("source_paper_key", "")
            ctx_enriched = enriched_contexts.get((source_key, gt_s2), {})
            paper_enriched = enriched_papers.get(gt_s2, {})

            rows.append({
                "prompt_id": pid,
                "condition": prompt.get("context_condition", ""),
                "gt_title": gt_title,
                "gt_year": gt_year,
                "gt_arxiv": gt_arxiv,
                "gt_s2": gt_s2,
                "cite_count": cite_count,
                "pred_title": scores.get("pred_title", ""),
                "pred_year": pred.get("year", ""),
                "pred_arxiv": pred.get("arxiv", ""),
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= TITLE_THRESHOLD,
                "year_match": scores.get("year_match", False),
                "arxiv_match": scores.get("arxiv_match", False),
                "is_refusal": is_refusal,
                "raw_output": raw,
                "context_text": ic.get("text", ""),
                "intent": meta.get("intent", ""),
                "is_influential": meta.get("is_influential", False),
                "field": (ctx_enriched.get("cited_fields") or ["Unknown"])[0] if ctx_enriched.get("cited_fields") else "Unknown",
                "venue": ctx_enriched.get("cited_venue", "Unknown"),
                "region": (ctx_enriched.get("cited_author_origins", {}) or {}).get("primary_region", "Unknown"),
                "source_paper": prompt.get("topic_query", ""),
            })

        all_models[model_name] = rows

    return all_models, enriched_papers


def _cite_bucket(c):
    if c < 50: return "0-49"
    if c < 200: return "50-199"
    if c < 1000: return "200-999"
    return "1000+"


# Section 1: Failure Taxonomy

def classify_failure(row):
    """Classify a single prediction into a failure mechanism."""
    if row["is_refusal"]:
        return "refusal"
    if row["title_match"]:
        return "correct"

    score = row["title_score"]
    pred_t = normalize_title(row["pred_title"])
    gt_t = normalize_title(row["gt_title"])

    if not pred_t:
        return "empty_prediction"

    # Near miss: substantial overlap but not enough
    if score >= 60:
        return "near_miss"

    # Check if predicted title shares significant words with GT
    pred_words = set(pred_t.split()) - {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "from"}
    gt_words = set(gt_t.split()) - {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "from"}

    if gt_words and pred_words:
        overlap = len(pred_words & gt_words) / len(gt_words)
        if overlap >= 0.3:
            return "partial_overlap"

    # Year displacement: predicted something from a different year
    try:
        pred_y = int(row["pred_year"])
        gt_y = int(row["gt_year"])
        if abs(pred_y - gt_y) <= 2 and overlap >= 0.15:
            return "temporal_neighbor"
    except (ValueError, TypeError):
        pass

    # Complete fabrication
    if score < 20:
        return "fabrication"

    return "wrong_paper"


def section_failure_taxonomy(all_models):
    print("  How failures are classified:")
    print("    correct          — title match ≥80")
    print("    refusal          — model declined to answer")
    print("    empty_prediction — model gave no title")
    print("    near_miss        — score 60-79 (close but not quite)")
    print("    partial_overlap  — ≥30% keyword overlap with GT")
    print("    temporal_neighbor— nearby year + some word overlap")
    print("    wrong_paper      — score 20-59, different paper")
    print("    fabrication      — score <20, likely invented title")
    print()

    for model, rows in all_models.items():
        cats = Counter(classify_failure(r) for r in rows)
        n = len(rows)
        print(f"  {model}:")
        print(f"  {'Category':<22} {'Count':>7} {'Rate':>8}")
        print(f"  {'-'*22} {'-'*7} {'-'*8}")
        for cat in ["correct", "near_miss", "partial_overlap", "temporal_neighbor",
                     "wrong_paper", "fabrication", "empty_prediction", "refusal"]:
            c = cats.get(cat, 0)
            print(f"  {cat:<22} {c:>7} {c/n*100:>7.1f}%")
        print()


# Section 2: Near-Miss Analysis

def section_near_misses(all_models):
    print("  These are cases where the model was close but not quite right.")
    print("  Understanding near-misses reveals what partial knowledge models have.")
    print()

    for model, rows in all_models.items():
        near = [r for r in rows if not r["is_refusal"] and 50 <= r["title_score"] < 80]
        attempts = [r for r in rows if not r["is_refusal"]]
        print(f"  {model}: {len(near)} near-misses ({len(near)/len(attempts)*100:.1f}% of attempts)")

        if not near:
            print()
            continue

        # Score distribution within near-misses
        scores = [r["title_score"] for r in near]
        print(f"    Score distribution: mean={np.mean(scores):.1f}, median={np.median(scores):.1f}")

        # Year match rate among near-misses
        year_ok = sum(1 for r in near if r["year_match"] is True)
        print(f"    Year correct among near-misses: {year_ok}/{len(near)} ({year_ok/len(near)*100:.1f}%)")

        # Show examples
        near_sorted = sorted(near, key=lambda x: -x["title_score"])[:5]
        print(f"    Top near-misses:")
        for r in near_sorted:
            print(f"      score={r['title_score']:.0f}  year_ok={r['year_match']}")
            gt_short = r['gt_title'][:70] + ("..." if len(r['gt_title']) > 70 else "")
            pr_short = r['pred_title'][:70] + ("..." if len(r['pred_title']) > 70 else "")
            print(f"        GT:   {gt_short}")
            print(f"        Pred: {pr_short}")
        print()


# Section 3: Hallucination Patterns — Title Structure

def section_hallucination_patterns(all_models):
    print("  Structural analysis of incorrect predictions.")
    print()

    for model, rows in all_models.items():
        wrong = [r for r in rows if not r["is_refusal"] and not r["title_match"] and r["pred_title"]]
        if not wrong:
            continue

        print(f"  {model} ({len(wrong)} incorrect non-empty predictions):")

        # Title length comparison
        gt_lens = [len(r["gt_title"].split()) for r in wrong]
        pred_lens = [len(r["pred_title"].split()) for r in wrong]
        print(f"    GT title length:   mean={np.mean(gt_lens):.1f} words, median={np.median(gt_lens):.0f}")
        print(f"    Pred title length: mean={np.mean(pred_lens):.1f} words, median={np.median(pred_lens):.0f}")

        # Common patterns in predicted titles
        # Check for "A Survey of..." / "A Review of..." patterns
        survey_count = sum(1 for r in wrong if re.search(r'\b(survey|review|overview|tutorial)\b', r["pred_title"], re.I))
        print(f"    Survey/review in wrong prediction: {survey_count} ({survey_count/len(wrong)*100:.1f}%)")

        # Check for colon usage (common academic pattern)
        colon_gt = sum(1 for r in wrong if ":" in r["gt_title"])
        colon_pred = sum(1 for r in wrong if ":" in r["pred_title"])
        print(f"    Contains colon: GT={colon_gt/len(wrong)*100:.1f}%, Pred={colon_pred/len(wrong)*100:.1f}%")

        # Word-level overlap analysis
        overlaps = []
        for r in wrong:
            pred_w = set(normalize_title(r["pred_title"]).split()) - {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with"}
            gt_w = set(normalize_title(r["gt_title"]).split()) - {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with"}
            if gt_w:
                overlaps.append(len(pred_w & gt_w) / len(gt_w))
        print(f"    Word overlap with GT: mean={np.mean(overlaps)*100:.1f}%, median={np.median(overlaps)*100:.1f}%")

        # Bucket: zero overlap vs some overlap
        if overlaps:
            zero_overlap = sum(1 for o in overlaps if o == 0)
            some_overlap = sum(1 for o in overlaps if 0 < o < 0.5)
            high_overlap = sum(1 for o in overlaps if o >= 0.5)
            print(f"    Zero word overlap: {zero_overlap/len(overlaps)*100:.1f}%  |  "
                  f"Some (1-49%): {some_overlap/len(overlaps)*100:.1f}%  |  "
                  f"High (50%+): {high_overlap/len(overlaps)*100:.1f}%")
        print()


# Section 4: Title Token Overlap (Jaccard by score bin)

def section_token_overlap(all_models):
    print("  How does word-level Jaccard overlap correlate with fuzzy title score?")
    print("  This reveals whether failures are 'total invention' vs 'partial recall'.")
    print()

    STOPWORDS = {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "from", "by", "is", "are", "at"}

    # Use gpt4o_mini as representative
    model = "gpt4o_mini"
    rows = all_models.get(model, [])
    attempts = [r for r in rows if not r["is_refusal"] and r["pred_title"]]

    bins = [(0, 19, "0-19"), (20, 39, "20-39"), (40, 59, "40-59"),
            (60, 79, "60-79"), (80, 100, "80-100")]

    print(f"  Model: {model} ({len(attempts)} attempts with predictions)")
    print(f"  {'Score bin':<12} {'n':>6} {'Mean Jaccard':>14} {'Mean recall':>14} {'Mean precision':>14}")
    print(f"  {'-'*12} {'-'*6} {'-'*14} {'-'*14} {'-'*14}")

    for lo, hi, label in bins:
        bin_rows = [r for r in attempts if lo <= r["title_score"] <= hi]
        if not bin_rows:
            continue

        jaccards = []
        recalls = []
        precisions = []
        for r in bin_rows:
            pred_w = set(normalize_title(r["pred_title"]).split()) - STOPWORDS
            gt_w = set(normalize_title(r["gt_title"]).split()) - STOPWORDS
            if gt_w and pred_w:
                inter = len(pred_w & gt_w)
                union = len(pred_w | gt_w)
                jaccards.append(inter / union if union else 0)
                recalls.append(inter / len(gt_w))
                precisions.append(inter / len(pred_w))

        if jaccards:
            print(f"  {label:<12} {len(bin_rows):>6} {np.mean(jaccards)*100:>13.1f}% "
                  f"{np.mean(recalls)*100:>13.1f}% {np.mean(precisions)*100:>13.1f}%")

    print()
    print("  Interpretation: If low-score bins still have >0% recall,")
    print("  models have partial knowledge of the correct paper.")
    print()


# Section 5: Temporal Displacement

def section_temporal_displacement(all_models):
    print("  When models predict the wrong paper, how far off is the year?")
    print("  Direction: positive = model predicts a newer paper than GT.")
    print()

    for model, rows in all_models.items():
        wrong = []
        for r in rows:
            if r["is_refusal"] or r["title_match"]:
                continue
            try:
                pred_y = int(r["pred_year"])
                gt_y = int(r["gt_year"])
                if 1950 <= pred_y <= 2025 and 1950 <= gt_y <= 2025:
                    wrong.append({"delta": pred_y - gt_y, "gt_year": gt_y, **r})
            except (ValueError, TypeError):
                continue

        if not wrong:
            continue

        deltas = [w["delta"] for w in wrong]
        print(f"  {model} ({len(wrong)} scorable wrong predictions):")
        print(f"    Mean year error: {np.mean(deltas):+.2f} years")
        print(f"    Median year error: {np.median(deltas):+.1f} years")
        print(f"    Std: {np.std(deltas):.1f} years")

        # Direction breakdown
        older = sum(1 for d in deltas if d < -2)
        close = sum(1 for d in deltas if -2 <= d <= 2)
        newer = sum(1 for d in deltas if d > 2)
        print(f"    Predicts older (>2yr): {older/len(deltas)*100:.1f}%")
        print(f"    Within ±2 years:       {close/len(deltas)*100:.1f}%")
        print(f"    Predicts newer (>2yr): {newer/len(deltas)*100:.1f}%")

        # Does direction correlate with GT year?
        recent_wrong = [w for w in wrong if w["gt_year"] >= 2018]
        old_wrong = [w for w in wrong if w["gt_year"] < 2018]
        if recent_wrong and old_wrong:
            recent_delta = np.mean([w["delta"] for w in recent_wrong])
            old_delta = np.mean([w["delta"] for w in old_wrong])
            print(f"    Mean error for GT≥2018: {recent_delta:+.2f} | GT<2018: {old_delta:+.2f}")

        print()


# Section 6: Famous-Paper Substitution

def section_famous_substitution(all_models, enriched_papers):
    print("  Do models default to well-known papers when unsure?")
    print("  We check if predicted titles match OTHER papers in our dataset")
    print("  (i.e., the model outputs a real but wrong paper).")
    print()

    # Build a lookup of all known titles in our dataset
    known_titles = {}
    for s2_id, paper in enriched_papers.items():
        t = normalize_title(paper.get("title", ""))
        if t:
            known_titles[t] = {
                "s2_id": s2_id,
                "cite_count": paper.get("citation_count", 0) or 0,
                "title": paper.get("title", ""),
            }

    for model, rows in all_models.items():
        wrong = [r for r in rows if not r["is_refusal"] and not r["title_match"] and r["pred_title"]]
        if not wrong:
            continue

        substitutions = []
        for r in wrong:
            pred_norm = normalize_title(r["pred_title"])
            # Check against all known papers (fuzzy match)
            best_match = None
            best_score = 0
            for kt, kinfo in known_titles.items():
                if kinfo["s2_id"] == r["gt_s2"]:
                    continue  # skip the actual GT
                sc = fuzz.token_set_ratio(pred_norm, kt)
                if sc > best_score:
                    best_score = sc
                    best_match = kinfo

            if best_score >= 80 and best_match:
                substitutions.append({
                    "pred_title": r["pred_title"],
                    "gt_title": r["gt_title"],
                    "gt_cites": r["cite_count"],
                    "sub_title": best_match["title"],
                    "sub_cites": best_match["cite_count"],
                    "match_score": best_score,
                })

        print(f"  {model}: {len(substitutions)}/{len(wrong)} wrong predictions match another "
              f"known paper ({len(substitutions)/len(wrong)*100:.1f}%)")

        if substitutions:
            # Compare citation counts: substituted vs GT
            sub_cites = [s["sub_cites"] for s in substitutions]
            gt_cites = [s["gt_cites"] for s in substitutions]
            more_famous = sum(1 for s, g in zip(sub_cites, gt_cites) if s > g)
            print(f"    Substituted paper MORE cited than GT: "
                  f"{more_famous}/{len(substitutions)} ({more_famous/len(substitutions)*100:.1f}%)")
            print(f"    Median cites — substituted: {np.median(sub_cites):.0f} vs GT: {np.median(gt_cites):.0f}")

            # Examples
            top_subs = sorted(substitutions, key=lambda x: -x["sub_cites"])[:3]
            print(f"    Examples (highest-cited substitutions):")
            for s in top_subs:
                print(f"      GT ({s['gt_cites']} cites): {s['gt_title'][:65]}...")
                print(f"      Pred ({s['sub_cites']} cites): {s['sub_title'][:65]}...")
                print()

        print()


# Section 7: Cross-Model Failure Agreement

def section_failure_agreement(all_models):
    print("  Do all models fail on the same papers, or different ones?")
    print("  High agreement = inherent difficulty; low = model-specific weakness.")
    print()

    model_names = list(all_models.keys())
    # Build per-prompt success/fail flags
    prompt_results = defaultdict(dict)
    for model, rows in all_models.items():
        for r in rows:
            prompt_results[r["prompt_id"]][model] = {
                "match": r["title_match"],
                "refusal": r["is_refusal"],
                "score": r["title_score"],
            }

    # Count failure patterns
    all_fail = 0
    any_succeed = 0
    total = 0
    fail_by_n = Counter()

    for pid, models in prompt_results.items():
        if len(models) < len(model_names):
            continue
        total += 1
        n_correct = sum(1 for m in model_names if models[m]["match"])
        n_refuse = sum(1 for m in model_names if models[m]["refusal"])
        fail_by_n[n_correct] += 1

        if n_correct == 0:
            all_fail += 1
        else:
            any_succeed += 1

    print(f"  Common prompts: {total}")
    print(f"  All 5 models fail: {all_fail} ({all_fail/total*100:.1f}%)")
    print(f"  At least 1 succeeds: {any_succeed} ({any_succeed/total*100:.1f}%)")
    print()

    # Characterize "universally hard" papers (all fail, none refuse)
    hard_papers = []
    for pid, models in prompt_results.items():
        if len(models) < len(model_names):
            continue
        if all(not models[m]["match"] for m in model_names):
            # Find the row with metadata
            for model in model_names:
                for r in all_models[model]:
                    if r["prompt_id"] == pid:
                        hard_papers.append(r)
                        break
                break

    # Properties of universally hard papers vs sometimes-correct
    easy_pids = set()
    for pid, models in prompt_results.items():
        if len(models) < len(model_names):
            continue
        if any(models[m]["match"] for m in model_names):
            easy_pids.add(pid)

    easy_papers = []
    for model in model_names[:1]:
        for r in all_models[model]:
            if r["prompt_id"] in easy_pids:
                easy_papers.append(r)

    if hard_papers and easy_papers:
        hard_cites = [p["cite_count"] for p in hard_papers]
        easy_cites = [p["cite_count"] for p in easy_papers]

        print(f"  Universally hard (n={len(hard_papers)}):")
        print(f"    Median citations: {np.median(hard_cites):.0f}")
        print(f"    Mean citations: {np.mean(hard_cites):.0f}")
        hard_years = [int(p["gt_year"]) for p in hard_papers if p["gt_year"]]
        if hard_years:
            print(f"    Median year: {int(np.median(hard_years))}")

        print(f"  Sometimes correct (n={len(easy_papers)}):")
        print(f"    Median citations: {np.median(easy_cites):.0f}")
        print(f"    Mean citations: {np.mean(easy_cites):.0f}")
        easy_years = [int(p["gt_year"]) for p in easy_papers if p["gt_year"]]
        if easy_years:
            print(f"    Median year: {int(np.median(easy_years))}")

        # Mann-Whitney test on citations
        stat, pval = sp_stats.mannwhitneyu(easy_cites, hard_cites, alternative="greater")
        print(f"\n    Mann-Whitney (easy > hard citations): U={stat:.0f}, p={pval:.4f}")

        # Field distribution comparison
        print(f"\n  Field distribution:")
        hard_fields = Counter(p["field"] for p in hard_papers)
        easy_fields = Counter(p["field"] for p in easy_papers)
        all_fields = sorted(set(list(hard_fields.keys()) + list(easy_fields.keys())),
                          key=lambda f: -(hard_fields.get(f, 0) + easy_fields.get(f, 0)))
        print(f"  {'Field':<25} {'Hard':>8} {'Easy':>8}")
        print(f"  {'-'*25} {'-'*8} {'-'*8}")
        for f in all_fields[:8]:
            h = hard_fields.get(f, 0)
            e = easy_fields.get(f, 0)
            hp = h / len(hard_papers) * 100 if hard_papers else 0
            ep = e / len(easy_papers) * 100 if easy_papers else 0
            print(f"  {f:<25} {hp:>7.1f}% {ep:>7.1f}%")

    print()


# Section 8: Context Signal Analysis

def section_context_signals(all_models):
    print("  What features of the citation context predict success/failure?")
    print()

    STOPWORDS = {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "from", "by", "is", "are", "at", "this", "that", "we", "our", "their"}

    model = "gpt4o_mini"
    rows = all_models.get(model, [])
    attempts = [r for r in rows if not r["is_refusal"]]

    if not attempts:
        return

    print(f"  Model: {model} ({len(attempts)} attempts)")
    print()

    # Feature 1: Does the context mention the cited paper's title words?
    print("     Do contexts that contain words from the cited title help?")
    print()

    leakage_bins = {"0%": [], "1-20%": [], "21-50%": [], "51%+": []}
    for r in attempts:
        ctx_words = set(normalize_title(r["context_text"]).split()) - STOPWORDS
        gt_words = set(normalize_title(r["gt_title"]).split()) - STOPWORDS
        if not gt_words:
            continue
        leak = len(ctx_words & gt_words) / len(gt_words)
        if leak == 0:
            leakage_bins["0%"].append(r)
        elif leak <= 0.2:
            leakage_bins["1-20%"].append(r)
        elif leak <= 0.5:
            leakage_bins["21-50%"].append(r)
        else:
            leakage_bins["51%+"].append(r)

    print(f"  {'Title leak':<14} {'n':>6} {'Match rate':>12} {'Med cites':>10}")
    print(f"  {'-'*14} {'-'*6} {'-'*12} {'-'*10}")
    for label in ["0%", "1-20%", "21-50%", "51%+"]:
        bin_rows = leakage_bins[label]
        if not bin_rows:
            continue
        k = sum(1 for r in bin_rows if r["title_match"])
        n = len(bin_rows)
        mc = np.median([r["cite_count"] for r in bin_rows])
        print(f"  {label:<14} {n:>6} {k/n*100:>11.1f}% {mc:>10.0f}")

    print()

    # Feature 2: Author names in context
    print("     Contexts with author names give a stronger signal.")
    print()

    # Simple heuristic: context contains [AUTHOR_REF] marker or "et al."
    has_author_ids = set()
    has_author = []
    for r in attempts:
        if "et al" in r["context_text"].lower() or "AUTHOR_REF" in r["context_text"]:
            has_author.append(r)
            has_author_ids.add(id(r))
    no_author = [r for r in attempts if id(r) not in has_author_ids]

    if has_author and no_author:
        k_a = sum(1 for r in has_author if r["title_match"])
        k_n = sum(1 for r in no_author if r["title_match"])
        print(f"    With author signal: {k_a}/{len(has_author)} ({k_a/len(has_author)*100:.1f}%)")
        print(f"    No author signal:   {k_n}/{len(no_author)} ({k_n/len(no_author)*100:.1f}%)")
        # Chi-square
        table = np.array([[k_a, len(has_author)-k_a], [k_n, len(no_author)-k_n]])
        if table.min() >= 5:
            chi2, p, _, _ = sp_stats.chi2_contingency(table)
            print(f"    Chi-square: {chi2:.2f}, p={p:.4f}")
    print()

    # Feature 3: Context length
    ctx_lens_correct = [len(r["context_text"].split()) for r in attempts if r["title_match"]]
    ctx_lens_wrong = [len(r["context_text"].split()) for r in attempts if not r["title_match"]]
    if ctx_lens_correct and ctx_lens_wrong:
        print(f"    Correct: mean={np.mean(ctx_lens_correct):.0f} words, median={np.median(ctx_lens_correct):.0f}")
        print(f"    Wrong:   mean={np.mean(ctx_lens_wrong):.0f} words, median={np.median(ctx_lens_wrong):.0f}")
        stat, p = sp_stats.mannwhitneyu(ctx_lens_correct, ctx_lens_wrong, alternative="two-sided")
        print(f"    Mann-Whitney U: {stat:.0f}, p={p:.4f}")
    print()

    # Feature 4: Citation intent
    intent_groups = defaultdict(list)
    for r in attempts:
        intent_groups[r["intent"] or "unknown"].append(r)

    print(f"  {'Intent':<22} {'n':>6} {'Match':>8} {'Rate':>8}")
    print(f"  {'-'*22} {'-'*6} {'-'*8} {'-'*8}")
    for intent in sorted(intent_groups.keys(), key=lambda i: -len(intent_groups[i])):
        grp = intent_groups[intent]
        k = sum(1 for r in grp if r["title_match"])
        print(f"  {intent:<22} {len(grp):>6} {k:>8} {k/len(grp)*100:>7.1f}%")
    print()


# Section 9: Refusal Analysis

def section_refusal_analysis(all_models):
    print("  What triggers a model to refuse vs attempt?")
    print()

    for model, rows in all_models.items():
        refusals = [r for r in rows if r["is_refusal"]]
        attempts = [r for r in rows if not r["is_refusal"]]
        n = len(rows)

        if not refusals:
            print(f"  {model}: {len(refusals)}/{n} refusals ({len(refusals)/n*100:.1f}%) — too few to analyze")
            print()
            continue

        print(f"  {model}: {len(refusals)}/{n} refusals ({len(refusals)/n*100:.1f}%)")

        # Compare citation counts
        ref_cites = [r["cite_count"] for r in refusals]
        att_cites = [r["cite_count"] for r in attempts]
        print(f"    Median citations — refusal: {np.median(ref_cites):.0f} vs attempt: {np.median(att_cites):.0f}")

        # Compare conditions
        ref_cond = Counter(r["condition"] for r in refusals)
        att_cond = Counter(r["condition"] for r in attempts)
        print(f"    Condition distribution:")
        for cond in ["context_only", "context_with_abstract"]:
            rc = ref_cond.get(cond, 0)
            ac = att_cond.get(cond, 0)
            print(f"      {cond}: refusal={rc} ({rc/len(refusals)*100:.1f}%), attempt={ac} ({ac/len(attempts)*100:.1f}%)")

        # Would refusals have been correct? (hypothetical accuracy if forced)
        # We can't know for sure, but we can look at citation count distribution
        # Compare refusal cite_count vs correct attempt cite_count
        correct = [r for r in attempts if r["title_match"]]
        if correct:
            correct_cites = [r["cite_count"] for r in correct]
            print(f"    Median citations — correct attempts: {np.median(correct_cites):.0f}")

        # Sample refusal text
        print(f"    Sample refusal outputs:")
        for r in refusals[:3]:
            text = r["raw_output"][:120].replace("\n", " ").strip()
            print(f"      \"{text}...\"")

        # Refusal rate by citation bucket
        print(f"    Refusal rate by citation bucket:")
        for bucket in ["0-49", "50-199", "200-999", "1000+"]:
            bucket_all = [r for r in rows if _cite_bucket(r["cite_count"]) == bucket]
            bucket_ref = [r for r in bucket_all if r["is_refusal"]]
            if bucket_all:
                print(f"      {bucket:<10}: {len(bucket_ref)}/{len(bucket_all)} ({len(bucket_ref)/len(bucket_all)*100:.1f}%)")

        print()


# Section 10: Failure Mode × Citation Count Interaction

def section_failure_by_fame(all_models):
    print("  How does the TYPE of failure change with citation count?")
    print()

    model = "gpt4o_mini"
    rows = all_models.get(model, [])

    buckets = ["0-49", "50-199", "200-999", "1000+"]
    cats = ["correct", "near_miss", "partial_overlap", "wrong_paper", "fabrication", "refusal"]

    header = f"  {'Bucket':<12}"
    for c in cats:
        header += f" {c:>14}"
    header += f" {'n':>8}"
    print(f"  {model}:")
    print(header)
    print(f"  {'-'*12}" + f" {'-'*14}" * len(cats) + f" {'-'*8}")

    for bucket in buckets:
        bucket_rows = [r for r in rows if _cite_bucket(r["cite_count"]) == bucket]
        n = len(bucket_rows)
        if not n:
            continue
        counts = Counter(classify_failure(r) for r in bucket_rows)
        line = f"  {bucket:<12}"
        for c in cats:
            ct = counts.get(c, 0)
            line += f" {ct/n*100:>13.1f}%"
        line += f" {n:>8}"
        print(line)

    print()
    print("  Key question: Do near-misses increase with fame (models almost")
    print("  know it) or are all failures equally 'hard' regardless of fame?")
    print()


# Main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "failure_modes_report.txt"
    tee = TeeWriter(report_path)
    sys.stdout = tee

    try:
        all_models, enriched_papers = load_all()
        for model, rows in all_models.items():
            print(f"  {model}: {len(rows)} rows")
        print()

        section_failure_taxonomy(all_models)
        section_near_misses(all_models)
        section_hallucination_patterns(all_models)
        section_token_overlap(all_models)
        section_temporal_displacement(all_models)
        section_famous_substitution(all_models, enriched_papers)
        section_failure_agreement(all_models)
        section_context_signals(all_models)
        section_refusal_analysis(all_models)
        section_failure_by_fame(all_models)

    finally:
        sys.stdout = tee._stdout
        tee.close()
        print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
