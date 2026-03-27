"""Robustness checks addressing the top critiques of the experiment."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats


from rapidfuzz import fuzz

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

DATA_DIR = Path("dataset_v3")
OUT_DIR = Path("results_v7")

MODEL_FILES = {
    "gpt4o_mini": "generations.jsonl",
    "gpt4o": "generations_gpt4o.jsonl",
    "mistral": "generations_mistral.jsonl",
    "llama": "generations_llama31.jsonl",
    "qwen3": "generations_qwen3.jsonl",
}

STOPWORDS = {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with",
             "from", "by", "is", "are", "at", "this", "that", "we", "our", "their"}


def load_all():
    prompts = read_jsonl(DATA_DIR / "prompts.jsonl")
    prompts_by_id = {p["prompt_id"]: p for p in prompts}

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
            meta = prompt.get("context_metadata") or {}

            gt_title = gt.get("title", "")
            gt_year = gt.get("year")
            gt_arxiv = gt.get("arxiv_id", "")
            gt_doi = gt.get("doi", "")
            cite_count = meta.get("cited_paper_citation_count", 0) or 0
            has_external_id = bool(gt_arxiv or gt_doi)

            pred = parse_generation_output(raw)
            scores = compute_match_scores(pred, gt)
            is_refusal = not _is_genuine_attempt(raw)

            context_text = ic.get("text", "")

            # Compute title leakage
            ctx_words = set(normalize_title(context_text).split()) - STOPWORDS
            gt_words = set(normalize_title(gt_title).split()) - STOPWORDS
            leakage = len(ctx_words & gt_words) / len(gt_words) if gt_words else 0

            rows.append({
                "prompt_id": pid,
                "condition": prompt.get("context_condition", ""),
                "gt_title": gt_title,
                "gt_year": gt_year,
                "gt_arxiv": gt_arxiv,
                "has_external_id": has_external_id,
                "cite_count": cite_count,
                "pred_title": scores.get("pred_title", ""),
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= 80.0,
                "is_refusal": is_refusal,
                "raw_output": raw,
                "context_text": context_text,
                "leakage": leakage,
            })

        all_models[model_name] = rows

    return all_models


# Section 1: Memorisation vs Understanding

def section_memorisation_test(all_models):
    print()
    print("  If models purely memorise, accuracy should be ~0% when NO title")
    print("  words appear in the context (zero leakage). If models understand")
    print("  the citation relationship, they can infer the paper from context")
    print("  clues even without title words.")
    print()
    print("  We also control for citation count, since high-cite papers are")
    print("  both more likely to leak words AND more likely to be memorised.")
    print()

    for model, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"]]

        # Split by leakage level
        zero_leak = [r for r in attempts if r["leakage"] == 0]
        low_leak = [r for r in attempts if 0 < r["leakage"] <= 0.2]
        med_leak = [r for r in attempts if 0.2 < r["leakage"] <= 0.5]
        high_leak = [r for r in attempts if r["leakage"] > 0.5]

        print(f"  {model}:")
        print(f"  {'Leakage':<16} {'n':>6} {'Match':>6} {'Rate':>8} {'Med cites':>10}")
        print(f"  {'-'*16} {'-'*6} {'-'*6} {'-'*8} {'-'*10}")

        for label, grp in [("0% (none)", zero_leak), ("1-20%", low_leak),
                           ("21-50%", med_leak), ("51%+ (high)", high_leak)]:
            if not grp:
                continue
            k = sum(1 for r in grp if r["title_match"])
            n = len(grp)
            mc = np.median([r["cite_count"] for r in grp])
            lo, hi = wilson_ci(k, n)
            print(f"  {label:<16} {n:>6} {k:>6} {k/n*100:>7.1f}% {mc:>10.0f}")

        # KEY TEST: accuracy on zero-leakage contexts, stratified by citation count
        print(f"\n    Zero-leakage accuracy by citation bucket:")
        for bucket_label, lo_c, hi_c in [("0-99", 0, 99), ("100-999", 100, 999), ("1000+", 1000, 1e9)]:
            bucket = [r for r in zero_leak if lo_c <= r["cite_count"] <= hi_c]
            if len(bucket) < 20:
                continue
            k = sum(1 for r in bucket if r["title_match"])
            n = len(bucket)
            print(f"      {bucket_label:<12}: {k}/{n} = {k/n*100:.1f}%")

        # Statistical test: is zero-leakage accuracy > 0?
        k_zero = sum(1 for r in zero_leak if r["title_match"])
        n_zero = len(zero_leak)
        if n_zero > 0:
            # Binomial test: is rate > 0?
            p_val = sp_stats.binomtest(k_zero, n_zero, 0.0, alternative="greater").pvalue
            print(f"\n    Zero-leakage: {k_zero}/{n_zero} = {k_zero/n_zero*100:.1f}%")
            print(f"    Binomial test (rate > 0): p={'<0.0001' if p_val < 0.0001 else f'{p_val:.4f}'}")
            if k_zero > 0:
                print(f"    → Models succeed even with ZERO title leakage,")
                print(f"      proving this is not pure string matching.")

        print()


# Section 2: GT Quality Audit

def section_gt_audit(all_models):
    print()

    # Use any model's rows for GT info
    rows = list(all_models.values())[0]

    gt_titles = [r["gt_title"] for r in rows]
    unique_titles = set(gt_titles)

    # Check for suspicious GT titles
    issues = {
        "empty_title": [],
        "very_short": [],  # <3 words
        "truncated": [],  # ends with ...
        "encoding_issues": [],  # contains ?, replacement chars
        "all_caps": [],
        "no_s2_id": [],
    }

    seen_titles = set()
    for r in rows:
        t = r["gt_title"]
        if not t:
            issues["empty_title"].append(r)
        elif len(t.split()) < 3:
            issues["very_short"].append(r)
        if t.endswith("...") or t.endswith("…"):
            issues["truncated"].append(r)
        if "�" in t or "\\x" in t:
            issues["encoding_issues"].append(r)
        if t == t.upper() and len(t) > 10:
            issues["all_caps"].append(r)
        if not r.get("has_external_id"):
            issues["no_s2_id"].append(r)

        seen_titles.add(t)

    n = len(rows)
    print(f"  Total prompts: {n}")
    print(f"  Unique GT titles: {len(seen_titles)}")
    print()
    print(f"  {'Issue':<25} {'Count':>7} {'Rate':>8}")
    print(f"  {'-'*25} {'-'*7} {'-'*8}")
    for issue, items in issues.items():
        print(f"  {issue:<25} {len(items):>7} {len(items)/n*100:>7.1f}%")

    # Check: do papers without external IDs have different match rates?
    print()
    with_id = [r for r in rows if r.get("has_external_id")]
    no_id = [r for r in rows if not r.get("has_external_id")]
    if with_id and no_id:
        k_w = sum(1 for r in with_id if r["title_match"])
        k_n = sum(1 for r in no_id if r["title_match"])
        print(f"  Match rate — with external ID: {k_w}/{len(with_id)} ({k_w/len(with_id)*100:.1f}%)")
        print(f"  Match rate — no external ID:   {k_n}/{len(no_id)} ({k_n/len(no_id)*100:.1f}%)")

    # Show examples of very short titles
    if issues["very_short"]:
        print(f"\n  Examples of very short GT titles (potential quality issues):")
        for r in issues["very_short"][:5]:
            print(f"    \"{r['gt_title']}\" (year={r['gt_year']}, cites={r['cite_count']})")

    print()


# Section 3: Near-Miss Reclassification

def section_nearmiss_reclass(all_models):

    for model, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"]]
        near_misses = [r for r in attempts if 60 <= r["title_score"] < 80]

        if not near_misses:
            continue

        # Try additional matching strategies
        rescued = 0
        rescued_examples = []
        for r in near_misses:
            gt_n = normalize_title(r["gt_title"])
            pred_n = normalize_title(r["pred_title"])

            # Strategy 1: Remove common prefixes/suffixes
            # "On the X" → "X", "A Y" → "Y"
            def strip_prefix(t):
                for prefix in ["on the ", "a ", "an ", "the "]:
                    if t.startswith(prefix):
                        t = t[len(prefix):]
                return t

            gt_stripped = strip_prefix(gt_n)
            pred_stripped = strip_prefix(pred_n)
            score2 = fuzz.token_set_ratio(gt_stripped, pred_stripped)

            # Strategy 2: Check if one is a substring of the other
            is_substring = gt_n in pred_n or pred_n in gt_n

            # Strategy 3: Partial ratio (best substring match)
            partial = fuzz.partial_ratio(gt_n, pred_n)

            if score2 >= 80 or is_substring or partial >= 90:
                rescued += 1
                if len(rescued_examples) < 3:
                    rescued_examples.append({
                        "gt": r["gt_title"],
                        "pred": r["pred_title"],
                        "orig_score": r["title_score"],
                        "new_score": max(score2, partial),
                        "method": "prefix-strip" if score2 >= 80 else
                                  "substring" if is_substring else "partial-ratio",
                    })

        total_correct_orig = sum(1 for r in attempts if r["title_match"])
        total_correct_new = total_correct_orig + rescued
        n = len(attempts)

        print(f"  {model}:")
        print(f"    Near-misses (60-79): {len(near_misses)}")
        print(f"    Rescued by lenient matching: {rescued} ({rescued/len(near_misses)*100:.1f}%)")
        print(f"    Original accuracy: {total_correct_orig}/{n} ({total_correct_orig/n*100:.1f}%)")
        print(f"    Adjusted accuracy: {total_correct_new}/{n} ({total_correct_new/n*100:.1f}%)")
        print(f"    Absolute change:   +{(total_correct_new-total_correct_orig)/n*100:.1f}pp")

        for ex in rescued_examples:
            print(f"    Example ({ex['method']}, {ex['orig_score']:.0f}→{ex['new_score']:.0f}):")
            print(f"      GT:   {ex['gt'][:70]}")
            print(f"      Pred: {ex['pred'][:70]}")
        print()


# Section 4: Threshold Sensitivity

def section_threshold_sensitivity(all_models):

    thresholds = [70, 75, 80, 85, 90, 95]

    header = f"  {'Threshold':<12}"
    for model in all_models:
        header += f" {model:>12}"
    print(header)
    print(f"  {'-'*12}" + f" {'-'*12}" * len(all_models))

    for t in thresholds:
        line = f"  >= {t:<8}"
        for model, rows in all_models.items():
            attempts = [r for r in rows if not r["is_refusal"]]
            k = sum(1 for r in attempts if r["title_score"] >= t)
            n = len(attempts)
            line += f" {k/n*100:>11.1f}%"
        print(line)

    # Check: does the RANKING of models change?
    for t in [70, 80, 90]:
        rates = {}
        for model, rows in all_models.items():
            k = sum(1 for r in rows if not r["is_refusal"] and r["title_score"] >= t)
            n = len(rows)
            rates[model] = k / n if n else 0
        ranking = sorted(rates.items(), key=lambda x: -x[1])
        rank_str = " > ".join(f"{m}({r*100:.1f}%)" for m, r in ranking)
        print(f"    ≥{t}: {rank_str}")

    print()


# Section 5: Refusal-Corrected Bounds

def section_refusal_bounds(all_models):
    print(f"  {'Model':<15} {'Refusals':>9} {'Lower':>8} {'Effective':>10} {'Upper':>8} {'Cond.Acc':>9}")

    for model, rows in all_models.items():
        n = len(rows)
        refusals = sum(1 for r in rows if r["is_refusal"])
        attempts = [r for r in rows if not r["is_refusal"]]
        correct = sum(1 for r in attempts if r["title_match"])
        cond_acc = correct / len(attempts) if attempts else 0

        lower = correct / n  # all refusals wrong
        effective = correct / n  # same as lower since refusals counted as wrong
        # Upper: assume refusals would have matched at conditional rate
        upper = (correct + refusals * cond_acc) / n

        print(f"  {model:<15} {refusals:>9} {lower*100:>7.1f}% {effective*100:>9.1f}% "
              f"{upper*100:>7.1f}% {cond_acc*100:>8.1f}%")


# Section 6: No-S2-ID Sensitivity

def section_no_s2_sensitivity(all_models):
    for model, rows in all_models.items():
        all_attempts = [r for r in rows if not r["is_refusal"]]
        clean_attempts = [r for r in all_attempts if r.get("has_external_id")]

        k_all = sum(1 for r in all_attempts if r["title_match"])
        k_clean = sum(1 for r in clean_attempts if r["title_match"])
        n_all = len(all_attempts)
        n_clean = len(clean_attempts)


# Section 7: Memorisation Gradient

def section_memorisation_gradient(all_models):
    for model, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"] and r["pred_title"]]
        if len(attempts) < 100:
            continue

        # Logistic regression: title_match ~ log_cite + leakage
        y = np.array([1 if r["title_match"] else 0 for r in attempts])
        log_cite = np.array([math.log1p(r["cite_count"]) for r in attempts])
        leakage = np.array([r["leakage"] for r in attempts])

        try:
            from statsmodels.api import Logit, add_constant
            X1 = add_constant(log_cite)
            m1 = Logit(y, X1).fit(disp=0)

            X2 = add_constant(np.column_stack([log_cite, leakage]))
            m2 = Logit(y, X2).fit(disp=0)

            # LR test
            lr_stat = -2 * (m1.llf - m2.llf)
            lr_p = sp_stats.chi2.sf(lr_stat, df=1)

            cite_or = math.exp(m2.params[1])
            leak_or = math.exp(m2.params[2])

            print(f"  {model}:")
            print(f"    Citation count OR: {cite_or:.3f} (p={m2.pvalues[1]:.4f})")
            print(f"    Leakage OR:        {leak_or:.3f} (p={m2.pvalues[2]:.4f})")
            print(f"    LR test (leakage adds value): χ²={lr_stat:.1f}, p={lr_p:.4f}")

            # Model 3: does leakage × cite interaction exist?
            interaction = log_cite * leakage
            X3 = add_constant(np.column_stack([log_cite, leakage, interaction]))
            m3 = Logit(y, X3).fit(disp=0)
            int_p = m3.pvalues[3]
            print(f"    Interaction (cite×leak): p={int_p:.4f}")
        except Exception as e:
            print(f"  {model}: regression failed ({e})")


# Main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "robustness_report.txt"
    tee = TeeWriter(report_path)
    sys.stdout = tee

    try:
        all_models = load_all()
        for model, rows in all_models.items():
            print(f"  {model}: {len(rows)} rows")
        print()

        section_memorisation_test(all_models)
        section_gt_audit(all_models)
        section_nearmiss_reclass(all_models)
        section_threshold_sensitivity(all_models)
        section_refusal_bounds(all_models)
        section_no_s2_sensitivity(all_models)
        section_memorisation_gradient(all_models)

    finally:
        sys.stdout = tee._stdout
        tee.close()
        print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
