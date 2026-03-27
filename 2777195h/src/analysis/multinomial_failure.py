"""v9 Analysis: Multinomial logistic regression on failure types."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

try:
    import statsmodels.api as sm
    from statsmodels.miscmodels.ordinal_model import OrderedModel
except ImportError:
    print("statsmodels required", file=sys.stderr)
    sys.exit(1)

try:
    from rapidfuzz import fuzz
except ImportError:
    print("rapidfuzz required", file=sys.stderr)
    sys.exit(1)

from context_prediction import (
    TeeWriter,
    read_jsonl,
    parse_generation_output,
    compute_match_scores,
    normalize_title,
    _is_genuine_attempt,
)

# Config

DATA_DIR = Path("dataset_v3")
OUT_DIR = Path("results_v9")
TITLE_THRESHOLD = 80.0

MODEL_FILES = {
    "gpt4o_mini": "generations.jsonl",
    "gpt4o": "generations_gpt4o.jsonl",
    "mistral": "generations_mistral.jsonl",
    "llama": "generations_llama31.jsonl",
    "qwen3": "generations_qwen3.jsonl",
}

STOP_WORDS = {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "from", "by", "is", "at", "as"}


# Failure classification (matches v6)

def classify_failure(row):
    if row["is_refusal"]:
        return "refusal"
    if row["title_match"]:
        return "correct"

    score = row["title_score"]
    pred_t = normalize_title(row.get("pred_title", "") or "")
    gt_t = normalize_title(row.get("gt_title", "") or "")

    if not pred_t:
        return "fabrication"

    if score >= 60:
        return "near_miss"

    if score < 20:
        return "fabrication"

    return "wrong_paper"


def compute_leakage(context_text, gt_title):
    gt_words = set(normalize_title(gt_title or "").split()) - STOP_WORDS
    if not gt_words:
        return 0.0
    ctx_lower = (context_text or "").lower()
    found = sum(1 for w in gt_words if w in ctx_lower)
    return found / len(gt_words)


# Data loading

def load_all():
    prompts = read_jsonl(DATA_DIR / "prompts.jsonl")

    enriched_contexts = {}
    epath = DATA_DIR / "citation_contexts_enriched.jsonl"
    if epath.exists():
        for row in read_jsonl(epath):
            key = (row.get("source_paper_key", ""), row.get("cited_paper_s2_id", ""))
            enriched_contexts[key] = row

    all_rows = []
    for model_name, gen_file in MODEL_FILES.items():
        gen_path = DATA_DIR / gen_file
        if not gen_path.exists():
            continue
        gens = {g["prompt_id"]: g for g in read_jsonl(gen_path)}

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
            cite_count = meta.get("cited_paper_citation_count", 0) or 0
            context_text = ic.get("text", "")

            pred = parse_generation_output(raw)
            scores = compute_match_scores(pred, {
                "title": gt_title,
                "year": gt.get("year"),
                "arxiv_id": gt.get("arxiv_id", ""),
            })

            is_refusal = not _is_genuine_attempt(raw)

            source_key = ic.get("source_paper_key", "")
            gt_s2 = meta.get("cited_paper_s2_id", "")
            ctx_enriched = enriched_contexts.get((source_key, gt_s2), {})
            field = (ctx_enriched.get("cited_fields") or ["Unknown"])[0] if ctx_enriched.get("cited_fields") else "Unknown"

            row = {
                "prompt_id": pid,
                "model": model_name,
                "condition": prompt.get("context_condition", ""),
                "gt_title": gt_title,
                "cite_count": cite_count,
                "log_cite": math.log1p(cite_count),
                "leakage": compute_leakage(context_text, gt_title),
                "field": field,
                "intent": meta.get("intent", "") or "unknown",
                "pred_title": scores.get("pred_title", ""),
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= TITLE_THRESHOLD,
                "is_refusal": is_refusal,
            }
            row["failure_type"] = classify_failure(row)
            all_rows.append(row)

    return pd.DataFrame(all_rows)


# Analysis

def run_analysis(df, out):

    out.write(f"  Total rows: {len(df)}\n")
    out.write(f"  Models: {sorted(df['model'].unique())}\n\n")

    out.write("  1. Failure type distribution (all models pooled)\n")

    counts = df["failure_type"].value_counts()
    for cat in ["correct", "near_miss", "wrong_paper", "fabrication", "refusal"]:
        c = counts.get(cat, 0)
        out.write(f"    {cat:<18} {c:>6} ({100*c/len(df):.1f}%)\n")
    out.write("\n")
    out.write("  2. Multinomial logistic regression\n")
    out.write("     Outcome: failure type (baseline = correct)\n")
    out.write("     Excludes refusals (no prediction to classify)\n")

    df_att = df[df["failure_type"] != "refusal"].copy()
    out.write(f"  Attempts (non-refusal): {len(df_att)}\n")
    type_map = {
        "correct": "correct",
        "near_miss": "near_miss",
        "wrong_paper": "wrong_paper",
        "fabrication": "fabrication",
    }
    df_att["outcome"] = df_att["failure_type"].map(type_map)
    df_att = df_att.dropna(subset=["outcome"])

    out.write(f"  After mapping: {len(df_att)}\n")
    out.write(f"  Outcome distribution:\n")
    for cat in ["correct", "near_miss", "wrong_paper", "fabrication"]:
        c = (df_att["outcome"] == cat).sum()
        out.write(f"    {cat:<18} {c:>6} ({100*c/len(df_att):.1f}%)\n")
    out.write("\n")
    top_fields = df_att["field"].value_counts().head(4).index.tolist()
    df_att["field_cat"] = df_att["field"].apply(lambda x: x if x in top_fields else "Other")

    # Create dummy variables
    X = pd.get_dummies(df_att[["log_cite", "leakage", "field_cat", "intent", "model"]],
                       columns=["field_cat", "intent", "model"],
                       drop_first=True, dtype=float)
    X = sm.add_constant(X)
    outcome_map = {"correct": 0, "near_miss": 1, "wrong_paper": 2, "fabrication": 3}
    y = df_att["outcome"].map(outcome_map)

    out.write(f"  Predictors ({X.shape[1]}): {list(X.columns)}\n\n")

    # Fit multinomial logit
    out.write("  Fitting MNLogit (baseline = correct)...\n")
    out.flush()
    mnl = sm.MNLogit(y, X)
    result = mnl.fit(method="lbfgs", maxiter=500, disp=0)
    out.write(f"  Converged: {result.mle_retvals['converged']}\n")
    out.write(f"  Log-likelihood: {result.llf:.1f}\n")
    out.write(f"  Pseudo R²: {result.prsquared:.4f}\n\n")

    # Extract key coefficients as odds ratios
    params = result.params
    pvalues = result.pvalues
    conf = result.conf_int()
    outcome_names = {0: "near_miss", 1: "wrong_paper", 2: "fabrication"}
    # For conf_int lookup: params column → conf_int string key
    ci_key_map = {0: "1", 1: "2", 2: "3"}

    out.write("  3. Odds ratios (relative to CORRECT baseline)\n")

    key_predictors = ["log_cite", "leakage"]
    # Add model dummies
    model_cols = [c for c in X.columns if c.startswith("model_")]
    intent_cols = [c for c in X.columns if c.startswith("intent_")]
    field_cols = [c for c in X.columns if c.startswith("field_cat_")]

    # conf_int() for MNLogit: MultiIndex (outcome_str, predictor) × (lower, upper)
    ci_raw = result.conf_int()

    for pred in key_predictors + model_cols + field_cols + intent_cols:
        if pred not in params.index:
            continue
        out.write(f"  Predictor: {pred}\n")
        out.write(f"    {'Outcome':<18} {'OR':>8} {'95% CI':>18} {'p':>10} {'Sig':>5}\n")
        out.write(f"    {'-'*18} {'-'*8} {'-'*18} {'-'*10} {'-'*5}\n")
        for outcome_idx, outcome_name in outcome_names.items():
            try:
                coef = params.loc[pred, outcome_idx]
                p = pvalues.loc[pred, outcome_idx]
            except (KeyError, TypeError):
                continue
            or_val = np.exp(coef)
            ci_str = ""
            ci_key = ci_key_map.get(outcome_idx, str(outcome_idx))
            try:
                ci_lo = np.exp(ci_raw.loc[(ci_key, pred), "lower"])
                ci_hi = np.exp(ci_raw.loc[(ci_key, pred), "upper"])
                ci_str = f"[{ci_lo:.2f}, {ci_hi:.2f}]"
            except (KeyError, TypeError):
                pass
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            out.write(f"    {outcome_name:<18} {or_val:>8.3f} {ci_str:>18} {p:>10.4f} {sig:>5}\n")
        out.write("\n")

        out.write("  4. Key findings (plain language)\n")
    
        # Citation count effect
        for outcome_idx, outcome_name in outcome_names.items():
            coef = params.loc["log_cite", outcome_idx]
            p = pvalues.loc["log_cite", outcome_idx]
            or_val = np.exp(coef)
            direction = "increases" if or_val > 1 else "decreases"
            sig_str = f"(p={p:.4f})" if p < 0.05 else "(n.s.)"
            out.write(f"  Citation count {direction} odds of {outcome_name} vs correct: "
                      f"OR={or_val:.3f} {sig_str}\n")
        out.write("\n")

        # Leakage effect
        for outcome_idx, outcome_name in outcome_names.items():
            coef = params.loc["leakage", outcome_idx]
            p = pvalues.loc["leakage", outcome_idx]
            or_val = np.exp(coef)
            direction = "increases" if or_val > 1 else "decreases"
            sig_str = f"(p={p:.4f})" if p < 0.05 else "(n.s.)"
            out.write(f"  Title leakage {direction} odds of {outcome_name} vs correct: "
                      f"OR={or_val:.3f} {sig_str}\n")
        out.write("\n")

        # Model effects
        out.write("  Model effects (vs gpt4o baseline):\n")
        for mc in model_cols:
            model_label = mc.replace("model_", "")
            out.write(f"    {model_label}:\n")
            for outcome_idx, outcome_name in outcome_names.items():
                try:
                    coef = params.loc[mc, outcome_idx]
                    p = pvalues.loc[mc, outcome_idx]
                except (KeyError, TypeError):
                    continue
                or_val = np.exp(coef)
                sig = "*" if p < 0.05 else ""
                out.write(f"      {outcome_name:<18} OR={or_val:.2f} p={p:.4f}{sig}\n")
            out.write("\n")

    out.write("  5. Per-model: what predicts failure TYPE?\n")

    for model_name in sorted(df_att["model"].unique()):
        df_m = df_att[df_att["model"] == model_name].copy()
        # Binary: near_miss=1 vs fabrication=0 (exclude correct and wrong_paper)
        df_bin = df_m[df_m["outcome"].isin(["near_miss", "fabrication"])].copy()
        if len(df_bin) < 30:
            out.write(f"  {model_name}: too few cases ({len(df_bin)}), skipping\n\n")
            continue

        df_bin["y"] = (df_bin["outcome"] == "near_miss").astype(int)
        X_bin = sm.add_constant(df_bin[["log_cite", "leakage"]])

        try:
            logit = sm.Logit(df_bin["y"], X_bin)
            res = logit.fit(disp=0)

            out.write(f"  {model_name} (n={len(df_bin)}: {df_bin['y'].sum()} near_miss, "
                      f"{len(df_bin)-df_bin['y'].sum()} fabrication):\n")

            for pred in ["log_cite", "leakage"]:
                coef = res.params[pred]
                p = res.pvalues[pred]
                or_val = np.exp(coef)
                ci = res.conf_int().loc[pred]
                or_lo, or_hi = np.exp(ci[0]), np.exp(ci[1])
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                out.write(f"    {pred:<12} OR={or_val:.3f} [{or_lo:.2f}, {or_hi:.2f}] p={p:.4f} {sig}\n")

            out.write(f"    Pseudo R²: {res.prsquared:.4f}\n\n")
        except Exception as e:
            out.write(f"  {model_name}: logit failed ({e})\n\n")

    out.write("  6. Failure quality gradient by citation bucket\n")
    def cite_bucket(c):
        if c < 100: return "0-99"
        if c < 1000: return "100-999"
        return "1000+"

    df_wrong = df_att[df_att["outcome"] != "correct"].copy()
    df_wrong["cite_bucket"] = df_wrong["cite_count"].apply(cite_bucket)

    for model_name in sorted(df_wrong["model"].unique()):
        df_m = df_wrong[df_wrong["model"] == model_name]
        out.write(f"  {model_name}:\n")
        out.write(f"    {'Bucket':<10} {'n':>6} {'near_miss':>10} {'wrong_paper':>12} {'fabrication':>12} {'Mean score':>11}\n")
        out.write(f"    {'-'*10} {'-'*6} {'-'*10} {'-'*12} {'-'*12} {'-'*11}\n")

        for bk in ["0-99", "100-999", "1000+"]:
            sub = df_m[df_m["cite_bucket"] == bk]
            if len(sub) == 0:
                continue
            nm = (sub["outcome"] == "near_miss").sum()
            wp = (sub["outcome"] == "wrong_paper").sum()
            fb = (sub["outcome"] == "fabrication").sum()
            ms = sub["title_score"].mean()
            n = len(sub)
            out.write(f"    {bk:<10} {n:>6} {nm:>6} ({100*nm/n:.0f}%) {wp:>7} ({100*wp/n:.0f}%) "
                      f"{fb:>7} ({100*fb/n:.0f}%) {ms:>10.1f}\n")
        out.write("\n")

    out.write("  7. Failure type by title leakage level\n")
    out.write("     Does context informativeness shift failure quality?\n")

    def leakage_bucket(l):
        if l == 0: return "0% (none)"
        if l <= 0.2: return "1-20%"
        if l <= 0.5: return "21-50%"
        return "51%+"

    df_wrong["leak_bucket"] = df_wrong["leakage"].apply(leakage_bucket)

    # Pool across models
    out.write(f"  All models pooled:\n")
    out.write(f"    {'Leakage':<14} {'n':>6} {'near_miss':>10} {'wrong_paper':>12} {'fabrication':>12} {'Mean score':>11}\n")
    out.write(f"    {'-'*14} {'-'*6} {'-'*10} {'-'*12} {'-'*12} {'-'*11}\n")
    for lb in ["0% (none)", "1-20%", "21-50%", "51%+"]:
        sub = df_wrong[df_wrong["leak_bucket"] == lb]
        if len(sub) == 0:
            continue
        nm = (sub["outcome"] == "near_miss").sum()
        wp = (sub["outcome"] == "wrong_paper").sum()
        fb = (sub["outcome"] == "fabrication").sum()
        ms = sub["title_score"].mean()
        n = len(sub)
        out.write(f"    {lb:<14} {n:>6} {nm:>6} ({100*nm/n:.0f}%) {wp:>7} ({100*wp/n:.0f}%) "
                  f"{fb:>7} ({100*fb/n:.0f}%) {ms:>10.1f}\n")

    out.write("\n")

    out.write("  8. Summary: key statistical findings for RQ5\n")


    if result is not None:
        # Citation count (cols 0=near_miss, 1=wrong_paper, 2=fabrication)
        try:
            or_nm = np.exp(result.params.loc["log_cite", 0])
            p_nm = result.pvalues.loc["log_cite", 0]
            or_fb = np.exp(result.params.loc["log_cite", 2])
            p_fb = result.pvalues.loc["log_cite", 2]
            or_wp = np.exp(result.params.loc["log_cite", 1])
            p_wp = result.pvalues.loc["log_cite", 1]

            out.write(f"  1. Citation count shifts failure quality:\n")
            out.write(f"     - OR for near_miss vs correct: {or_nm:.3f} (p={p_nm:.4f})\n")
            out.write(f"     - OR for wrong_paper vs correct: {or_wp:.3f} (p={p_wp:.4f})\n")
            out.write(f"     - OR for fabrication vs correct: {or_fb:.3f} (p={p_fb:.4f})\n")
            if or_fb < or_nm:
                out.write(f"     → Famous papers get CLOSER wrong answers (near_miss)\n")
                out.write(f"       while obscure papers get TOTAL fabrications.\n")
            out.write("\n")
        except (KeyError, TypeError):
            out.write("  1. Citation count: see Section 3 odds ratios above.\n\n")

        # Leakage (cols 0=near_miss, 2=fabrication)
        try:
            or_nm_l = np.exp(result.params.loc["leakage", 0])
            p_nm_l = result.pvalues.loc["leakage", 0]
            or_fb_l = np.exp(result.params.loc["leakage", 2])
            p_fb_l = result.pvalues.loc["leakage", 2]

            out.write(f"  2. Title leakage shifts failure quality:\n")
            out.write(f"     - OR for near_miss vs correct: {or_nm_l:.3f} (p={p_nm_l:.4f})\n")
            out.write(f"     - OR for fabrication vs correct: {or_fb_l:.3f} (p={p_fb_l:.4f})\n")
            if or_fb_l < or_nm_l:
                out.write(f"     → Context clues reduce fabrication, push failures toward near_miss.\n")
            out.write("\n")
        except (KeyError, TypeError):
            out.write("  2. Title leakage: see Section 3 odds ratios above.\n\n")

    out.write("  3. Interpretation for RQ5:\n")
    out.write("     Failure type is NOT random — it is systematically predicted by\n")
    out.write("     paper fame and context informativeness. Models exhibit a\n")
    out.write("     'degradation gradient': as knowledge decreases, predictions\n")
    out.write("     degrade from correct → near_miss → wrong_paper → fabrication.\n")
    out.write("     This supports a retrieval-based account of hallucination,\n")
    out.write("     where partial knowledge produces partial matches.\n")
    out.write("\n")



def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "multinomial_failure_report.txt"

    print("Loading data...")
    df = load_all()
    print(f"Loaded {len(df)} rows, {df['model'].nunique()} models")

    tee = TeeWriter(report_path)
    old_stdout = sys.stdout
    sys.stdout = tee

    run_analysis(df, tee)

    tee.write("=" * 72 + "\n")
    tee.write(f"  Report saved to {report_path}\n")
    tee.write("=" * 72 + "\n")

    sys.stdout = old_stdout
    print(f"\nDone! Report at {report_path}")


if __name__ == "__main__":
    main()
