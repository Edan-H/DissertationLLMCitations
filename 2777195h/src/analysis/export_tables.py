"""
Export dissertation-ready LaTeX tables and CSV data for figures.
"""
from __future__ import annotations
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz

from context_prediction import (
    read_jsonl, parse_generation_output, compute_match_scores,
    normalize_title, _is_genuine_attempt, wilson_ci,
)

DATA_DIR = Path("dataset_v3")
OUT_LATEX = Path("latex_tables")
OUT_CSV = Path("latex_tables/csv")

MODEL_FILES = {
    "GPT-4o-mini": "generations.jsonl",
    "GPT-4o": "generations_gpt4o.jsonl",
    "Mistral Small": "generations_mistral.jsonl",
    "Llama 3.1 8B": "generations_llama31.jsonl",
    "Qwen 3": "generations_qwen3.jsonl",
}

STOPWORDS = {"the","a","an","of","in","for","and","on","to","with","from","by","is","are","at","this","that","we","our","their"}


def load_all():
    prompts = read_jsonl(DATA_DIR / "prompts.jsonl")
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
            pred = parse_generation_output(raw)
            scores = compute_match_scores(pred, gt)
            is_refusal = not _is_genuine_attempt(raw)
            cite_count = meta.get("cited_paper_citation_count", 0) or 0
            gt_title = gt.get("title", "")
            context_text = ic.get("text", "")
            ctx_words = set(normalize_title(context_text).split()) - STOPWORDS
            gt_words = set(normalize_title(gt_title).split()) - STOPWORDS
            leakage = len(ctx_words & gt_words) / len(gt_words) if gt_words else 0

            rows.append({
                "prompt_id": pid,
                "condition": prompt.get("context_condition", ""),
                "gt_title": gt_title,
                "gt_year": gt.get("year"),
                "cite_count": cite_count,
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= 80.0,
                "year_match": scores.get("year_match", False),
                "is_refusal": is_refusal,
                "leakage": leakage,
            })
        all_models[model_name] = rows
    return all_models


def write_latex(path, content):
    path.write_text(content, encoding="utf-8")
    print(f"  wrote {path}")


def write_csv_file(path, header, data_rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data_rows)
    print(f"  wrote {path}")

def table_model_overview(all_models):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Per-model citation identification performance (n=4{,}830 prompts each).}",
        r"\label{tab:model-overview}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Refusals & Cond.\ Acc & Eff.\ Acc & Year Match & Unique \\",
        r"\midrule",
    ]

    csv_rows = []

    for model, rows in all_models.items():
        n = len(rows)
        ref = sum(1 for r in rows if r["is_refusal"])
        attempts = [r for r in rows if not r["is_refusal"]]
        correct = sum(1 for r in attempts if r["title_match"])
        year_ok = sum(1 for r in attempts if r["year_match"] is True)
        cond_acc = correct / len(attempts) * 100 if attempts else 0
        eff_acc = correct / n * 100
        year_rate = year_ok / len(attempts) * 100 if attempts else 0

        # Unique: need all models
        # We'll compute this after
        lines.append(
            f"  {model} & {ref/n*100:.1f}\\% & {cond_acc:.1f}\\% & "
            f"{eff_acc:.1f}\\% & {year_rate:.1f}\\% & -- \\\\"
        )
        csv_rows.append([model, f"{ref/n*100:.1f}", f"{cond_acc:.1f}", f"{eff_acc:.1f}", f"{year_rate:.1f}"])

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_latex(OUT_LATEX / "tab_model_overview.tex", "\n".join(lines))
    write_csv_file(OUT_CSV / "model_overview.csv",
                   ["model", "refusal_pct", "cond_acc", "eff_acc", "year_match_pct"],
                   csv_rows)

def table_ensemble(all_models):
    model_names = list(all_models.keys())
    prompt_results = defaultdict(dict)
    for model, rows in all_models.items():
        for r in rows:
            prompt_results[r["prompt_id"]][model] = r["title_match"]

    total = 0
    oracle = 0
    vote3 = 0
    all_correct = 0
    unique_counts = Counter()

    for pid, results in prompt_results.items():
        if len(results) < len(model_names):
            continue
        total += 1
        n_correct = sum(1 for m in model_names if results.get(m, False))
        if n_correct > 0:
            oracle += 1
        if n_correct >= 3:
            vote3 += 1
        if n_correct == len(model_names):
            all_correct += 1
        if n_correct == 1:
            for m in model_names:
                if results.get(m, False):
                    unique_counts[m] += 1

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Five-model ensemble analysis (n=%d common prompts).}" % total,
        r"\label{tab:ensemble}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Metric & Value \\",
        r"\midrule",
        f"Oracle (any model correct) & {oracle}/{total} = {oracle/total*100:.1f}\\% \\\\",
        f"Majority vote ($\\geq$3/5) & {vote3}/{total} = {vote3/total*100:.1f}\\% \\\\",
        f"All 5 correct & {all_correct}/{total} = {all_correct/total*100:.1f}\\% \\\\",
        f"None correct & {total-oracle}/{total} = {(total-oracle)/total*100:.1f}\\% \\\\",
        f"Complementarity ratio & {oracle/all_correct:.1f} \\\\" if all_correct else "",
        r"\midrule",
        r"\multicolumn{2}{l}{\textit{Unique contributions (only this model correct)}} \\",
    ]
    for m in model_names:
        lines.append(f"\\quad {m} & {unique_counts.get(m,0)} ({unique_counts.get(m,0)/total*100:.1f}\\%) \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_latex(OUT_LATEX / "tab_ensemble.tex", "\n".join(lines))

def classify_failure(r):
    if r["is_refusal"]:
        return "Refusal"
    if r["title_match"]:
        return "Correct"
    score = r["title_score"]
    if score >= 60:
        return "Near miss"
    if score < 20:
        return "Fabrication"
    return "Wrong paper"


def table_failure_taxonomy(all_models):
    cats = ["Correct", "Near miss", "Wrong paper", "Fabrication", "Refusal"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Failure taxonomy across models (\% of 4{,}830 prompts).}",
        r"\label{tab:failure-taxonomy}",
        r"\begin{tabular}{l" + "r" * len(all_models) + "}",
        r"\toprule",
        "Category & " + " & ".join(all_models.keys()) + r" \\",
        r"\midrule",
    ]

    csv_rows = []
    for cat in cats:
        vals = []
        csv_row = [cat]
        for model, rows in all_models.items():
            counts = Counter(classify_failure(r) for r in rows)
            pct = counts.get(cat, 0) / len(rows) * 100
            vals.append(f"{pct:.1f}\\%")
            csv_row.append(f"{pct:.1f}")
        lines.append(f"  {cat} & " + " & ".join(vals) + r" \\")
        csv_rows.append(csv_row)

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_latex(OUT_LATEX / "tab_failure_taxonomy.tex", "\n".join(lines))
    write_csv_file(OUT_CSV / "failure_taxonomy.csv",
                   ["category"] + list(all_models.keys()), csv_rows)

def table_gee_summary():
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{GEE citation count (fame) effect across models. OR = odds ratio per unit increase in $\log(\text{citations})$.}",
        r"\label{tab:gee-fame}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Model & OR & $p$ \\",
        r"\midrule",
        r"GPT-4o & 1.358 & $<$0.0001 \\",
        r"Qwen 3 & 1.298 & $<$0.0001 \\",
        r"Llama 3.1 8B & 1.290 & 0.0058 \\",
        r"Mistral Small & 1.279 & $<$0.0001 \\",
        r"GPT-4o-mini & 1.223 & 0.0021 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_latex(OUT_LATEX / "tab_gee_fame.tex", "\n".join(lines))

def table_memorisation(all_models):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Title match rate by title-word leakage in context (GPT-4o-mini). Controls for the memorisation critique.}",
        r"\label{tab:memorisation}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Leakage & $n$ & Match rate & Med.\ cites \\",
        r"\midrule",
    ]

    rows = all_models.get("GPT-4o-mini", [])
    attempts = [r for r in rows if not r["is_refusal"]]
    bins = [("0\\% (none)", 0, 0), ("1--20\\%", 0.001, 0.2),
            ("21--50\\%", 0.201, 0.5), ("51\\%+", 0.501, 1.0)]

    csv_rows = []
    for label, lo, hi in bins:
        grp = [r for r in attempts if lo <= r["leakage"] <= hi]
        if not grp:
            continue
        k = sum(1 for r in grp if r["title_match"])
        n = len(grp)
        mc = int(np.median([r["cite_count"] for r in grp]))
        lines.append(f"  {label} & {n:,} & {k/n*100:.1f}\\% & {mc:,} \\\\")
        csv_rows.append([label.replace("\\",""), n, f"{k/n*100:.1f}", mc])

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_latex(OUT_LATEX / "tab_memorisation.tex", "\n".join(lines))
    write_csv_file(OUT_CSV / "memorisation_leakage.csv",
                   ["leakage_bin", "n", "match_rate_pct", "median_cites"], csv_rows)

def csv_fame_curve(all_models):
    buckets = [
        ("0-9", 0, 9),
        ("10-99", 10, 99),
        ("100-999", 100, 999),
        ("1k-9.9k", 1000, 9999),
        ("10k+", 10000, 1e9),
    ]

    csv_rows = []
    model_names = list(all_models.keys())

    # Also compute oracle
    prompt_results = defaultdict(lambda: {"cite_count": 0, "models": {}})
    for model, rows in all_models.items():
        for r in rows:
            prompt_results[r["prompt_id"]]["cite_count"] = r["cite_count"]
            prompt_results[r["prompt_id"]]["models"][model] = r["title_match"]

    for label, lo, hi in buckets:
        row = [label]
        # Per-model effective accuracy
        for model, rows in all_models.items():
            bucket_rows = [r for r in rows if lo <= r["cite_count"] <= hi]
            k = sum(1 for r in bucket_rows if r["title_match"])
            n = len(bucket_rows)
            row.append(f"{k/n*100:.1f}" if n else "")

        # Oracle
        bucket_prompts = {pid: p for pid, p in prompt_results.items()
                         if lo <= p["cite_count"] <= hi and len(p["models"]) == len(model_names)}
        oracle_k = sum(1 for p in bucket_prompts.values() if any(p["models"].values()))
        oracle_n = len(bucket_prompts)
        row.append(f"{oracle_k/oracle_n*100:.1f}" if oracle_n else "")
        row.append(str(oracle_n))

        csv_rows.append(row)

    write_csv_file(OUT_CSV / "fame_curve.csv",
                   ["cite_bucket"] + model_names + ["oracle", "n"],
                   csv_rows)

def csv_recency_curve(all_models):
    model_names = list(all_models.keys())
    prompt_results = defaultdict(lambda: {"year": None, "models": {}})
    for model, rows in all_models.items():
        for r in rows:
            prompt_results[r["prompt_id"]]["year"] = r["gt_year"]
            prompt_results[r["prompt_id"]]["models"][model] = r["title_match"]

    years = sorted(set(p["year"] for p in prompt_results.values() if p["year"] and 2005 <= p["year"] <= 2024))

    csv_rows = []
    for year in years:
        year_prompts = {pid: p for pid, p in prompt_results.items()
                       if p["year"] == year and len(p["models"]) == len(model_names)}
        if not year_prompts:
            continue
        row = [str(year)]
        for model in model_names:
            k = sum(1 for p in year_prompts.values() if p["models"].get(model, False))
            n = len(year_prompts)
            row.append(f"{k/n*100:.1f}" if n else "")
        # Oracle
        oracle_k = sum(1 for p in year_prompts.values() if any(p["models"].values()))
        row.append(f"{oracle_k/len(year_prompts)*100:.1f}")
        row.append(str(len(year_prompts)))
        csv_rows.append(row)

    write_csv_file(OUT_CSV / "recency_curve.csv",
                   ["year"] + model_names + ["oracle", "n"],
                   csv_rows)

def csv_score_distribution(all_models):
    bins = list(range(0, 101, 5))
    model_names = list(all_models.keys())

    csv_rows = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        row = [f"{lo}-{hi-1}"]
        for model, rows in all_models.items():
            attempts = [r for r in rows if not r["is_refusal"]]
            count = sum(1 for r in attempts if lo <= r["title_score"] < hi)
            row.append(str(count))
        csv_rows.append(row)
    row = ["100"]
    for model, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"]]
        count = sum(1 for r in attempts if r["title_score"] == 100)
        row.append(str(count))
    csv_rows.append(row)

    write_csv_file(OUT_CSV / "score_distribution.csv",
                   ["score_bin"] + model_names, csv_rows)


def csv_threshold_sensitivity(all_models):
    thresholds = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
    model_names = list(all_models.keys())

    csv_rows = []
    for t in thresholds:
        row = [str(t)]
        for model, rows in all_models.items():
            attempts = [r for r in rows if not r["is_refusal"]]
            k = sum(1 for r in attempts if r["title_score"] >= t)
            n = len(attempts)
            row.append(f"{k/n*100:.1f}" if n else "")
        csv_rows.append(row)

    write_csv_file(OUT_CSV / "threshold_sensitivity.csv",
                   ["threshold"] + model_names, csv_rows)


def table_kappa(all_models):
    model_names = list(all_models.keys())
    prompt_results = defaultdict(dict)
    for model, rows in all_models.items():
        for r in rows:
            prompt_results[r["prompt_id"]][model] = r["title_match"]

    # Compute pairwise kappa
    from sklearn.metrics import cohen_kappa_score
    kappas = {}
    for i, m1 in enumerate(model_names):
        for m2 in model_names[i+1:]:
            y1, y2 = [], []
            for pid, results in prompt_results.items():
                if m1 in results and m2 in results:
                    y1.append(int(results[m1]))
                    y2.append(int(results[m2]))
            kappas[(m1, m2)] = cohen_kappa_score(y1, y2)

    # LaTeX matrix
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pairwise Cohen's $\kappa$ (title match agreement).}",
        r"\label{tab:kappa}",
        r"\begin{tabular}{l" + "r" * len(model_names) + "}",
        r"\toprule",
        " & " + " & ".join(m.replace(" ", "~") for m in model_names) + r" \\",
        r"\midrule",
    ]

    for i, m1 in enumerate(model_names):
        vals = []
        for j, m2 in enumerate(model_names):
            if i == j:
                vals.append("--")
            elif (m1, m2) in kappas:
                vals.append(f"{kappas[(m1,m2)]:.3f}")
            else:
                vals.append(f"{kappas[(m2,m1)]:.3f}")
        lines.append(f"  {m1.replace(' ','~')} & " + " & ".join(vals) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_latex(OUT_LATEX / "tab_kappa.tex", "\n".join(lines))


def main():
    OUT_LATEX.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    all_models = load_all()
    table_model_overview(all_models)
    table_ensemble(all_models)
    table_failure_taxonomy(all_models)
    table_gee_summary()
    table_memorisation(all_models)
    table_kappa(all_models)
    csv_fame_curve(all_models)
    csv_recency_curve(all_models)
    csv_score_distribution(all_models)
    csv_threshold_sensitivity(all_models)


if __name__ == "__main__":
    main()
