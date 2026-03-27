"""
Generate thesis-quality figures for Chapter 4 (Results).
Outputs PDF files to chapters/figures/.
"""
from __future__ import annotations

import json
import re
import math
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from rapidfuzz import fuzz

OUT_DIR = Path("chapters/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

COLORS = {
    "GPT-4o": "#1f77b4",
    "GPT-4o-mini": "#ff7f0e",
    "Mistral": "#2ca02c",
    "Llama 3.1": "#d62728",
    "Qwen 3": "#9467bd",
}
MODEL_ORDER = ["GPT-4o", "GPT-4o-mini", "Mistral", "Llama 3.1", "Qwen 3"]


# ── Data loading ───────────────────────────────────────────────────────
DATA_DIR = Path("dataset_v3")

_CORRUPT_CTX_KEYS = {
    "2106.07486v1||SukhjiSingh",
    "2004.05150v2||Semisupervised classification with graph convolutional networks",
    "2208.00450v1||Quantum 5",
}


def load_all():
    """Load prompts + all 5 generation files, return list of dicts."""

    prompts = {}
    with (DATA_DIR / "prompts.jsonl").open() as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                prompts[p["prompt_id"]] = p

    gen_files = {
        "GPT-4o": "generations_gpt4o.jsonl",
        "GPT-4o-mini": "generations.jsonl",
        "Mistral": "generations_mistral.jsonl",
        "Llama 3.1": "generations_llama31.jsonl",
        "Qwen 3": "generations_qwen3.jsonl",
    }

    rows = []
    for model, gf in gen_files.items():
        with (DATA_DIR / gf).open() as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                pid = g.get("prompt_id", "")
                prompt = prompts.get(pid)
                if not prompt:
                    continue

                condition = prompt.get("context_condition", "")
                inp = prompt.get("input_context", {})
                gt_refs = inp.get("ground_truth_refs", [])
                if not gt_refs:
                    continue

                gt_title = gt_refs[0].get("title", "")
                source_key = inp.get("source_paper_key", "")
                ctx_key = f"{source_key}||{gt_title}"
                if ctx_key in _CORRUPT_CTX_KEYS:
                    continue

                raw = g.get("raw_output_text", "") or ""

                pred_title = ""
                for lt in raw.split("\n"):
                    if lt.strip().lower().startswith("title:"):
                        pred_title = lt.split(":", 1)[1].strip().strip('"')
                        break

                is_refusal = not pred_title.strip()

                if not is_refusal and gt_title:
                    score = fuzz.token_set_ratio(
                        pred_title.lower().strip(), gt_title.lower().strip()
                    )
                else:
                    score = 0

                cite_count = prompt.get("context_metadata", {}).get(
                    "cited_paper_citation_count", 0
                ) or 0

                if cite_count < 10: bucket = "0–9"
                elif cite_count < 100: bucket = "10–99"
                elif cite_count < 1000: bucket = "100–999"
                elif cite_count < 10000: bucket = "1k–9.9k"
                else: bucket = "10k+"

                rows.append({
                    "model": model,
                    "condition": condition,
                    "score": score,
                    "title_match": score >= 80,
                    "is_refusal": is_refusal,
                    "cite_count": cite_count,
                    "cite_bucket": bucket,
                    "prompt_id": pid,
                })

    return rows


def fig_headline_accuracy(rows):
    """Bar chart: effective accuracy per model with error bars.
    Uses verified numbers from analysis reports to avoid parsing discrepancies."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    models = MODEL_ORDER
    # Verified from rerun analysis reports (4 corrupt contexts excluded)
    conds = [30.9, 9.3, 13.8, 8.4, 9.6]   # conditional accuracy
    effs  = [12.5, 9.1, 9.0, 3.7, 9.0]    # effective accuracy

    x = np.arange(len(models))
    w = 0.35

    bars1 = ax.bar(x - w/2, conds, w, label="Conditional", color=[COLORS[m] for m in models], alpha=0.9)
    bars2 = ax.bar(x + w/2, effs, w, label="Effective", color=[COLORS[m] for m in models], alpha=0.5, hatch="//")

    ax.set_ylabel("Title Match Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 38)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "headline_accuracy.pdf")
    plt.close(fig)
    print("  ✓ headline_accuracy.pdf")


def fig_citation_count_gradient(rows):
    """Line chart: effective accuracy by citation bucket, per model."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    buckets = ["0–9", "10–99", "100–999", "1k–9.9k", "10k+"]
    x = np.arange(len(buckets))

    for m in MODEL_ORDER:
        rates = []
        for b in buckets:
            br = [r for r in rows if r["model"] == m and r["cite_bucket"] == b]
            n = len(br)
            k = sum(r["title_match"] for r in br)
            rates.append(k / n * 100 if n else 0)
        ax.plot(x, rates, "o-", label=m, color=COLORS[m], markersize=5, linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("Citation Count of Cited Paper")
    ax.set_ylabel("Effective Title Match (%)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "citation_count_gradient.pdf")
    plt.close(fig)
    print("  ✓ citation_count_gradient.pdf")


def fig_score_distribution(rows):
    """Histogram of title scores for GPT-4o and GPT-4o-mini (non-refusal), normalised."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    scores_4o = [r["score"] for r in rows if r["model"] == "GPT-4o" and not r["is_refusal"]]
    scores_mini = [r["score"] for r in rows if r["model"] == "GPT-4o-mini" and not r["is_refusal"]]

    bins = np.arange(0, 105, 5)
    ax.hist(scores_4o, bins=bins, alpha=0.7, label=f"GPT-4o (n={len(scores_4o)})",
            color=COLORS["GPT-4o"], edgecolor="white", linewidth=0.5,
            weights=np.ones(len(scores_4o)) / len(scores_4o) * 100)
    ax.hist(scores_mini, bins=bins, alpha=0.5, label=f"GPT-4o-mini (n={len(scores_mini)})",
            color=COLORS["GPT-4o-mini"], edgecolor="white", linewidth=0.5,
            weights=np.ones(len(scores_mini)) / len(scores_mini) * 100)

    ax.axvline(80, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(81, ax.get_ylim()[1] * 0.85, "threshold\n(≥80)", fontsize=8, va="top")

    ax.set_xlabel("Fuzzy Title Match Score")
    ax.set_ylabel("% of Non-Refusal Responses")
    ax.legend(loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "score_distribution.pdf")
    plt.close(fig)
    print("  ✓ score_distribution.pdf")


def fig_ensemble_overlap(rows):
    """Stacked bar: N-way overlap distribution. Uses verified report numbers."""
    fig, ax = plt.subplots(figsize=(5, 3.5))

    # Verified from rerun ensemble_report.txt (4 corrupt contexts excluded)
    categories = ["0/5", "1/5", "2/5", "3/5", "4/5", "5/5"]
    counts = [3763, 516, 260, 131, 97, 55]
    total = sum(counts)
    pcts = [c / total * 100 for c in counts]

    bar_colors = ["#d9d9d9", "#fdae6b", "#f16913", "#d94801", "#a63603", "#7f2704"]
    bars = ax.bar(categories, pcts, color=bar_colors, edgecolor="white", linewidth=0.5)

    for bar, pct, count in zip(bars, pcts, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{pct:.1f}%\n({count})", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Number of Models Correct")
    ax.set_ylabel("% of Prompts")
    ax.set_ylim(0, 90)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "ensemble_overlap.pdf")
    plt.close(fig)
    print("  ✓ ensemble_overlap.pdf")


def fig_oracle_by_fame(rows):
    """Line chart: oracle and best individual by citation bucket. Verified numbers."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    buckets = ["0–9", "10–99", "100–999", "1k–9.9k", "10k+"]

    # Verified from rerun ensemble_report.txt and comparison_report.txt (4 corrupt excluded)
    oracle_rates = [14.0, 15.0, 22.2, 36.3, 47.3]
    best_rates   = [4.8, 5.2, 14.0, 25.2, 35.8]  # GPT-4o effective

    x = np.arange(len(buckets))
    ax.plot(x, oracle_rates, "s-", label="Oracle (any model)", color="#2ca02c",
            markersize=6, linewidth=2)
    ax.plot(x, best_rates, "o--", label="Best individual (GPT-4o)", color="#1f77b4",
            markersize=5, linewidth=1.5)

    ax.fill_between(x, best_rates, oracle_rates, alpha=0.15, color="#2ca02c")

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("Citation Count of Cited Paper")
    ax.set_ylabel("Title Match Rate (%)")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "oracle_by_fame.pdf")
    plt.close(fig)
    print("  ✓ oracle_by_fame.pdf")


def fig_error_mechanisms(rows):
    """Stacked horizontal bar: near-miss mechanism distribution per model."""
    fig, ax = plt.subplots(figsize=(6, 3))

    mechs = ["Conflation", "Same-field sub.", "Author anchor", "Title paraphrase"]
    mech_colors = ["#e41a1c", "#377eb8", "#ff7f00", "#4daf4a"]

    # Pre-computed from the data extraction above
    data = {
        "GPT-4o":      [60.7, 18.4, 20.9, 0.0],
        "GPT-4o-mini": [68.8, 17.2, 13.7, 0.3],
        "Mistral":     [68.3, 17.4, 14.1, 0.2],
        "Llama 3.1":   [70.1, 15.6, 13.9, 0.3],
        "Qwen 3":      [72.2, 15.4, 12.2, 0.2],
    }

    models = list(reversed(MODEL_ORDER))
    y = np.arange(len(models))

    lefts = np.zeros(len(models))
    for i, mech in enumerate(mechs):
        vals = [data[m][i] for m in models]
        ax.barh(y, vals, left=lefts, height=0.6, label=mech,
                color=mech_colors[i], edgecolor="white", linewidth=0.5)
        lefts += vals

    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_xlabel("% of Near-Miss Predictions")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.set_xlim(0, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "error_mechanisms.pdf")
    plt.close(fig)
    print("  ✓ error_mechanisms.pdf")


def fig_rf_importance():
    """Side-by-side bar chart: RF feature importance for context_only vs with_abstract."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)

    features = ["log1p_cite_count", "log1p_ctx_tokens", "cited_year_c2018",
                "n_markers", "influential", "has_author_ref"]
    labels = ["Citation count\n(log)", "Context length\n(log)", "Year\n(centred)",
              "# markers", "Influential\nflag", "Has author\nref"]

    # GPT-4o values from rerun rf_analysis.py output (4 corrupt contexts excluded)
    imp_ctx = [0.4241, 0.1298, 0.1571, 0.0706, 0.0301, 0.0113]
    imp_abs = [0.4108, 0.1367, 0.1430, 0.0871, 0.0257, 0.0136]

    y = np.arange(len(features))

    ax1.barh(y, imp_ctx, color="#1f77b4", height=0.6, edgecolor="white")
    ax1.set_title("context_only", fontsize=10)
    ax1.set_xlabel("Feature Importance")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y, imp_abs, color="#ff7f0e", height=0.6, edgecolor="white")
    ax2.set_title("context_with_abstract", fontsize=10)
    ax2.set_xlabel("Feature Importance")
    ax2.invert_yaxis()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Random Forest Feature Importance (GPT-4o)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rf_importance.pdf")
    plt.close(fig)
    print("  ✓ rf_importance.pdf")


def fig_kappa_heatmap():
    """Heatmap of pairwise Cohen's kappa on title match."""
    fig, ax = plt.subplots(figsize=(5, 4))

    models = ["GPT-4o", "GPT-4o-mini", "Mistral", "Llama 3.1", "Qwen 3"]
    # Verified from rerun ensemble_report.txt (4 corrupt contexts excluded)
    kappa = np.array([
        [1.000, 0.337, 0.415, 0.228, 0.363],
        [0.337, 1.000, 0.444, 0.337, 0.517],
        [0.415, 0.444, 1.000, 0.271, 0.433],
        [0.228, 0.337, 0.271, 1.000, 0.333],
        [0.363, 0.517, 0.433, 0.333, 1.000],
    ])

    im = ax.imshow(kappa, cmap="YlOrRd", vmin=0.2, vmax=0.55)
    ax.set_xticks(range(len(models)))
    ax.set_yticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(models, fontsize=9)

    # Annotate cells
    for i in range(len(models)):
        for j in range(len(models)):
            if i != j:
                ax.text(j, i, f"{kappa[i,j]:.2f}", ha="center", va="center",
                        fontsize=9, color="white" if kappa[i,j] > 0.42 else "black")

    fig.colorbar(im, ax=ax, label="Cohen's κ", shrink=0.8)
    ax.set_title("Pairwise Agreement on Title Match", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kappa_heatmap.pdf")
    plt.close(fig)
    print("  ✓ kappa_heatmap.pdf")


def fig_refusal_by_fame():
    """Line chart: refusal rate by citation bucket for GPT-4o, Llama, Mistral."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    buckets = ["0–9", "10–99", "100–999", "1k–9.9k", "10k+"]
    x = np.arange(len(buckets))

    # Verified from rerun data (4 corrupt contexts excluded)
    data = {
        "GPT-4o":      [71.0, 69.1, 56.2, 43.3, 32.3],
        "Mistral":     [37.6, 34.6, 33.4, 34.0, 33.2],
        "Llama 3.1":   [61.6, 61.7, 54.2, 55.0, 43.4],
        "GPT-4o-mini": [0.6, 1.7, 1.4, 0.9, 1.3],
        "Qwen 3":      [5.5, 5.4, 6.4, 5.3, 5.8],
    }

    # Only show the 3 high-refusal models — the others are flat near 0
    for m in ["GPT-4o", "Llama 3.1", "Mistral"]:
        ax.plot(x, data[m], "o-", label=m, color=COLORS[m], markersize=5, linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("Citation Count of Cited Paper")
    ax.set_ylabel("Refusal Rate (%)")
    ax.legend(loc="upper right")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "refusal_by_fame.pdf")
    plt.close(fig)
    print("  ✓ refusal_by_fame.pdf")


def fig_mechanism_by_fame():
    """Stacked area: how error mechanism distribution shifts with citation count."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    buckets = ["0–9", "10–99", "100–999", "1k–9.9k", "10k+"]
    x = np.arange(len(buckets))

    # Verified from deep_analysis_report.txt — pooled 4 models
    conflation    = [74, 69, 68, 62, 55]
    same_field    = [16, 18, 19, 27, 37]
    author_anchor = [ 7, 11, 11, 10,  7]
    title_para    = [ 2,  2,  2,  1,  1]

    mech_labels = ["Conflation", "Same-field sub.", "Author anchor", "Title paraphrase"]
    mech_colors = ["#e41a1c", "#377eb8", "#ff7f00", "#4daf4a"]

    ax.stackplot(x, conflation, same_field, author_anchor, title_para,
                 labels=mech_labels, colors=mech_colors, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("Citation Count of Cited Paper")
    ax.set_ylabel("% of Near-Miss Errors")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "mechanism_by_fame.pdf")
    plt.close(fig)
    print("  ✓ mechanism_by_fame.pdf")


def fig_enriched_field_year():
    """Grouped bar: field effect and year effect (citation-count controlled ORs)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))

    # ── Field effect (OR vs CS, citation-count controlled) ──
    models = ["GPT-4o", "GPT-4o-mini", "Mistral", "Llama 3.1", "Qwen 3"]
    math_or = [2.459, 2.079, 1.509, 1.601, 1.529]
    phys_or = [0.938, 1.079, 0.594, 0.569, 0.838]

    x = np.arange(len(models))
    w = 0.32
    ax1.bar(x - w/2, math_or, w, label="Math vs CS", color="#e41a1c", alpha=0.8)
    ax1.bar(x + w/2, phys_or, w, label="Physics vs CS", color="#377eb8", alpha=0.8)
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("Odds Ratio (vs Computer Science)")
    ax1.set_title("Field Effect", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ── Year effect (OR vs 2000-09 baseline, citation-count controlled) ──
    eras = ["pre-2000", "2010–14", "2015–19", "2020+"]
    # GPT-4o values (strongest signal)
    era_or_4o   = [0.596, 0.886, 0.813, 0.473]
    # GPT-4o-mini
    era_or_mini = [1.444, 0.832, 0.986, 0.555]

    x2 = np.arange(len(eras))
    ax2.bar(x2 - w/2, era_or_4o, w, label="GPT-4o", color=COLORS["GPT-4o"], alpha=0.8)
    ax2.bar(x2 + w/2, era_or_mini, w, label="GPT-4o-mini", color=COLORS["GPT-4o-mini"], alpha=0.8)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(eras, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Odds Ratio (vs 2000–09)")
    ax2.set_title("Year Effect", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Citation-Count Controlled Effects", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "enriched_field_year.pdf")
    plt.close(fig)
    print("  ✓ enriched_field_year.pdf")


def main():
    print("Loading data...")
    rows = load_all()
    print(f"Loaded {len(rows)} rows across {len(set(r['model'] for r in rows))} models")
    print()

    print("Generating figures...")
    fig_headline_accuracy(rows)
    fig_citation_count_gradient(rows)
    fig_score_distribution(rows)
    fig_ensemble_overlap(rows)
    fig_oracle_by_fame(rows)
    fig_error_mechanisms(rows)
    fig_rf_importance()
    fig_kappa_heatmap()
    fig_refusal_by_fame()
    fig_mechanism_by_fame()
    fig_enriched_field_year()
    print(f"\nAll figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
