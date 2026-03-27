"""Multi-model comparison for V3 citation-context-prediction experiment."""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from context_prediction import (
    CITE_BUCKET_ORDER,
    YEAR_BUCKET_ORDER,
    TeeWriter,
    fmt_pct,
    fmt_rate_ci,
    load_and_enrich,
    read_jsonl,
    wilson_ci,
    _is_valid_year,
    _ARXIV_BLANK,
    _is_genuine_attempt,
    _PLACEHOLDER_PATTERNS,
)

import numpy as np
from scipy import stats as sp_stats


# Helpers

def _col(text: str, width: int) -> str:
    return text[:width].ljust(width)


def _chi2_pval(counts: list[tuple[int, int]]) -> tuple[float, float, int]:
    table = np.array(counts)
    if table.shape[0] < 2 or table[:, 0].sum() == 0 or table[:, 1].sum() == 0:
        return (float("nan"), float("nan"), 0)
    chi2, p, dof, _ = sp_stats.chi2_contingency(table)
    return chi2, p, dof


def _cohens_kappa(a_right: np.ndarray, b_right: np.ndarray) -> float:
    n = len(a_right)
    if n == 0:
        return float("nan")
    both_right = int(np.sum(a_right & b_right))
    both_wrong = int(np.sum(~a_right & ~b_right))
    po = (both_right + both_wrong) / n
    p_a = int(np.sum(a_right)) / n
    p_b = int(np.sum(b_right)) / n
    pe = p_a * p_b + (1 - p_a) * (1 - p_b)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def _mcnemar(a_arr: np.ndarray, b_arr: np.ndarray) -> tuple[float, float, int, int]:
    a_only = int(np.sum(a_arr & ~b_arr))
    b_only = int(np.sum(~a_arr & b_arr))
    if a_only + b_only == 0:
        return (0.0, 1.0, 0, 0)
    chi2 = (abs(a_only - b_only) - 1) ** 2 / (a_only + b_only)
    p = 1.0 - sp_stats.chi2.cdf(chi2, df=1)
    return chi2, p, a_only, b_only


def _cochrans_q(binary_matrix: np.ndarray) -> tuple[float, float, int]:
    n, k = binary_matrix.shape
    if k < 3:
        return (float("nan"), float("nan"), 0)
    row_sums = binary_matrix.sum(axis=1)   # T_i
    col_sums = binary_matrix.sum(axis=0)   # G_j
    grand = binary_matrix.sum()
    T_sq_sum = float(np.sum(row_sums ** 2))
    G_sq_sum = float(np.sum(col_sums ** 2))
    numerator = (k - 1) * (k * G_sq_sum - grand ** 2)
    denominator = k * grand - T_sq_sum
    if denominator == 0:
        return (0.0, 1.0, k - 1)
    Q = numerator / denominator
    df = k - 1
    p = 1.0 - sp_stats.chi2.cdf(Q, df)
    return Q, p, df


# Data loading

def load_models(
    data_dir: Path,
    papers_path: Path,
    generation_paths: list[Path],
) -> dict[str, list[dict]]:
    models: dict[str, list[dict]] = {}
    for gpath in generation_paths:
        rows = load_and_enrich(data_dir, papers_path, generations_path=gpath)
        if not rows:
            print(f"  WARNING: no valid rows from {gpath}", file=sys.stderr)
            continue
        model_name = rows[0].get("gen_model", gpath.stem)
        models[model_name] = rows
    return models


# Report sections

CORE_METRICS = [
    ("title_match", "Title match (≥80)"),
    ("year_match", "Year match"),
    ("arxiv_match", "ArXiv match"),
    ("title_and_year", "Title + Year"),
    ("any_identifier_match", "Any identifier"),
]


def section_overview(models: dict[str, list[dict]]) -> None:
    print(f"\n  Models compared: {len(models)}")

    cw = max(len(m) for m in models) + 2
    # Header
    print(f"\n  {'Model':<{cw}} {'Total':>6} {'Refuse':>7} {'Refuse%':>8} "
          f"{'Valid':>6} {'Cond.Acc':>9} {'Eff.Acc':>8}")

    for name, rows in models.items():
        n = len(rows)
        ref = sum(1 for r in rows if r["is_refusal"])
        valid = n - ref
        # Conditional accuracy: title_match among non-refusals
        k_cond = sum(1 for r in rows if not r["is_refusal"] and r["title_match"])
        cond_acc = fmt_pct(k_cond, valid) if valid > 0 else "N/A"
        # Effective accuracy: title_match / total (refusals count as failures)
        k_eff = sum(1 for r in rows if r["title_match"])
        eff_acc = fmt_pct(k_eff, n)
        print(f"  {name:<{cw}} {n:>6} {ref:>7} {fmt_pct(ref, n):>8} "
              f"{valid:>6} {cond_acc:>9} {eff_acc:>8}")


def section_marker_distribution(models: dict[str, list[dict]]) -> None:

    # Marker counts are a property of the citation context (shared across models).
    # Use context_only rows from the first model (one per citation context = 810).
    first_name = list(models.keys())[0]
    ctx_rows = [r for r in models[first_name] if r["condition"] == "context_only"]
    n_ctx = len(ctx_rows)

    marker_counts = Counter(r.get("num_markers", 0) for r in ctx_rows)
    bucket_labels = [
        (0, "no marker in returned text (see note below)"),
        (1, "CLEAN — unambiguous single target"),
        (2, "model must guess which [CITATION] to resolve"),
        (3, "high ambiguity (3+ markers)"),
    ]
    for m_count, note in bucket_labels:
        if m_count < 3:
            cnt = marker_counts.get(m_count, 0)
        else:
            cnt = sum(v for k, v in marker_counts.items() if k >= 3)
        pct = fmt_pct(cnt, n_ctx) if n_ctx > 0 else "N/A"
        label = str(m_count) if m_count < 3 else "3+"
        print(f"  {label:<12} {cnt:>9} {pct:>8}  {note}")

    n_marker_present = sum(1 for r in ctx_rows if r.get("num_markers", 0) >= 1)
    n_clean = sum(1 for r in ctx_rows if r.get("num_markers", 0) == 1)
    print(f"\n  Marker-present (≥1): {n_marker_present}/{n_ctx} contexts "
          f"({100*n_marker_present/n_ctx:.1f}%)")
    print(f"  Single-marker clean: {n_clean}/{n_ctx} contexts "
          f"({100*n_clean/n_ctx:.1f}%)")

    # Title match rates across three subsets: all, marker-present, single-marker
    names = list(models.keys())
    cw = max(len(n) for n in names) + 2

    for metric_key, metric_label in [("title_match", "Title match"), ("title_and_year", "Title+Year")]:
        print(f"\n  {metric_label} rates — All vs Marker-present (≥1) vs Clean (=1):")
        print(f"\n  {'Model':<{cw}} {'All':>24}  {'≥1 marker':>24}  {'=1 marker':>24}")

        for name in names:
            model_rows = models[name]
            n_full = len(model_rows)
            k_full = sum(1 for r in model_rows if r.get(metric_key))

            mp_rows = [r for r in model_rows if r.get("num_markers", 0) >= 1]
            n_mp = len(mp_rows)
            k_mp = sum(1 for r in mp_rows if r.get(metric_key))

            clean_rows = [r for r in model_rows if r.get("num_markers", 0) == 1]
            n_cl = len(clean_rows)
            k_cl = sum(1 for r in clean_rows if r.get(metric_key))

            print(f"  {name:<{cw}} {fmt_rate_ci(k_full, n_full):>24}  "
                  f"{fmt_rate_ci(k_mp, n_mp):>24}  "
                  f"{fmt_rate_ci(k_cl, n_cl):>24}")


def section_core_metrics(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    model_metric_maps: dict[str, dict[str, dict[str, bool]]] = {}
    for name in names:
        metric_map: dict[str, dict[str, bool]] = {}
        for key, _ in CORE_METRICS:
            metric_map[key] = {r["prompt_id"]: bool(r.get(key)) for r in models[name]}
        model_metric_maps[name] = metric_map
    common_pids = set(model_metric_maps[names[0]][CORE_METRICS[0][0]].keys())
    for name in names[1:]:
        common_pids &= set(model_metric_maps[name][CORE_METRICS[0][0]].keys())
    common_pids = sorted(common_pids)
    n_common = len(common_pids)

    cw = 26
    header = f"  {'Metric':<22}"
    for name in names:
        header += f" {_col(name, cw)}"
    print(header)

    for key, label in CORE_METRICS:
        line = f"  {label:<22}"
        for name in names:
            rows = models[name]
            n = len(rows)
            k = sum(1 for r in rows if r.get(key))
            line += f" {_col(fmt_rate_ci(k, n), cw)}"
        print(line)

        # Cochran's Q on matched prompts
        if len(names) >= 2 and n_common > 0:
            matrix = np.zeros((n_common, len(names)), dtype=int)
            for col_idx, name in enumerate(names):
                mmap = model_metric_maps[name][key]
                for row_idx, pid in enumerate(common_pids):
                    matrix[row_idx, col_idx] = int(mmap.get(pid, False))

            if len(names) >= 3:
                Q, p_q, df = _cochrans_q(matrix)
                if not math.isnan(Q):
                    sig = "*" if p_q < 0.05 else ""
                    print(f"  {'':22}   Cochran's Q={Q:.2f}, df={df}, p={p_q:.4f}{sig}")
            else:
                # 2 models: McNemar
                a_arr = matrix[:, 0].astype(bool)
                b_arr = matrix[:, 1].astype(bool)
                chi2_mc, p_mc, a_only, b_only = _mcnemar(a_arr, b_arr)
                if a_only + b_only > 0:
                    sig = "*" if p_mc < 0.05 else ""
                    print(f"  {'':22}   McNemar χ²={chi2_mc:.2f}, p={p_mc:.4f}{sig}")
    print()


def section_precision_recall(models: dict[str, list[dict]]) -> None:
    names = list(models.keys())

    FIELDS = [
        # (label, gt_key, pred_key, match_key)
        ("Title", None, "pred_has_title", "title_match"),
        ("Year", "gt_has_year", "pred_has_year", "year_match"),
        ("ArXiv", "gt_has_arxiv", "pred_has_arxiv", "arxiv_match"),
    ]
    cw = max(len(n) for n in names) + 2
    mcw = max(cw, 24)
    header = f"  {'Field':<8} {'Metric':<8}"
    for name in names:
        header += f" {_col(name, mcw)}"
    print(header)

    # Collect micro-aggregates per model
    micro: dict[str, dict[str, int]] = {
        n: {"correct": 0, "attempted": 0, "scorable": 0} for n in names
    }

    for label, gt_key, pred_key, match_key in FIELDS:
        for metric_label, is_precision in [("Prec.", True), ("Recall", False)]:
            line = f"  {label:<8} {metric_label:<8}"
            for name in names:
                rows = models[name]
                if gt_key is None:
                    scorable = rows
                else:
                    scorable = [r for r in rows if r.get(gt_key)]
                attempted = [r for r in scorable if r.get(pred_key)]
                correct = [r for r in attempted if r.get(match_key)]

                n_s, n_a, n_c = len(scorable), len(attempted), len(correct)

                if is_precision:
                    line += f" {_col(fmt_rate_ci(n_c, n_a), mcw)}"
                else:
                    line += f" {_col(fmt_rate_ci(n_c, n_s), mcw)}"
            print(line)

        # Accumulate micro totals (once per field, not per metric line)
        for name in names:
            rows = models[name]
            if gt_key is None:
                scorable = rows
            else:
                scorable = [r for r in rows if r.get(gt_key)]
            attempted = [r for r in scorable if r.get(pred_key)]
            correct = [r for r in attempted if r.get(match_key)]
            micro[name]["scorable"] += len(scorable)
            micro[name]["attempted"] += len(attempted)
            micro[name]["correct"] += len(correct)

    header2 = f"  {'Model':<{cw}}"
    header2 += f" {'Micro-P [95% CI]':>{mcw}} {'Micro-R [95% CI]':>{mcw}} {'Micro-F1':>9}"
    print(header2)
    print(f"  {'-'*cw} {'-'*mcw} {'-'*mcw} {'-'*9}")

    for name in names:
        m = micro[name]
        tc, ta, ts = m["correct"], m["attempted"], m["scorable"]
        mp = tc / ta if ta else 0
        mr = tc / ts if ts else 0
        mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) else 0

        p_lo, p_hi = wilson_ci(tc, ta) if ta else (0, 0)
        r_lo, r_hi = wilson_ci(tc, ts) if ts else (0, 0)

        p_str = f"{100*mp:5.1f}% [{100*p_lo:4.1f}, {100*p_hi:5.1f}]"
        r_str = f"{100*mr:5.1f}% [{100*r_lo:4.1f}, {100*r_hi:5.1f}]"
        f1_str = f"{100*mf1:5.1f}%"

        print(f"  {name:<{cw}} {p_str:>{mcw}} {r_str:>{mcw}} {f1_str:>9}")


def section_field_detail(models: dict[str, list[dict]]) -> None:
    """Detailed year-error, author, and venue analysis across models."""

    names = list(models.keys())
    cw = max(len(n) for n in names) + 2
    mcw = max(cw, 16)

    year_stats: dict[str, dict] = {}
    for name in names:
        yr_rows = [r for r in models[name] if r["year_error"] is not None]
        if not yr_rows:
            year_stats[name] = None
            continue
        errors = [r["year_error"] for r in yr_rows]
        abs_errors = [r["year_abs_error"] for r in yr_rows]
        n = len(yr_rows)
        year_stats[name] = {
            "n": n,
            "exact": sum(1 for e in errors if e == 0),
            "pm1": sum(1 for e in errors if abs(e) == 1),
            "pm2": sum(1 for e in errors if abs(e) == 2),
            "pm3_5": sum(1 for e in errors if 3 <= abs(e) <= 5),
            "gt5": sum(1 for e in errors if abs(e) > 5),
            "mae": float(np.mean(abs_errors)),
            "median_ae": float(np.median(abs_errors)),
        }

    header = f"  {'Year Error':<16}"
    for name in names:
        header += f" {_col(name, mcw)}"
    print(header)
    print(f"  {'-'*16}" + f" {'-'*mcw}" * len(names))

    buckets = [
        ("Exact match", "exact"),
        ("±1 year", "pm1"),
        ("±2 years", "pm2"),
        ("±3-5 years", "pm3_5"),
        (">5 years", "gt5"),
    ]
    for label, key in buckets:
        line = f"  {label:<16}"
        for name in names:
            st = year_stats[name]
            if st is None:
                line += f" {_col('N/A', mcw)}"
            else:
                pct = f"{100*st[key]/st['n']:.1f}%"
                line += f" {_col(pct, mcw)}"
        print(line)

    # MAE row
    line = f"  {'MAE':<16}"
    for name in names:
        st = year_stats[name]
        if st is None:
            line += f" {_col('N/A', mcw)}"
        else:
            val = f"{st['mae']:.2f}"
            line += f" {_col(val, mcw)}"
    print(line)

    # Median AE row
    line = f"  {'Median AE':<16}"
    for name in names:
        st = year_stats[name]
        if st is None:
            line += f" {_col('N/A', mcw)}"
        else:
            val = f"{st['median_ae']:.1f}"
            line += f" {_col(val, mcw)}"
    print(line)

    # n row
    line = f"  {'n (scorable)':<16}"
    for name in names:
        st = year_stats[name]
        if st is None:
            line += f" {_col('0', mcw)}"
        else:
            line += f" {_col(str(st['n']), mcw)}"
    print(line)
    print()

    # -- Table 2: Author/Venue Attempt Rates Per Model --
    print()

    header = f"  {'Field':<10} {'Metric':<16}"
    for name in names:
        header += f" {_col(name, mcw)}"
    print(header)
    print(f"  {'-'*10} {'-'*16}" + f" {'-'*mcw}" * len(names))

    # Authors attempt rate
    line = f"  {'Authors':<10} {'Attempt rate':<16}"
    for name in names:
        rows = models[name]
        n = len(rows)
        k = sum(1 for r in rows if r["pred_has_authors"])
        line += f" {_col(fmt_pct(k, n), mcw)}"
    print(line)

    # Authors mean count (among genuine attempts)
    line = f"  {'Authors':<10} {'Mean count':<16}"
    for name in names:
        genuine = [r for r in models[name] if r["pred_has_authors"]]
        if genuine:
            mc = np.mean([r["pred_author_count"] for r in genuine])
            line += f" {_col(f'{mc:.1f}', mcw)}"
        else:
            line += f" {_col('N/A', mcw)}"
    print(line)

    # Venue attempt rate
    line = f"  {'Venue':<10} {'Attempt rate':<16}"
    for name in names:
        rows = models[name]
        n = len(rows)
        k = sum(1 for r in rows if r["pred_has_venue"])
        line += f" {_col(fmt_pct(k, n), mcw)}"
    print(line)
    print()

    # -- Table 3: Top 5 Venues Per Model --
    print()

    for name in names:
        genuine = [r for r in models[name] if r["pred_has_venue"]]
        if not genuine:
            print(f"  {name}: no genuine venue attempts")
            continue
        venue_counter: Counter = Counter()
        for r in genuine:
            norm = r["pred_venue_raw"].strip().lower()
            venue_counter[norm] += 1
        n_g = len(genuine)
        print(f"  {name} (n={n_g} genuine venues):")
        for venue, cnt in venue_counter.most_common(5):
            display = venue[:45]
            pct = f"{100*cnt/n_g:.1f}%"
            print(f"  {display:<45} {cnt:>5} {pct:>7}")

    print()


def section_score_distribution(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    cw = max(len(n) for n in names) + 2

    print(f"\n  {'Model':<{cw}} {'Mean':>6} {'Median':>7} {'Std':>6} {'Q25':>6} {'Q75':>6}")
    print(f"  {'-'*cw} {'-'*6} {'-'*7} {'-'*6} {'-'*6} {'-'*6}")

    score_arrays = {}
    for name in names:
        scores = np.array([r["title_score"] for r in models[name]])
        score_arrays[name] = scores
        print(
            f"  {name:<{cw}} {np.mean(scores):>6.1f} {np.median(scores):>7.1f} "
            f"{np.std(scores):>6.1f} {np.percentile(scores, 25):>6.1f} "
            f"{np.percentile(scores, 75):>6.1f}"
        )

    # Kruskal-Wallis H test (generalized Mann-Whitney for 2+ groups)
    if len(names) >= 2:
        arrays = [score_arrays[n] for n in names]
        stat, p = sp_stats.kruskal(*arrays)
        sig = "*" if p < 0.05 else ""
        print(f"\n  Kruskal-Wallis H = {stat:.2f}, p = {p:.4f}{sig}")
    print()


def section_per_condition(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    cw = max(len(n) for n in names) + 2

    conditions = ["context_only", "context_with_abstract"]
    for cond in conditions:
        print(f"\n  Condition: {cond}")
        print(f"  {'Model':<{cw}} {'k':>5} {'n':>6}  {'Rate [95% CI]':>24}")
        print(f"  {'-'*cw} {'-'*5} {'-'*6}  {'-'*24}")
        for name in names:
            subset = [r for r in models[name] if r["condition"] == cond]
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            print(f"  {name:<{cw}} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}")

    for name in names:
        rows = models[name]
        # Build pair lookup: key → {condition: title_match}
        by_citation: dict[str, dict[str, bool]] = defaultdict(dict)
        for r in rows:
            pair_key = f"{r['source_paper_key']}||{r['gt_title']}"
            by_citation[pair_key][r["condition"]] = r["title_match"]

        # Count discordant pairs
        c1, c2 = "context_only", "context_with_abstract"
        b = 0  # c1 match, c2 no match
        c = 0  # c1 no match, c2 match
        n_pairs = 0
        for pk, conds in by_citation.items():
            if c1 in conds and c2 in conds:
                n_pairs += 1
                v1, v2 = conds[c1], conds[c2]
                if v1 and not v2:
                    b += 1
                elif not v1 and v2:
                    c += 1

        if b + c > 0:
            chi2_mc = (abs(b - c) - 1) ** 2 / (b + c)
            p_mc = 1.0 - sp_stats.chi2.cdf(chi2_mc, df=1)
            sig = " *" if p_mc < 0.05 else ""
            print(f"    {name}: {n_pairs} pairs, b={b} c={c}, "
                  f"McNemar χ²={chi2_mc:.2f}, p={p_mc:.4f}{sig}")
        else:
           print()


def section_paired_agreement(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    # Build prompt_id → title_match maps
    model_maps: dict[str, dict[str, bool]] = {}
    for name in names:
        model_maps[name] = {r["prompt_id"]: r["title_match"] for r in models[name]}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a_map, b_map = model_maps[a_name], model_maps[b_name]
            common = sorted(set(a_map.keys()) & set(b_map.keys()))
            n = len(common)
            if n == 0:
                print(f"\n  {a_name} vs {b_name}: no common prompts\n")
                continue

            a_arr = np.array([a_map[pid] for pid in common])
            b_arr = np.array([b_map[pid] for pid in common])

            both_right = int(np.sum(a_arr & b_arr))
            both_wrong = int(np.sum(~a_arr & ~b_arr))
            a_only = int(np.sum(a_arr & ~b_arr))
            b_only = int(np.sum(~a_arr & b_arr))

            agreement = (both_right + both_wrong) / n
            kappa = _cohens_kappa(a_arr, b_arr)

            print(f"\n  {a_name} vs {b_name}  (n={n} common prompts)")
            print(f"    Agreement: {100*agreement:.1f}%  (both-right={both_right}, both-wrong={both_wrong}, a_only={a_only}, b_only={b_only})")
            print(f"    Cohen's κ = {kappa:.3f}")

            # McNemar's test on discordant pairs
            chi2_mc, p_mc, _, _ = _mcnemar(a_arr, b_arr)
            if a_only + b_only > 0:
                sig = " *" if p_mc < 0.05 else ""
                print(f"    McNemar χ²={chi2_mc:.3f}, p={p_mc:.4f}{sig}")
            else:
                print(f"    No discordant pairs")
    # -- Cochran's Q test for 3+ models --
    if len(names) >= 3:
        print(f"  Cochran's Q test (3+ matched models on title_match)")

        # Find prompts common to ALL models
        common_all = set(model_maps[names[0]].keys())
        for name in names[1:]:
            common_all &= set(model_maps[name].keys())
        common_all = sorted(common_all)
        n_common = len(common_all)

        if n_common > 0:
            # Build binary matrix: (n_prompts, k_models)
            matrix = np.zeros((n_common, len(names)), dtype=int)
            for col_idx, name in enumerate(names):
                for row_idx, pid in enumerate(common_all):
                    matrix[row_idx, col_idx] = int(model_maps[name][pid])

            Q, p_q, df = _cochrans_q(matrix)
            sig = " *" if p_q < 0.05 else ""
            print(f"\n    Common prompts: {n_common}")
            print(f"    Per-model success counts: "
                  + ", ".join(f"{name}={int(matrix[:, i].sum())}" for i, name in enumerate(names)))
            print(f"    Cochran Q={Q:.3f}, df={df}, p={p_q:.4f}{sig}")
        else:
            print(f"\n    No prompts common to all {len(names)} models.")
    print()


def section_by_citation_count(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    cw = 26

    header = f"\n  {'Bucket':<12}"
    for name in names:
        header += f" {_col(name, cw)}"
    print(header)
    print(f"  {'-'*12}" + f" {'-'*cw}" * len(names))

    for bucket in CITE_BUCKET_ORDER:
        line = f"  {bucket:<12}"
        for name in names:
            subset = [r for r in models[name] if r["citation_bucket"] == bucket]
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            line += f" {_col(fmt_rate_ci(k, n), cw)}"
        print(line)
    print()


def section_concordance_examples(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())
    model_maps: dict[str, dict[str, dict]] = {}
    for name in names:
        model_maps[name] = {r["prompt_id"]: r for r in models[name]}

    # Find common prompt_ids
    common_pids = set(model_maps[names[0]].keys())
    for name in names[1:]:
        common_pids &= set(model_maps[name].keys())
    common_pids = sorted(common_pids)

    # Categorize
    all_right: list[str] = []
    all_wrong: list[str] = []
    unique_right: dict[str, list[str]] = {n: [] for n in names}

    for pid in common_pids:
        matches = [model_maps[n][pid]["title_match"] for n in names]
        if all(matches):
            all_right.append(pid)
        elif not any(matches):
            all_wrong.append(pid)
        elif sum(matches) == 1:
            winner = names[matches.index(True)]
            unique_right[winner].append(pid)

    print(f"\n  Common prompts: {len(common_pids)}")
    print(f"  All models correct:    {len(all_right):>5}  ({fmt_pct(len(all_right), len(common_pids))})")
    print(f"  No model correct:      {len(all_wrong):>5}  ({fmt_pct(len(all_wrong), len(common_pids))})")
    for name in names:
        print(f"  Only {name} correct: {len(unique_right[name]):>5}  ({fmt_pct(len(unique_right[name]), len(common_pids))})")

    def _show_examples(label: str, pids: list[str], n_examples: int = 4) -> None:
        print(f"\n  --- {label} (showing up to {n_examples}) ---")
        for pid in pids[:n_examples]:
            # Use first model's row for GT info
            row = model_maps[names[0]][pid]
            ctx = row.get("stripped_context", "")[:200]
            print(f"\n    prompt_id: {pid}")
        for name in names:
                r = model_maps[name][pid]
                pred = r.get("pred_title", "(none)")[:60]
                score = r["title_score"]
                print(f"    {name}: score={score:.0f}  pred=\"{pred}\"")

    _show_examples("All models correct", all_right)
    _show_examples("No model correct", all_wrong)
    for name in names:
        _show_examples(f"Only {name} correct", unique_right[name])
    print()


def section_summary(models: dict[str, list[dict]]) -> None:

    names = list(models.keys())

    # Best title_match (effective rate)
    best_tm_name, best_tm_rate = "", 0.0
    best_ty_name, best_ty_rate = "", 0.0
    for name in names:
        rows = models[name]
        n = len(rows)
        tm = sum(1 for r in rows if r["title_match"]) / n if n else 0
        ty = sum(1 for r in rows if r["title_and_year"]) / n if n else 0
        if tm > best_tm_rate:
            best_tm_name, best_tm_rate = name, tm
        if ty > best_ty_rate:
            best_ty_name, best_ty_rate = name, ty

    print(f"\n  Highest title match (effective): {best_tm_name} ({100*best_tm_rate:.1f}%)")
    print(f"  Highest title+year (effective):  {best_ty_name} ({100*best_ty_rate:.1f}%)")

    # Title+year rates
    ty_rates = []
    for name in names:
        rows = models[name]
        n = len(rows)
        ty = sum(1 for r in rows if r["title_and_year"]) / n if n else 0
        ty_rates.append(100 * ty)
    print(f"\n  Title+Year identification rates: {', '.join(f'{r:.1f}%' for r in ty_rates)}")
    spread = max(ty_rates) - min(ty_rates)
    if spread < 3.0:
        print(f"  → Consistent across models (range {spread:.1f}pp)")
    else:
        print(f"  → Notable spread across models (range {spread:.1f}pp)")

    # Condition effect
    print(f"\n  Condition effect (abstract benefit):")
    for name in names:
        rows = models[name]
        co = [r for r in rows if r["condition"] == "context_only"]
        ca = [r for r in rows if r["condition"] == "context_with_abstract"]
        r_co = sum(1 for r in co if r["title_match"]) / len(co) if co else 0
        r_ca = sum(1 for r in ca if r["title_match"]) / len(ca) if ca else 0
        diff = r_ca - r_co
   
    # Fame effect direction
    print(f"\n  Fame effect (0-9 vs 10k+ title_match):")
    for name in names:
        low = [r for r in models[name] if r["citation_bucket"] == "0-9"]
        high = [r for r in models[name] if r["citation_bucket"] == "10k+"]
        r_low = sum(1 for r in low if r["title_match"]) / len(low) if low else 0
        r_high = sum(1 for r in high if r["title_match"]) / len(high) if high else 0



# Main

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-model comparison for V3 citation-context-prediction"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--generations", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results_v3_comparison"))
    args = parser.parse_args()

    if len(args.generations) < 2:
        parser.error("Need at least 2 generation files for comparison")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tee = TeeWriter(args.out_dir / "comparison_report.txt")
    old_stdout = sys.stdout
    sys.stdout = tee

    try:
        models = load_models(args.data_dir, args.papers, args.generations)
        if len(models) < 2:
            print("ERROR: Could not load at least 2 models. Exiting.", file=sys.stderr)
            sys.exit(1)

        section_overview(models)
        section_marker_distribution(models)
        section_core_metrics(models)
        section_precision_recall(models)
        section_field_detail(models)
        section_score_distribution(models)
        section_per_condition(models)
        section_paired_agreement(models)
        section_by_citation_count(models)
        section_concordance_examples(models)
        section_summary(models)

    finally:
        sys.stdout = old_stdout
        tee.close()
        print(f"Report saved to {args.out_dir / 'comparison_report.txt'}")

if __name__ == "__main__":
    main()
