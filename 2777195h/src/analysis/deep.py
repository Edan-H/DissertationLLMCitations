"""Deep analysis for V3 citation-context-prediction experiment."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from context_prediction import (
    CITE_BUCKET_ORDER,
    TeeWriter,
    fmt_pct,
    fmt_rate_ci,
    normalize_title,
    wilson_ci,
)
from compare_models_v3 import load_models
from ensemble_analysis import _build_pid_maps

# -- Mechanism labels ------------------------------------------------------

MECHANISM_ORDER = [
    "partial_recall",
    "title_paraphrase",
    "author_anchor",
    "conflation",
    "same_field_substitution",
]

MECHANISM_LABELS = {
    "partial_recall": "Partial recall",
    "title_paraphrase": "Title paraphrase",
    "author_anchor": "Author anchor",
    "conflation": "Conflation",
    "same_field_substitution": "Same-field substitution",
}

# Regex for author surname patterns in citation contexts
_AUTHOR_RE = re.compile(
    r"([A-Z][a-z]{2,})\s+et\s+al\."           # "Smith et al."
    r"|([A-Z][a-z]{2,})\s+and\s+[A-Z][a-z]+"   # "Smith and Jones"
    r"|([A-Z][a-z]{2,}),?\s*\(\d{4}\)"          # "Smith (2020)" or "Smith, (2020)"
    r"|([A-Z][a-z]{2,}),?\s+\d{4}"              # "Smith 2020" or "Smith, 2020"
    r"|\[([A-Z][a-z]{2,})[,\s]+\d{4}\]"         # "[Smith, 2020]" or "[Smith 2020]"
)


def _extract_author_surnames(text: str) -> set[str]:
    """Extract plausible author surnames from a citation context."""
    surnames: set[str] = set()
    for m in _AUTHOR_RE.finditer(text):
        for g in m.groups():
            if g:
                surnames.add(g.lower())
    return surnames


def _jaccard_tokens(a: str, b: str) -> float:
    """Word-level Jaccard similarity between two strings."""
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _classify_near_miss_mechanism(row: dict) -> str:
    """Classify a near-miss (50 <= title_score < 80) into a failure mechanism.

    Priority order ensures mutual exclusivity:
      1. partial_recall — pred is substring of GT or vice versa
      2. title_paraphrase — high word overlap (Jaccard > 0.40)
      3. author_anchor — context author surname in pred_authors
      4. conflation — shares some GT tokens but also many non-GT tokens
      5. same_field_substitution — fallback
    """
    pred_norm = normalize_title(row.get("pred_title", ""))
    gt_norm = normalize_title(row.get("gt_title", ""))

    pred_tokens = set(pred_norm.split())
    gt_tokens = set(gt_norm.split())

    # 1. Partial recall: substring relationship
    if pred_norm and gt_norm:
        if pred_norm in gt_norm or gt_norm in pred_norm:
            shorter = min(len(pred_tokens), len(gt_tokens))
            overlap = len(pred_tokens & gt_tokens)
            if shorter > 0 and overlap / shorter >= 0.50:
                return "partial_recall"

    # 2. Title paraphrase: high Jaccard word overlap
    jaccard = _jaccard_tokens(pred_norm, gt_norm)
    if jaccard > 0.40:
        return "title_paraphrase"

    # 3. Author anchor: author from context appears in predicted authors
    context = row.get("stripped_context", "")
    ctx_surnames = _extract_author_surnames(context)
    pred_authors = (row.get("pred_authors_raw") or "").lower()
    if ctx_surnames and pred_authors:
        if any(s in pred_authors for s in ctx_surnames):
            return "author_anchor"

    # 4. Conflation: shares >=2 GT tokens AND >=2 non-GT tokens
    shared = pred_tokens & gt_tokens
    non_gt = pred_tokens - gt_tokens
    # Filter out very short tokens (stopwords)
    shared_sig = {t for t in shared if len(t) >= 3}
    non_gt_sig = {t for t in non_gt if len(t) >= 3}
    if len(shared_sig) >= 2 and len(non_gt_sig) >= 2:
        return "conflation"

    # 5. Fallback
    return "same_field_substitution"



def section_near_miss_deep_dive(models: dict[str, list[dict]]) -> None:
    """Categorize near-miss errors (title_score 50-79) by failure mechanism."""

    print("  A. NEAR-MISS MECHANISM DEEP DIVE (title_score 50–79)")

    # Collect near-miss rows per model with mechanism labels
    all_nm: list[dict] = []  # all near-miss rows (across models)
    per_model_nm: dict[str, list[dict]] = {}

    for name, rows in models.items():
        nm_rows = []
        for r in rows:
            if 50 <= r["title_score"] < 80 and not r["is_refusal"]:
                r2 = dict(r)
                r2["_model"] = name
                r2["_mechanism"] = _classify_near_miss_mechanism(r)
                r2["_jaccard"] = _jaccard_tokens(
                    normalize_title(r.get("pred_title", "")),
                    normalize_title(r.get("gt_title", "")),
                )
                nm_rows.append(r2)
        per_model_nm[name] = nm_rows
        all_nm.extend(nm_rows)

    # -- A.1 Mechanism counts per model --
    print("  A.1  Mechanism counts per model")

    names = list(models.keys())
    col_w = max(len(n) for n in names)
    col_w = max(col_w, 10)

    header = f"  {'Mechanism':<28}"
    for n in names:
        header += f"  {n:>{col_w}}"
    print(header)
    print(f"  {'-'*28}" + f"  {'-'*col_w}" * len(names))

    for mech in MECHANISM_ORDER:
        row_str = f"  {MECHANISM_LABELS[mech]:<28}"
        for n in names:
            c = sum(1 for r in per_model_nm[n] if r["_mechanism"] == mech)
            t = len(per_model_nm[n])
            pct = f"{100*c/t:.1f}%" if t > 0 else "—"
            row_str += f"  {f'{c} ({pct})':>{col_w}}"
        print(row_str)

    total_str = f"  {'Total near-miss':<28}"
    for n in names:
        total_str += f"  {len(per_model_nm[n]):>{col_w}}"
    print(f"  {'-'*28}" + f"  {'-'*col_w}" * len(names))
    print(total_str)

    total_rows_str = f"  {'Total rows':<28}"
    for n in names:
        total_rows_str += f"  {len(models[n]):>{col_w}}"
    print(total_rows_str)

    nm_rate_str = f"  {'Near-miss rate':<28}"
    for n in names:
        t = len(models[n])
        k = len(per_model_nm[n])
        nm_rate_str += f"  {fmt_pct(k, t):>{col_w}}"
    print(nm_rate_str)

    # -- A.2 Pooled distribution + cross-tabs --
    print("  A.2  Pooled mechanism distribution and cross-tabs")

    total_nm = len(all_nm)
    print(f"\n  Total near-miss rows (all models pooled): {total_nm}")

    mech_counts = Counter(r["_mechanism"] for r in all_nm)
    print(f"\n  {'Mechanism':<28} {'Count':>7} {'%':>8}")
    print(f"  {'-'*28} {'-'*7} {'-'*8}")
    for mech in MECHANISM_ORDER:
        c = mech_counts[mech]
        print(f"  {MECHANISM_LABELS[mech]:<28} {c:>7} {100*c/total_nm:>7.1f}%")

    # Cross-tab: mechanism x citation_bucket
    print(f"\n  Mechanism × citation bucket (% within bucket):\n")
    buckets_in_data = [b for b in CITE_BUCKET_ORDER if any(r["citation_bucket"] == b for r in all_nm)]
    header = f"  {'Mechanism':<28}"
    for b in buckets_in_data:
        header += f"  {b:>10}"
    print(header)
    print(f"  {'-'*28}" + f"  {'-'*10}" * len(buckets_in_data))

    for mech in MECHANISM_ORDER:
        row_str = f"  {MECHANISM_LABELS[mech]:<28}"
        for b in buckets_in_data:
            bucket_rows = [r for r in all_nm if r["citation_bucket"] == b]
            c = sum(1 for r in bucket_rows if r["_mechanism"] == mech)
            t = len(bucket_rows)
            pct = f"{100*c/t:.0f}%" if t > 0 else "—"
            row_str += f"  {pct:>10}"
        print(row_str)

    bucket_n_str = f"  {'n':<28}"
    for b in buckets_in_data:
        n_b = sum(1 for r in all_nm if r["citation_bucket"] == b)
        bucket_n_str += f"  {n_b:>10}"
    print(bucket_n_str)

    # Cross-tab: mechanism x intent
    print(f"\n  Mechanism × intent (% within intent):\n")
    intents_in_data = sorted({r["intent"] for r in all_nm})
    header = f"  {'Mechanism':<28}"
    for intent in intents_in_data:
        header += f"  {intent:>14}"
    print(header)
    print(f"  {'-'*28}" + f"  {'-'*14}" * len(intents_in_data))

    for mech in MECHANISM_ORDER:
        row_str = f"  {MECHANISM_LABELS[mech]:<28}"
        for intent in intents_in_data:
            intent_rows = [r for r in all_nm if r["intent"] == intent]
            c = sum(1 for r in intent_rows if r["_mechanism"] == mech)
            t = len(intent_rows)
            pct = f"{100*c/t:.0f}%" if t > 0 else "—"
            row_str += f"  {pct:>14}"
        print(row_str)

    intent_n_str = f"  {'n':<28}"
    for intent in intents_in_data:
        n_i = sum(1 for r in all_nm if r["intent"] == intent)
        intent_n_str += f"  {n_i:>14}"
    print(intent_n_str)

    # -- A.3 Examples per mechanism --
    print("  A.3  Examples per mechanism (3 per type, highest score first)")

    for mech in MECHANISM_ORDER:
        mech_rows = sorted(
            [r for r in all_nm if r["_mechanism"] == mech],
            key=lambda r: -r["title_score"],
        )
        print(f"\n  --- {MECHANISM_LABELS[mech]} (n={len(mech_rows)}) ---")
        for r in mech_rows[:3]:
            ctx_short = (r.get("stripped_context") or "")[:120]
            print(f"    [{r['prompt_id']}] score={r['title_score']:.0f}  "
                  f"model={r['_model']}  cites={r['citation_count']}  "
                  f"intent={r['intent']}")
            print(f"      GT:   {(r.get('gt_title') or '')[:80]}")
            print(f"      Pred: {(r.get('pred_title') or '')[:80]}")
            print(f"      Ctx:  {ctx_short}")
            print(f"      Jaccard={r['_jaccard']:.2f}")

    # -- A.4 Named-entity signal --
    print("  A.4  Named-entity signal analysis")

    # Top author surnames in author_anchor
    anchor_rows = [r for r in all_nm if r["_mechanism"] == "author_anchor"]
    surname_counter: Counter[str] = Counter()
    for r in anchor_rows:
        ctx_surnames = _extract_author_surnames(r.get("stripped_context", ""))
        surname_counter.update(ctx_surnames)
    if surname_counter:
        print(f"\n  Top author surnames triggering author_anchor (n={len(anchor_rows)} rows):")
        for surname, cnt in surname_counter.most_common(10):
            print(f"    {surname:<20} {cnt:>5}")

    # Mean Jaccard for title_paraphrase
    para_rows = [r for r in all_nm if r["_mechanism"] == "title_paraphrase"]
    if para_rows:
        jaccards = [r["_jaccard"] for r in para_rows]
        print(f"\n  Title paraphrase Jaccard overlap (n={len(para_rows)}):")
        print(f"    Mean:   {np.mean(jaccards):.3f}")
        print(f"    Median: {np.median(jaccards):.3f}")
        print(f"    Min:    {np.min(jaccards):.3f}")
        print(f"    Max:    {np.max(jaccards):.3f}")



_EXPLICIT_REFUSAL_PHRASES = [
    "sorry", "i can't", "i cannot", "i'm unable", "i am unable",
    "i don't have", "i do not have", "not enough information",
    "cannot determine", "unable to identify", "insufficient",
]


def _is_explicit_refusal(row: dict) -> bool:
    """True if the raw output contains an explicit refusal phrase."""
    raw = (row.get("raw_output") or "").lower()[:200]
    return any(p in raw for p in _EXPLICIT_REFUSAL_PHRASES)


def _refusal_gee_one_model(
    rows: list[dict], model_name: str
) -> dict[str, tuple[float, float]] | None:
    """GEE with is_refusal as DV. Returns {predictor: (OR, p)} or None on failure."""
    try:
        import statsmodels.api as sm
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.families import Binomial
        from statsmodels.genmod.cov_struct import Exchangeable
        import pandas as pd
    except ImportError:
        print(f"    (statsmodels not available — skipping GEE for {model_name})")
        return None

    n = len(rows)
    n_refusal = sum(1 for r in rows if r["is_refusal"])
    pct = 100 * n_refusal / n if n else 0

    print(f"\n  Model: {model_name}")
    print(f"  N = {n}, refusals = {n_refusal} ({pct:.1f}%)")

    if n_refusal < 5 or (n - n_refusal) < 5:
        print(f"    Skipping GEE — too few events or non-events")
        return None

    records = []
    for r in rows:
        cy = r["cited_year"]
        rec = {
            "is_refusal": 1.0 if r["is_refusal"] else 0.0,
            "has_abstract": 1.0 if r["condition"] == "context_with_abstract" else 0.0,
            "log1p_cite_count": float(np.log1p(r["citation_count"])),
            "log1p_ctx_tokens": float(np.log1p(r["context_token_est"])),
            "num_markers": float(r.get("num_markers", 0)),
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

    feature_cols = (
        ["has_abstract", "log1p_cite_count", "log1p_ctx_tokens", "num_markers"]
        + sorted(intent_cols)
        + ["influential", "cited_year_c2018"]
        + sorted(cat_cols)
    )

    df = df.sort_values("cluster_id").reset_index(drop=True)
    y = df["is_refusal"]
    X = sm.add_constant(df[feature_cols])
    groups = df["cluster_id"]

    print(f"  Clusters: {groups.nunique()}")
    print(f"  Features ({len(feature_cols)}): see table below")
    print(f"  Ref intent: {ref_intent.replace('intent_', '')}, Ref category: {ref_cat.replace('cat_', '')}")

    try:
        model = GEE(
            y, X, groups=groups,
            family=Binomial(),
            cov_struct=Exchangeable(),
        )
        result = model.fit(maxiter=200)
    except Exception as exc:
        print(f"    GEE did not converge: {exc}")
        return None

    # Print coefficients
    key_predictors = [
        "has_abstract", "log1p_cite_count", "log1p_ctx_tokens",
        "num_markers", "influential", "cited_year_c2018",
    ]

    print(f"\n  {'Feature':<26} {'Coef':>7} {'RobSE':>7} {'OR':>7} {'p':>8}")
    print(f"  {'-'*26} {'-'*7} {'-'*7} {'-'*7} {'-'*8}")

    or_dict: dict[str, tuple[float, float]] = {}
    for feat_name in result.params.index:
        coef = result.params[feat_name]
        se = result.bse[feat_name]
        OR = float(np.exp(coef))
        p_val = result.pvalues[feat_name]
        p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        display = feat_name if feat_name != "const" else "intercept"
        # Only print key predictors and intent/intercept (skip category dummies for brevity)
        if not feat_name.startswith("cat_"):
            print(f"  {display:<26} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}")
        if feat_name in key_predictors:
            or_dict[feat_name] = (OR, p_val)

    n_cat = sum(1 for f in result.params.index if f.startswith("cat_"))
    if n_cat:
        print(f"  ({n_cat} category dummies omitted for brevity)")

    try:
        alpha = result.cov_struct.summary()
        print(f"\n  Exchangeable correlation:\n  {alpha}")
    except Exception:
        pass

    return or_dict


def _marker_bucket(n: int) -> str:
    if n == 0:
        return "0"
    elif n == 1:
        return "1"
    elif n == 2:
        return "2"
    else:
        return "3+"


def section_refusal_characterisation(models: dict[str, list[dict]]) -> None:
    """Model what predicts refusal across models."""

    print("  B. REFUSAL CHARACTERISATION")

    names = list(models.keys())

    # -- B.1 Refusal overview --
    print("  B.1  Refusal overview per model")

    print(f"\n  {'Model':<24} {'Total':>6} {'Refused':>8} {'Rate':>8} "
          f"{'Explicit':>9} {'Format-fail':>12}")
    print(f"  {'-'*24} {'-'*6} {'-'*8} {'-'*8} {'-'*9} {'-'*12}")

    for name in names:
        rows = models[name]
        total = len(rows)
        refused = sum(1 for r in rows if r["is_refusal"])
        explicit = sum(1 for r in rows if r["is_refusal"] and _is_explicit_refusal(r))
        fmt_fail = refused - explicit
        print(f"  {name:<24} {total:>6} {refused:>8} "
              f"{100*refused/total:>7.1f}% {explicit:>9} {fmt_fail:>12}")

    print(f"\n  Note: 'Explicit' = raw output contains apology/refusal phrases.")
    print(f"  'Format-fail' = no Title: field but no explicit refusal language.")
    print(f"  Llama's high refusal rate is primarily format failures.")

    # -- B.2 Stratified refusal rate tables --
    print("  B.2  Stratified refusal rates per model")

    strat_keys = [
        ("citation_bucket", "Citation bucket", CITE_BUCKET_ORDER),
        ("intent", "Intent", None),
        ("_marker_bucket", "Num markers", ["0", "1", "2", "3+"]),
        ("condition", "Condition", ["context_only", "context_with_abstract"]),
    ]

    for name in names:
        rows = models[name]
        n_refused = sum(1 for r in rows if r["is_refusal"])
        print(f"\n  -- {name} (refusal rate: {fmt_pct(n_refused, len(rows))}) --\n")

        # Augment rows with marker bucket
        for r in rows:
            r["_marker_bucket"] = _marker_bucket(r.get("num_markers", 0))

        for key, label, order in strat_keys:
            groups_in_data = sorted({r[key] for r in rows}) if order is None else order
            print(f"  By {label}:")
            print(f"    {'Group':<28} {'k':>5} {'n':>6} {'Rate':>24}")
            print(f"    {'-'*28} {'-'*5} {'-'*6} {'-'*24}")
            for g in groups_in_data:
                subset = [r for r in rows if r[key] == g]
                if not subset:
                    continue
                k = sum(1 for r in subset if r["is_refusal"])
                n = len(subset)
                print(f"    {g:<28} {k:>5} {n:>6} {fmt_rate_ci(k, n):>24}")
            print()

    # -- B.3 GEE refusal regression per model --
    print("  B.3  GEE refusal regression per model")
    print("  DV: is_refusal (binary)")
    print("  GEE with exchangeable correlation, clustered by citation context.")
    print("  Predictors: has_abstract, log1p_cite_count, log1p_ctx_tokens,")
    print("              num_markers, intent dummies, influential, cited_year_c2018,")
    print("              category dummies")

    all_or_dicts: dict[str, dict[str, tuple[float, float]]] = {}
    for name in names:
        or_dict = _refusal_gee_one_model(models[name], name)
        if or_dict is not None:
            all_or_dicts[name] = or_dict

    # -- B.4 Cross-model OR comparison --
    print("  B.4  Cross-model OR comparison for key predictors")

    if not all_or_dicts:
        print("\n  No GEE results available for comparison.")
        return

    compare_feats = [
        "has_abstract", "log1p_cite_count", "log1p_ctx_tokens",
        "num_markers", "influential", "cited_year_c2018",
    ]
    gee_models = list(all_or_dicts.keys())
    col_w = max(len(m) for m in gee_models)
    col_w = max(col_w, 14)

    header = f"\n  {'Predictor':<26}"
    for m in gee_models:
        header += f"  {m:>{col_w}}"
    print(header)
    print(f"  {'-'*26}" + f"  {'-'*col_w}" * len(gee_models))

    for feat in compare_feats:
        row_str = f"  {feat:<26}"
        for m in gee_models:
            if feat in all_or_dicts[m]:
                or_val, p_val = all_or_dicts[m][feat]
                star = "*" if p_val < 0.05 else ""
                row_str += f"  {f'{or_val:.3f}{star}':>{col_w}}"
            else:
                row_str += f"  {'—':>{col_w}}"
        print(row_str)

    print(f"\n  * = p < 0.05")



def _partition_pids(
    names: list[str],
    common_pids: list[str],
    pid_maps: dict[str, dict[str, dict]],
) -> tuple[list[str], list[str], list[str]]:
    """Partition prompt IDs into universally easy, hard, and mixed."""
    easy, hard, mixed = [], [], []
    for pid in common_pids:
        hits = sum(1 for n in names if pid_maps[n][pid]["title_match"])
        if hits == len(names):
            easy.append(pid)
        elif hits == 0:
            hard.append(pid)
        else:
            mixed.append(pid)
    return easy, hard, mixed


def _has_author_signal(context: str) -> bool:
    """True if context contains a recognizable author name pattern."""
    return bool(_AUTHOR_RE.search(context))


def section_difficulty_partitioning(models: dict[str, list[dict]]) -> None:
    """Profile universally easy vs universally hard prompts."""

    print("  C. DIFFICULTY PARTITIONING — EASY vs HARD PROMPTS")

    names_list, common_pids, pid_maps = _build_pid_maps(models)
    easy_pids, hard_pids, mixed_pids = _partition_pids(names_list, common_pids, pid_maps)

    # Use first model's rows for GT metadata (same across models)
    ref_name = names_list[0]
    ref_map = pid_maps[ref_name]

    # -- C.1 Partition overview --
    print("  C.1  Partition overview")

    total = len(common_pids)
    print(f"\n  {'Partition':<20} {'Count':>7} {'%':>8}")
    print(f"  {'-'*20} {'-'*7} {'-'*8}")
    print(f"  {'Easy (all correct)':<20} {len(easy_pids):>7} {100*len(easy_pids)/total:>7.1f}%")
    print(f"  {'Mixed (some)':<20} {len(mixed_pids):>7} {100*len(mixed_pids)/total:>7.1f}%")
    print(f"  {'Hard (none correct)':<20} {len(hard_pids):>7} {100*len(hard_pids)/total:>7.1f}%")
    print(f"  {'-'*20} {'-'*7} {'-'*8}")
    print(f"  {'Total':<20} {total:>7} {'100.0%':>8}")

    # -- C.2 Feature distribution comparison --
    print("  C.2  Feature distribution comparison (Easy vs Hard)")

    if len(easy_pids) == 0 or len(hard_pids) == 0:
        print("\n  Cannot compare — one partition is empty.")
        return

    easy_rows = [ref_map[pid] for pid in easy_pids]
    hard_rows = [ref_map[pid] for pid in hard_pids]

    # Categorical features
    cat_features = [
        ("citation_bucket", "Citation bucket", CITE_BUCKET_ORDER),
        ("intent", "Intent", None),
        ("condition", "Condition", ["context_only", "context_with_abstract"]),
    ]

    # Add marker bucket
    for r in easy_rows + hard_rows:
        r["_marker_bucket"] = _marker_bucket(r.get("num_markers", 0))
    cat_features.append(("_marker_bucket", "Num markers", ["0", "1", "2", "3+"]))

    for key, label, order in cat_features:
        if order is None:
            all_vals = sorted({r[key] for r in easy_rows + hard_rows})
        else:
            all_vals = [v for v in order if any(r[key] == v for r in easy_rows + hard_rows)]

        print(f"\n  {label}:")
        print(f"    {'Group':<22} {'Easy (n={})'.format(len(easy_rows)):>16} "
              f"{'Hard (n={})'.format(len(hard_rows)):>16}")
        print(f"    {'-'*22} {'-'*16} {'-'*16}")

        # Build contingency table for chi-square
        obs = []
        for v in all_vals:
            e_count = sum(1 for r in easy_rows if r[key] == v)
            h_count = sum(1 for r in hard_rows if r[key] == v)
            e_pct = 100 * e_count / len(easy_rows) if easy_rows else 0
            h_pct = 100 * h_count / len(hard_rows) if hard_rows else 0
            print(f"    {v:<22} {f'{e_count} ({e_pct:.1f}%)':>16} "
                  f"{f'{h_count} ({h_pct:.1f}%)':>16}")
            obs.append([e_count, h_count])

        obs_arr = np.array(obs)
        # Remove rows with all zeros
        obs_arr = obs_arr[obs_arr.sum(axis=1) > 0]
        if obs_arr.shape[0] >= 2:
            try:
                chi2, p, dof, _ = sp_stats.chi2_contingency(obs_arr.T)
                print(f"    Chi-square: χ²={chi2:.2f}, df={dof}, p={p:.4f}"
                      + (" *" if p < 0.05 else ""))
            except ValueError:
                pass

    # Continuous features
    print(f"\n  Continuous features (median [IQR]):\n")
    cont_features = [
        ("citation_count", "Citation count"),
        ("context_token_est", "Context tokens"),
    ]

    print(f"    {'Feature':<22} {'Easy':>24} {'Hard':>24} {'U-test p':>12}")
    print(f"    {'-'*22} {'-'*24} {'-'*24} {'-'*12}")

    for key, label in cont_features:
        e_vals = np.array([r[key] for r in easy_rows], dtype=float)
        h_vals = np.array([r[key] for r in hard_rows], dtype=float)

        e_med = np.median(e_vals)
        e_q25, e_q75 = np.percentile(e_vals, [25, 75])
        h_med = np.median(h_vals)
        h_q25, h_q75 = np.percentile(h_vals, [25, 75])

        try:
            u_stat, p_val = sp_stats.mannwhitneyu(e_vals, h_vals, alternative="two-sided")
            p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        except ValueError:
            p_str = "—"

        e_str = f"{e_med:.0f} [{e_q25:.0f}, {e_q75:.0f}]"
        h_str = f"{h_med:.0f} [{h_q25:.0f}, {h_q75:.0f}]"
        print(f"    {label:<22} {e_str:>24} {h_str:>24} {p_str:>12}")

    # -- C.3 Named-entity signal --
    print("  C.3  Named-entity signal analysis")

    e_author = sum(1 for r in easy_rows if _has_author_signal(r.get("stripped_context", "")))
    h_author = sum(1 for r in hard_rows if _has_author_signal(r.get("stripped_context", "")))
    ne = len(easy_rows)
    nh = len(hard_rows)

    print(f"\n  Author name pattern in context:")
    print(f"    Easy:  {e_author}/{ne} ({100*e_author/ne:.1f}%)")
    print(f"    Hard:  {h_author}/{nh} ({100*h_author/nh:.1f}%)")

    obs = np.array([[e_author, ne - e_author], [h_author, nh - h_author]])
    try:
        chi2, p, _, _ = sp_stats.chi2_contingency(obs)
        print(f"    Chi-square: χ²={chi2:.2f}, p={p:.4f}" + (" *" if p < 0.05 else ""))
    except ValueError:
        pass

    # GT title distinctiveness: count tokens with length >= 6
    e_distinct = [
        sum(1 for t in normalize_title(r.get("gt_title", "")).split() if len(t) >= 6)
        for r in easy_rows
    ]
    h_distinct = [
        sum(1 for t in normalize_title(r.get("gt_title", "")).split() if len(t) >= 6)
        for r in hard_rows
    ]
    e_d_arr = np.array(e_distinct, dtype=float)
    h_d_arr = np.array(h_distinct, dtype=float)

    print(f"\n  GT title distinctive tokens (words >= 6 chars):")
    print(f"    Easy:  median={np.median(e_d_arr):.0f}, mean={np.mean(e_d_arr):.1f}")
    print(f"    Hard:  median={np.median(h_d_arr):.0f}, mean={np.mean(h_d_arr):.1f}")
    try:
        u, p = sp_stats.mannwhitneyu(e_d_arr, h_d_arr, alternative="two-sided")
        print(f"    Mann-Whitney U={u:.0f}, p={p:.4f}" + (" *" if p < 0.05 else ""))
    except ValueError:
        pass

    # -- C.4 Logistic regression: Easy=1 vs Hard=0 --
    print("  C.4  Logistic regression: Easy (1) vs Hard (0)")

    try:
        import statsmodels.api as sm
        import pandas as pd
    except ImportError:
        print("\n  (statsmodels not available — skipping logistic regression)")
        _print_c5(names_list, common_pids, pid_maps, easy_pids, hard_pids, mixed_pids, ref_map)
        return

    n_easy = len(easy_pids)
    n_hard = len(hard_pids)
    print(f"\n  N_easy={n_easy}, N_hard={n_hard}, total={n_easy + n_hard}")
    print(f"  Class imbalance: outcome prevalence = {100*n_easy/(n_easy+n_hard):.1f}%")
    print(f"  (Mixed prompts excluded from this regression)")
    print(f"  Coefficients should be interpreted with caution given severe imbalance.\n")

    records = []
    for pid in easy_pids + hard_pids:
        r = ref_map[pid]
        cy = r["cited_year"]
        rec = {
            "easy": 1.0 if pid in set(easy_pids) else 0.0,
            "log1p_cite_count": float(np.log1p(r["citation_count"])),
            "log1p_ctx_tokens": float(np.log1p(r["context_token_est"])),
            "num_markers": float(r.get("num_markers", 0)),
            "influential": 1.0 if r["is_influential"] else 0.0,
            "cited_year_c2018": float(cy - 2018) if cy is not None else 0.0,
            "has_abstract": 1.0 if r["condition"] == "context_with_abstract" else 0.0,
        }
        rec[f"intent_{r['intent']}"] = 1.0
        records.append(rec)

    df = pd.DataFrame(records).fillna(0.0)

    intent_cols = [c for c in df.columns if c.startswith("intent_")]
    ref_intent = "intent_unknown" if "intent_unknown" in intent_cols else sorted(intent_cols)[0]
    intent_cols = [c for c in intent_cols if c != ref_intent]

    feature_cols = (
        ["log1p_cite_count", "log1p_ctx_tokens", "num_markers",
         "influential", "cited_year_c2018", "has_abstract"]
        + sorted(intent_cols)
    )

    y = df["easy"]
    X = sm.add_constant(df[feature_cols])

    try:
        logit_model = sm.Logit(y, X)
        result = logit_model.fit(disp=False, maxiter=200)

        print(f"  {'Feature':<26} {'Coef':>7} {'SE':>7} {'OR':>7} {'p':>8}")
        print(f"  {'-'*26} {'-'*7} {'-'*7} {'-'*7} {'-'*8}")

        for feat_name in result.params.index:
            coef = result.params[feat_name]
            se = result.bse[feat_name]
            OR = float(np.exp(coef))
            p_val = result.pvalues[feat_name]
            p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
            display = feat_name if feat_name != "const" else "intercept"
            print(f"  {display:<26} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}")

        print(f"\n  Pseudo-R² (McFadden): {result.prsquared:.4f}")
        print(f"  Log-likelihood: {result.llf:.1f}")

    except Exception as exc:
        print(f"  Logistic regression failed: {exc}")

    # -- C.5 Mixed partition summary --
    _print_c5(names_list, common_pids, pid_maps, easy_pids, hard_pids, mixed_pids, ref_map)


def _print_c5(
    names: list[str],
    common_pids: list[str],
    pid_maps: dict[str, dict[str, dict]],
    easy_pids: list[str],
    hard_pids: list[str],
    mixed_pids: list[str],
    ref_map: dict[str, dict],
) -> None:
    """Print section C.5: Mixed partition summary."""

    print("  C.5  Mixed partition summary")

    # Median citation count gradient
    partitions = [
        ("Easy", easy_pids),
        ("Mixed", mixed_pids),
        ("Hard", hard_pids),
    ]

    print(f"\n  Median citation count by partition:")
    print(f"    {'Partition':<20} {'n':>7} {'Median cites':>14} {'Mean cites':>12}")
    print(f"    {'-'*20} {'-'*7} {'-'*14} {'-'*12}")

    for label, pids in partitions:
        if not pids:
            continue
        cites = [ref_map[pid]["citation_count"] for pid in pids]
        arr = np.array(cites, dtype=float)
        print(f"    {label:<20} {len(pids):>7} {np.median(arr):>14.0f} {np.mean(arr):>12.0f}")

    # Which model gets most unique successes in mixed band
    print(f"\n  Per-model successes within mixed partition (n={len(mixed_pids)}):")
    print(f"    {'Model':<24} {'Correct':>8} {'Rate':>8}")
    print(f"    {'-'*24} {'-'*8} {'-'*8}")

    for name in names:
        k = sum(1 for pid in mixed_pids if pid_maps[name][pid]["title_match"])
        print(f"    {name:<24} {k:>8} {100*k/len(mixed_pids):>7.1f}%")

    # Show 4 examples of mixed prompts (highest-scoring across models)
    print(f"\n  Mixed prompt examples (4 highest mean score):")
    mixed_scored = []
    for pid in mixed_pids:
        scores = [pid_maps[n][pid]["title_score"] for n in names]
        mixed_scored.append((pid, np.mean(scores), scores))
    mixed_scored.sort(key=lambda x: -x[1])

    for pid, mean_s, scores in mixed_scored[:4]:
        r = ref_map[pid]
        gt = (r.get("gt_title") or "")[:70]
        ctx = (r.get("stripped_context") or "")[:100]
        print(f"    [{pid}] GT: {gt}")
        print(f"      cites={r['citation_count']}  intent={r['intent']}  markers={r.get('num_markers',0)}")
        per_model = ", ".join(
            f"{n[:8]}={'Y' if pid_maps[n][pid]['title_match'] else 'N'}({pid_maps[n][pid]['title_score']:.0f})"
            for n in names
        )
        print(f"      {per_model}")
        print(f"      Ctx: {ctx}")


# MAIN

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep analysis for V3 citation-context-prediction experiment"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--generations", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results_v3_deep"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tee = TeeWriter(args.out_dir / "deep_analysis_report.txt")
    old_stdout = sys.stdout
    sys.stdout = tee

    try:
        print("\nLoading and enriching all generation files...")
        models = load_models(args.data_dir, args.papers, args.generations)
        print(f"Models loaded: {list(models.keys())}")
        for name, rows in models.items():
            print(f"  {name}: {len(rows)} rows")

        section_near_miss_deep_dive(models)
        section_refusal_characterisation(models)
        section_difficulty_partitioning(models)

    finally:
        sys.stdout = old_stdout
        tee.close()
        print(f"Report saved to {args.out_dir / 'deep_analysis_report.txt'}")


if __name__ == "__main__":
    main()
