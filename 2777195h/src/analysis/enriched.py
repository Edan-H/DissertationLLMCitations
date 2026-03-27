"""Extended analysis with enriched metadata controlling for citation count."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import statsmodels.api as sm
import pandas as pd
import numpy as np
from scipy import stats as sp_stats
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable

try:
    from rapidfuzz import fuzz
except ImportError:
    print("rapidfuzz required: pip install rapidfuzz", file=sys.stderr)
    sys.exit(1)

# Re-use helpers from the main analysis
from context_prediction import (
    TeeWriter,
    wilson_ci,
    fmt_rate_ci,
    fmt_pct,
    read_jsonl,
    parse_generation_output,
    compute_match_scores,
    normalize_title,
    _year_bucket,
    _citation_bucket,
    _is_genuine_attempt,
    _count_authors,
    _year_error,
    _is_valid_year,
    _ARXIV_BLANK,
)



CITE_STRATA = [
    ("0-49", 0, 49),
    ("50-199", 50, 199),
    ("200-999", 200, 999),
    ("1000+", 1000, float("inf")),
]


def _cite_stratum(count: int) -> str:
    for label, lo, hi in CITE_STRATA:
        if lo <= count <= hi:
            return label
    return "1000+"


def load_enriched(
    data_dir: Path,
    papers_path: Path,
    title_threshold: float = 80.0,
    generations_file: str | None = None,
) -> list[dict]:
    """Load data and join enriched citation context metadata."""
    prompts_path = data_dir / "prompts.jsonl"
    gen_path = (data_dir / generations_file) if generations_file else (data_dir / "generations.jsonl")
    ctx_path = data_dir / "citation_contexts_enriched.jsonl"

    prompts = {p["prompt_id"]: p for p in read_jsonl(prompts_path)}
    generations = {g["prompt_id"]: g for g in read_jsonl(gen_path)}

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
    for row in read_jsonl(ctx_path):
        key = f"{row.get('source_paper_key','')}||{row.get('cited_paper_title','')}"
        ctx_meta[key] = row

    results: list[dict] = []

    for pid, prompt in prompts.items():
        gen = generations.get(pid)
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
        pmeta = paper_meta.get(source_key, {})
        cmeta = prompt.get("context_metadata") or {}

        is_refusal = (
            not scores["pred_title"]
            or "sorry" in raw_text.lower()[:120]
            or "i can't" in raw_text.lower()[:120]
            or "i cannot" in raw_text.lower()[:120]
        )

        cited_year = gt.get("year")
        cite_count = cmeta.get("cited_paper_citation_count", 0) or 0

        # Look up enriched context
        ctx_key = f"{source_key}||{gt.get('title', '')}"
        ctx_row = ctx_meta.get(ctx_key, {})

        venue_info = ctx_row.get("cited_venue") or {}
        fields_info = ctx_row.get("cited_fields") or {}
        author_origins = ctx_row.get("cited_author_origins") or {}

        raw_cat = pmeta.get("primary_category", "unknown") or "unknown"
        token_count_est = ic.get("token_count_est", 0) or 0

        row = {
            "prompt_id": pid,
            "condition": prompt.get("context_condition", ic.get("text_source", "")),
            "source_paper_key": source_key,
            "raw_category": raw_cat,
            # Scores
            "gt_title": scores["gt_title"],
            "pred_title": scores["pred_title"],
            "title_score": scores["title_score"],
            "title_match": scores["title_score"] >= title_threshold,
            "year_match": scores["year_match"],
            "is_refusal": is_refusal,
            # Citation metadata
            "cited_year": cited_year,
            "citation_count": cite_count,
            "citation_bucket": _citation_bucket(cite_count),
            "cite_stratum": _cite_stratum(cite_count),
            "log_cite": float(np.log1p(cite_count)),
            "intent": cmeta.get("intent", "unknown") or "unknown",
            "is_influential": cmeta.get("is_influential", False),
            "context_token_est": token_count_est,
            "context_cluster_id": f"{source_key}||{gt.get('title', '')}",
            "venue_name": venue_info.get("venue_name", "Unknown"),
            "venue_type": venue_info.get("venue_type", "unknown"),
            "primary_field": fields_info.get("primary_field", "Unknown"),
            "fields_of_study": fields_info.get("fields_of_study", []),
            "first_author_region": author_origins.get("first_author_region", "Unknown"),
            "first_author_region_conf": author_origins.get("first_author_region_confidence", 0.0),
            "region_inference_method": author_origins.get("inference_method", "none"),
            "has_diverse_team": author_origins.get("has_diverse_team", False),
            # Model info
            "gen_model": gen.get("model", "unknown"),
        }
        results.append(row)

    # Collapse small categories
    cat_counts = Counter(r["raw_category"] for r in results)
    for r in results:
        r["category"] = r["raw_category"] if cat_counts[r["raw_category"]] >= 30 else "other"

    print(f"  Loaded {len(results)} evaluation rows")
    print(f"  With venue:  {sum(1 for r in results if r['venue_name'] != 'Unknown')}")
    print(f"  With field:  {sum(1 for r in results if r['primary_field'] != 'Unknown')}")
    print(f"  With region: {sum(1 for r in results if r['first_author_region'] != 'Unknown')}")
    return results



def _stratified_analysis(
    rows: list[dict],
    group_key: str,
    label: str,
    min_n: int = 20,
    exclude_unknown: bool = True,
) -> None:
    valid = [r for r in rows if not r["is_refusal"]]
    if exclude_unknown:
        valid = [r for r in valid if r[group_key] != "Unknown"]

    groups = defaultdict(list)
    for r in valid:
        groups[r[group_key]].append(r)

    ordered = sorted(groups.keys(), key=lambda g: -len(groups[g]))
    ordered = [g for g in ordered if len(groups[g]) >= min_n]

    print(f"  {'Group':<25} {'k':>5} {'n':>6}  {'Raw Rate [95% CI]':>24}  {'Med Cites':>10}")

    for g in ordered:
        subset = groups[g]
        n = len(subset)
        k = sum(1 for r in subset if r["title_match"])
        med_cite = np.median([r["citation_count"] for r in subset])
        print(f"  {g:<25} {k:>5} {n:>6}  {fmt_rate_ci(k, n)}  {med_cite:>10.0f}")

    obs_raw = []
    for g in ordered:
        subset = groups[g]
        k = sum(1 for r in subset if r["title_match"])
        obs_raw.append((k, len(subset) - k))
    table = np.array(obs_raw)
    if table[:, 0].sum() > 0 and table[:, 1].sum() > 0:
        chi2, p, dof, _ = sp_stats.chi2_contingency(table)
        cramers_v = math.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))) if min(table.shape) > 1 else 0.0
        print(f"\n  Raw chi-square (CONFOUNDED): χ²={chi2:.2f}, df={dof}, p={p:.4f}, V={cramers_v:.3f}")
    print()

    print(f"  Citation-count-stratified rates:")
    print(f"  {'Stratum':<12} ", end="")
    for g in ordered:
        print(f"{'[' + g[:18] + ']':>20} ", end="")
    print()

    cmh_tables = []
    for stratum_label, lo, hi in CITE_STRATA:
        print(f"  {stratum_label:<12} ", end="")
        stratum_data = []
        for g in ordered:
            subset = [r for r in groups[g] if lo <= r["citation_count"] <= hi]
            n = len(subset)
            k = sum(1 for r in subset if r["title_match"])
            if n > 0:
                print(f"{fmt_rate_ci(k, n):>20} ", end="")
            else:
                print(f"{'—':>20} ", end="")
            stratum_data.append((k, n))
        print()

        if all(n > 0 for _, n in stratum_data) and len(stratum_data) >= 2:
            cmh_tables.append(np.array([(k, n - k) for k, n in stratum_data]))

    print()

    if len(ordered) == 2 and len(cmh_tables) >= 2:
        _cmh_test_2group(cmh_tables, ordered)
    elif len(ordered) > 2 and len(cmh_tables) >= 2:
        _cmh_test_multigroup(cmh_tables, ordered)


def _cmh_test_2group(tables: list[np.ndarray], group_names: list[str]) -> None:
    numerator = 0.0
    denominator = 0.0

    for tab in tables:
        a, b = tab[0]  # group 0: successes, failures
        c, d = tab[1]  # group 1: successes, failures
        n = a + b + c + d
        if n == 0:
            continue
        # CMH components
        numerator += a - (a + b) * (a + c) / n
        denominator += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1)) if n > 1 else 0

    if denominator > 0:
        chi2_cmh = numerator * numerator / denominator
        p_cmh = 1 - sp_stats.chi2.cdf(chi2_cmh, df=1)
        print(f"  Cochran-Mantel-Haenszel (controls for citation strata):")
        print(f"    CMH χ²={chi2_cmh:.3f}, df=1, p={p_cmh:.4f}")



def _adjusted_regression(
    rows: list[dict],
    group_key: str,
    label: str,
    min_n: int = 20,
    exclude_unknown: bool = True,
) -> None:
        
    valid = [r for r in rows if not r["is_refusal"]]
    if exclude_unknown:
        valid = [r for r in valid if r[group_key] != "Unknown"]

    grp_counts = Counter(r[group_key] for r in valid)
    valid = [r for r in valid if grp_counts[r[group_key]] >= min_n]

    if len(set(r[group_key] for r in valid)) < 2:
        return

    records = []
    for r in valid:
        rec = {
            "title_match": 1.0 if r["title_match"] else 0.0,
            "log_cite": r["log_cite"],
            "has_abstract": 1.0 if r["condition"] == "context_with_abstract" else 0.0,
            "group": r[group_key],
        }
        records.append(rec)

    df = pd.DataFrame(records)
    dummies = pd.get_dummies(df["group"], prefix="grp", drop_first=True, dtype=float)
    ref_group = sorted(df["group"].unique())[0]
    df = pd.concat([df, dummies], axis=1)

    feature_cols = ["log_cite", "has_abstract"] + sorted(dummies.columns.tolist())
    X = sm.add_constant(df[feature_cols])
    y = df["title_match"]
    model = sm.Logit(y, X)
    result = model.fit(disp=0, maxiter=100)
    print(f"  Reference group: {ref_group}")
    print(f"  {'Feature':<30} {'Coef':>7} {'SE':>7} {'OR':>7} {'p':>8}")
    for name in result.params.index:
        coef = result.params[name]
        se = result.bse[name]
        OR = float(np.exp(coef))
        p_val = result.pvalues[name]
        p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        print(f"  {name:<30} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}")

    X_reduced = sm.add_constant(df[["log_cite", "has_abstract"]])
    result_reduced = sm.Logit(y, X_reduced).fit(disp=0, maxiter=100)
    lr_stat = -2 * (result_reduced.llf - result.llf)
    lr_df = len(dummies.columns)
    lr_p = 1 - sp_stats.chi2.cdf(lr_stat, df=lr_df)
    print(f"\n  Likelihood ratio test for {label} (after controlling for citation count):")
    print(f"    LR χ²={lr_stat:.3f}, df={lr_df}, p={lr_p:.4f}")




def section_confound_overview(rows: list[dict]) -> None:
    """Show the citation-count confound across all dimensions."""

    valid = [r for r in rows if not r["is_refusal"]]

    for key, label, exclude_unk in [
        ("primary_field", "Field of Study", True),
        ("first_author_region", "First Author Region", True),
        ("venue_type", "Venue Type", False),
    ]:
        subset = [r for r in valid if r[key] != "Unknown"] if exclude_unk else valid
        groups = defaultdict(list)
        for r in subset:
            groups[r[key]].append(r)

        ordered = sorted(groups.keys(), key=lambda g: -len(groups[g]))
        ordered = [g for g in ordered if len(groups[g]) >= 20]

        print(f"  {label}:")
        print(f"  {'Group':<25} {'n':>6}  {'Med Cites':>10}  {'Mean Cites':>11}  {'IQR':>18}")

        for g in ordered:
            cites = [r["citation_count"] for r in groups[g]]
            q1, med, q3 = np.percentile(cites, [25, 50, 75])
            print(f"  {g:<25} {len(cites):>6}  {med:>10.0f}  {np.mean(cites):>11.0f}  [{q1:.0f}, {q3:.0f}]")
        print()


def section_by_field(rows: list[dict]) -> None:

    _stratified_analysis(rows, "primary_field", "Field of Study")
    _adjusted_regression(rows, "primary_field", "field of study")


def section_by_venue_type(rows: list[dict]) -> None:

    _stratified_analysis(rows, "venue_type", "Venue Type", exclude_unknown=False)
    _adjusted_regression(rows, "venue_type", "venue type", exclude_unknown=False)


def section_by_venue(rows: list[dict]) -> None:
    print("  Venues with >=30 citations in dataset.\n")

    valid = [r for r in rows if not r["is_refusal"] and r["venue_name"] != "Unknown"]

    venue_counts = Counter(r["venue_name"] for r in valid)
    top_venues = [v for v, c in venue_counts.most_common() if c >= 30]

    print(f"  {'Venue':<55} {'k':>4} {'n':>5}  {'Rate [95% CI]':>24}  {'Med Cites':>10}")

    for v in top_venues:
        subset = [r for r in valid if r["venue_name"] == v]
        n = len(subset)
        k = sum(1 for r in subset if r["title_match"])
        med_cite = np.median([r["citation_count"] for r in subset])
        vname = v[:55]
        print(f"  {vname:<55} {k:>4} {n:>5}  {fmt_rate_ci(k, n)}  {med_cite:>10.0f}")
    print()


def section_by_region(rows: list[dict]) -> None:

    _stratified_analysis(rows, "first_author_region", "Author Region")
    _adjusted_regression(rows, "first_author_region", "author name-origin region")

    high_conf = [r for r in rows if r["first_author_region_conf"] >= 0.6]
    if len(high_conf) >= 100:
        _stratified_analysis(high_conf, "first_author_region", "Author Region (high conf)")
    else:
        print(f"  Too few high-confidence rows ({len(high_conf)}). Skipping.\n")


def section_by_region_detailed(rows: list[dict]) -> None:

    cs_rows = [r for r in rows if r["primary_field"] == "Computer Science"
               and not r["is_refusal"]
               and r["first_author_region"] != "Unknown"]

    if len(cs_rows) < 100:
        print(f"  Too few CS rows with region data ({len(cs_rows)}). Skipping.\n")
        return

    _stratified_analysis(cs_rows, "first_author_region",
                         "Author Region (CS only)", min_n=15)


def section_by_year_controlled(rows: list[dict]) -> None:
    valid = [r for r in rows if not r["is_refusal"] and r["cited_year"] is not None]
    for r in valid:
        y = r["cited_year"]
        if y < 2000:
            r["year_decade"] = "pre-2000"
        elif y < 2010:
            r["year_decade"] = "2000-09"
        elif y < 2015:
            r["year_decade"] = "2010-14"
        elif y < 2020:
            r["year_decade"] = "2015-19"
        else:
            r["year_decade"] = "2020+"

    _stratified_analysis(valid, "year_decade", "Year Decade", exclude_unknown=False)
    _adjusted_regression(valid, "year_decade", "cited year", exclude_unknown=False)


def section_gee_full(rows: list[dict]) -> None:
    """Full GEE model with all enriched covariates."""
    valid = [r for r in rows if not r["is_refusal"]]
    # Only include rows with enriched data for region and field
    enriched = [r for r in valid
                if r["first_author_region"] != "Unknown"
                and r["primary_field"] != "Unknown"]

    print(f"  Full model N: {len(enriched)} (rows with region + field data)")
    print(f"  (Dropped {len(valid) - len(enriched)} rows missing region or field)\n")

    records = []
    for r in enriched:
        cy = r["cited_year"]
        rec = {
            "title_match": 1.0 if r["title_match"] else 0.0,
            "has_abstract": 1.0 if r["condition"] == "context_with_abstract" else 0.0,
            "log_cite": r["log_cite"],
            "log_ctx_tokens": float(np.log1p(r["context_token_est"])),
            "influential": 1.0 if r["is_influential"] else 0.0,
            "cited_year_c2018": float(cy - 2018) if cy is not None else 0.0,
            "cluster_id": r["context_cluster_id"],
        }
        rec[f"field_{r['primary_field']}"] = 1.0
        rec[f"region_{r['first_author_region']}"] = 1.0
        rec[f"vtype_{r['venue_type']}"] = 1.0
        rec[f"intent_{r['intent']}"] = 1.0
        records.append(rec)

    df = pd.DataFrame(records).fillna(0.0)

    def _drop_ref(prefix, min_count=20):
        cols = [c for c in df.columns if c.startswith(prefix)]
        if not cols:
            return [], ""
        # Drop groups with too few observations (causes quasi-complete separation)
        cols = [c for c in cols if df[c].sum() >= min_count]
        if not cols:
            return [], ""
        ref = max(cols, key=lambda c: df[c].sum())
        return [c for c in cols if c != ref], ref

    field_cols, ref_field = _drop_ref("field_")
    region_cols, ref_region = _drop_ref("region_")
    vtype_cols, ref_vtype = _drop_ref("vtype_")
    intent_cols, ref_intent = _drop_ref("intent_")

    feature_cols = (
        ["has_abstract", "log_cite", "log_ctx_tokens", "influential", "cited_year_c2018"]
        + sorted(field_cols)
        + sorted(region_cols)
        + sorted(vtype_cols)
        + sorted(intent_cols)
    )

    feature_cols = [c for c in feature_cols if df[c].nunique() > 1]

    df = df.sort_values("cluster_id").reset_index(drop=True)
    y = df["title_match"]
    X = sm.add_constant(df[feature_cols])
    groups = df["cluster_id"]

    print(f"  Features ({len(feature_cols)}):")
    print(f"    Controls: has_abstract, log_cite, log_ctx_tokens, influential, cited_year_c2018")
    print(f"    Field ({len(field_cols)} dummies, ref={ref_field.replace('field_', '')})")
    print(f"    Region ({len(region_cols)} dummies, ref={ref_region.replace('region_', '')})")
    print(f"    Venue type ({len(vtype_cols)} dummies, ref={ref_vtype.replace('vtype_', '')})")
    print(f"    Intent ({len(intent_cols)} dummies, ref={ref_intent.replace('intent_', '')})")
    print(f"  Clusters: {groups.nunique()}")
    print(f"  Outcome prevalence: {int(y.sum())}/{len(y)} = {fmt_pct(int(y.sum()), len(y))}\n")

    model = GEE(
        y, X, groups=groups,
        family=Binomial(),
        cov_struct=Exchangeable(),
    )
    result = model.fit()

    print(f"  {'Feature':<35} {'Coef':>7} {'RobSE':>7} {'OR':>7} {'p':>8}  {'Sig':>3}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*7} {'-'*8}  {'-'*3}")

    for name in result.params.index:
        coef = result.params[name]
        se = result.bse[name]
        OR = float(np.exp(coef))
        p_val = result.pvalues[name]
        p_str = f"{p_val:.4f}" if p_val >= 0.0001 else "<.0001"
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))
        display_name = name if name != "const" else "intercept"
        print(f"  {display_name:<35} {coef:>7.3f} {se:>7.3f} {OR:>7.3f} {p_str:>8}  {sig:>3}")

    try:
        alpha = result.cov_struct.summary()
        print(f"\n  Exchangeable correlation:\n  {alpha}")
    except Exception:
        pass

    log_cite_p = result.pvalues.get("log_cite", 1.0)
    log_cite_or = float(np.exp(result.params.get("log_cite", 0)))
    print(f"  Citation count (fame): OR={log_cite_or:.3f}, p={'<.0001' if log_cite_p < 0.0001 else f'{log_cite_p:.4f}'}")

    for prefix, label_name, ref_name in [
        ("region_", "Region", ref_region),
        ("field_", "Field", ref_field),
        ("vtype_", "Venue type", ref_vtype),
    ]:
        cols = [c for c in result.params.index if c.startswith(prefix)]
        if cols:
            min_p = min(result.pvalues[c] for c in cols)
            any_sig = min_p < 0.05
            print(f"  {label_name} (ref={ref_name.replace(prefix, '')}): "
                  f"{'at least one group significant' if any_sig else 'NO group significant'} "
                  f"(min p={min_p:.4f})")


def section_summary(rows: list[dict]) -> None:
    pass



def main():
    parser = argparse.ArgumentParser(
        description="Extended analysis with enriched metadata and citation-count controls"
    )
    parser.add_argument("--data-dir", default="dataset_v3")
    parser.add_argument("--papers", default="dataset_v3/papers_merged.jsonl")
    parser.add_argument("--out-dir", default="results_v4")
    parser.add_argument("--title-threshold", type=float, default=80)
    parser.add_argument("--generations", default=None,
                        help="Specific generations file (e.g. generations_gpt4o.jsonl)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "analysis_enriched_report.txt"
    tee = TeeWriter(report_path)
    sys.stdout = tee

    try:
        rows = load_enriched(
            data_dir,
            Path(args.papers),
            args.title_threshold,
            args.generations,
        )
        print()

        if not rows:
            print("No rows to analyse.")
            return

        section_confound_overview(rows)
        section_by_field(rows)
        section_by_venue_type(rows)
        section_by_venue(rows)
        section_by_region(rows)
        section_by_region_detailed(rows)
        section_by_year_controlled(rows)
        section_gee_full(rows)
        section_summary(rows)
    finally:
        sys.stdout = tee._stdout
        tee.close()
        print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
