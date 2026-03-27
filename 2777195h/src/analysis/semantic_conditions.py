"""v8 Analysis: Semantic similarity scoring + Condition effect (context_only vs context_with_abstract)"""
from __future__ import annotations

import json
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

# Config

DATA_DIR = Path("dataset_v3")
OUT_DIR = Path("results_v8")
TITLE_THRESHOLD = 80.0
SEMANTIC_THRESHOLD = 0.80  # cosine sim ≥ 0.80 = "semantically correct"

MODEL_FILES = {
    "gpt4o_mini": "generations.jsonl",
    "gpt4o": "generations_gpt4o.jsonl",
    "mistral": "generations_mistral.jsonl",
    "llama": "generations_llama31.jsonl",
    "qwen3": "generations_qwen3.jsonl",
}


# Data loading (reuses v6 pattern)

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
            meta = prompt.get("context_metadata", {}) or {}
            gt_title = gt.get("title", "")
            cite_count = meta.get("cited_paper_citation_count", 0) or 0

            pred = parse_generation_output(raw)
            scores = compute_match_scores(pred, {
                "title": gt_title,
                "year": gt.get("year"),
                "arxiv_id": gt.get("arxiv_id", ""),
            })

            is_refusal = not _is_genuine_attempt(raw)

            rows.append({
                "prompt_id": pid,
                "condition": prompt.get("context_condition", ""),
                "gt_title": gt_title,
                "gt_year": gt.get("year"),
                "cite_count": cite_count,
                "pred_title": scores.get("pred_title", ""),
                "title_score": scores["title_score"],
                "title_match": scores["title_score"] >= TITLE_THRESHOLD,
                "is_refusal": is_refusal,
                "intent": meta.get("intent", ""),
                "is_influential": meta.get("is_influential", False),
            })

        all_models[model_name] = rows

    return all_models


def _cite_bucket(c):
    if c < 100:
        return "0-99"
    if c < 1000:
        return "100-999"
    return "1000+"



def run_semantic_analysis(all_models, out):

    # Collect all unique (gt_title, pred_title) pairs that need embedding
    pairs_to_embed = set()
    for model_name, rows in all_models.items():
        for r in rows:
            if not r["is_refusal"] and r["pred_title"] and r["gt_title"]:
                pairs_to_embed.add((r["gt_title"], r["pred_title"]))

    out.write(f"  Unique (GT, pred) pairs to embed: {len(pairs_to_embed)}\n")

    # Collect all unique titles
    all_titles = set()
    for gt, pred in pairs_to_embed:
        all_titles.add(gt)
        all_titles.add(pred)
    title_list = sorted(all_titles)
    title_to_idx = {t: i for i, t in enumerate(title_list)}
    out.write(f"  Unique titles to embed: {len(title_list)}\n")

    # Embed
    out.write("  Loading sentence-transformers model (all-MiniLM-L6-v2)...\n")
    out.flush()
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    out.write("  Encoding titles...\n")
    out.flush()
    embeddings = st_model.encode(title_list, batch_size=256, show_progress_bar=False,
                                  normalize_embeddings=True)
    out.write(f"  Done. Embedding shape: {embeddings.shape}\n\n")

    # Precompute cosine similarities for all pairs
    pair_cosine = {}
    for gt, pred in pairs_to_embed:
        gi = title_to_idx[gt]
        pi = title_to_idx[pred]
        cos = float(np.dot(embeddings[gi], embeddings[pi]))
        pair_cosine[(gt, pred)] = cos

    out.write("  A1: Fuzzy failures that are semantically correct\n")

    out.write(f"  Semantic threshold: cosine ≥ {SEMANTIC_THRESHOLD}\n")
    out.write(f"  Fuzzy threshold:    token_sort_ratio ≥ {TITLE_THRESHOLD}\n\n")

    for model_name, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"] and r["pred_title"] and r["gt_title"]]
        fuzzy_correct = sum(1 for r in attempts if r["title_match"])
        fuzzy_wrong = [r for r in attempts if not r["title_match"]]

        # Score fuzzy failures with semantic sim
        rescued = []
        for r in fuzzy_wrong:
            cos = pair_cosine.get((r["gt_title"], r["pred_title"]), 0)
            if cos >= SEMANTIC_THRESHOLD:
                rescued.append({**r, "cosine": cos})

        n_att = len(attempts)
        n_fuzzy_ok = fuzzy_correct
        n_rescued = len(rescued)
        n_semantic_ok = n_fuzzy_ok + n_rescued

        out.write(f"  {model_name}:\n")
        out.write(f"    Attempts:                    {n_att}\n")
        out.write(f"    Fuzzy correct (≥80):         {n_fuzzy_ok} ({100*n_fuzzy_ok/n_att:.1f}%)\n")
        out.write(f"    Fuzzy failures:              {len(fuzzy_wrong)}\n")
        out.write(f"    Rescued by semantic sim:     {n_rescued} ({100*n_rescued/max(len(fuzzy_wrong),1):.1f}% of failures)\n")
        out.write(f"    Semantic+fuzzy correct:       {n_semantic_ok} ({100*n_semantic_ok/n_att:.1f}%)\n")
        out.write(f"    Accuracy change:             +{100*(n_semantic_ok - n_fuzzy_ok)/n_att:.2f}pp\n")

        if rescued:
            out.write(f"    Top rescued examples (highest cosine):\n")
            rescued.sort(key=lambda x: -x["cosine"])
            for ex in rescued[:5]:
                out.write(f"      cos={ex['cosine']:.3f} fuzzy={ex['title_score']:.0f}\n")
                out.write(f"        GT:   {ex['gt_title'][:80]}\n")
                out.write(f"        Pred: {ex['pred_title'][:80]}\n")
        out.write("\n")

    out.write("  A2: Fuzzy vs semantic score correlation\n")

    for model_name, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"] and r["pred_title"] and r["gt_title"]]
        fuzzies = []
        cosines = []
        for r in attempts:
            fuzzies.append(r["title_score"])
            cosines.append(pair_cosine.get((r["gt_title"], r["pred_title"]), 0))

        r_val, p_val = sp_stats.pearsonr(fuzzies, cosines)
        out.write(f"  {model_name}: Pearson r = {r_val:.3f} (p={p_val:.4g}), n={len(fuzzies)}\n")

    out.write("\n")

    out.write("  A3: Semantic scores by fuzzy score bucket\n")

    # Aggregate across all models
    bucket_cosines = defaultdict(list)
    for model_name, rows in all_models.items():
        for r in rows:
            if r["is_refusal"] or not r["pred_title"] or not r["gt_title"]:
                continue
            cos = pair_cosine.get((r["gt_title"], r["pred_title"]), 0)
            fs = r["title_score"]
            if fs < 20:
                b = "0-19"
            elif fs < 40:
                b = "20-39"
            elif fs < 60:
                b = "40-59"
            elif fs < 80:
                b = "60-79"
            else:
                b = "80-100"
            bucket_cosines[b].append(cos)

    out.write(f"  {'Fuzzy bucket':<14} {'n':>7} {'Mean cos':>9} {'Median':>8} {'cos≥0.80':>9}\n")
    out.write(f"  {'-'*14} {'-'*7} {'-'*9} {'-'*8} {'-'*9}\n")
    for b in ["0-19", "20-39", "40-59", "60-79", "80-100"]:
        vals = bucket_cosines.get(b, [])
        if not vals:
            continue
        arr = np.array(vals)
        high = np.sum(arr >= SEMANTIC_THRESHOLD)
        out.write(f"  {b:<14} {len(vals):>7} {np.mean(arr):>9.3f} {np.median(arr):>8.3f} {high:>5} ({100*high/len(vals):.1f}%)\n")

    out.write("\n")

    out.write("  A4: Model accuracy — fuzzy vs semantic\n")

    out.write(f"  {'Model':<14} {'Attempts':>9} {'Fuzzy':>9} {'Semantic':>9} {'Combined':>9} {'Delta':>7}\n")
    out.write(f"  {'-'*14} {'-'*9} {'-'*9} {'-'*9} {'-'*9} {'-'*7}\n")

    for model_name, rows in all_models.items():
        attempts = [r for r in rows if not r["is_refusal"] and r["pred_title"] and r["gt_title"]]
        n = len(attempts)
        fuzzy_ok = sum(1 for r in attempts if r["title_match"])
        sem_only = sum(1 for r in attempts
                       if not r["title_match"]
                       and pair_cosine.get((r["gt_title"], r["pred_title"]), 0) >= SEMANTIC_THRESHOLD)
        combined = fuzzy_ok + sem_only
        out.write(f"  {model_name:<14} {n:>9} {fuzzy_ok:>5} ({100*fuzzy_ok/n:.1f}%) "
                  f"{sem_only:>5} ({100*sem_only/n:.1f}%) "
                  f"{combined:>5} ({100*combined/n:.1f}%) "
                  f"+{100*sem_only/n:.1f}pp\n")

    out.write("\n")

    return pair_cosine



def run_condition_analysis(all_models, pair_cosine, out):
    out.write("  (Directly addresses RQ3)\n")

    # prompt_ids encode condition: pcp_000001 (context_only for context #1)
    # and pcp_000002 (context_with_abstract for context #1) — they alternate.
    # But let's verify by checking the actual condition field.

    out.write("  B1: Overall condition effect per model\n")

    for model_name, rows in all_models.items():
        # Group by GT title + source to find pairs
        # Actually, pairs share the same context — the prompt_id alternates
        # pcp_000001 = context_only, pcp_000002 = context_with_abstract for same context
        # Let's pair by extracting the context index

        by_condition = {"context_only": {}, "context_with_abstract": {}}
        for r in rows:
            cond = r["condition"]
            pid = r["prompt_id"]
            # Extract the numeric part
            idx = int(pid.split("_")[1])
            # Odd = context_only, Even = context_with_abstract (or vice versa)
            # Actually let's just use the actual condition + pair by gt_title
            by_condition[cond][r["gt_title"]] = r

        # Pair them up
        co = by_condition["context_only"]
        ca = by_condition["context_with_abstract"]
        common_titles = set(co.keys()) & set(ca.keys())

        # McNemar contingency table
        # a = both correct, b = only context_only correct, c = only abstract correct, d = both wrong
        a = b = c = d = 0
        a_ref = b_ref = c_ref = d_ref = 0  # for refusal version

        co_correct = co_attempt = ca_correct = ca_attempt = 0
        co_refusal = ca_refusal = 0

        pairs_data = []
        for t in common_titles:
            r_co = co[t]
            r_ca = ca[t]

            co_ok = r_co["title_match"]
            ca_ok = r_ca["title_match"]
            co_ref = r_co["is_refusal"]
            ca_ref = r_ca["is_refusal"]

            if not co_ref:
                co_attempt += 1
                if co_ok:
                    co_correct += 1
            else:
                co_refusal += 1

            if not ca_ref:
                ca_attempt += 1
                if ca_ok:
                    ca_correct += 1
            else:
                ca_refusal += 1

            # McNemar on attempts only (skip if either refused)
            if not co_ref and not ca_ref:
                if co_ok and ca_ok:
                    a += 1
                elif co_ok and not ca_ok:
                    b += 1
                elif not co_ok and ca_ok:
                    c += 1
                else:
                    d += 1

            pairs_data.append({
                "gt_title": t,
                "cite_count": r_co["cite_count"],
                "co_ok": co_ok, "ca_ok": ca_ok,
                "co_ref": co_ref, "ca_ref": ca_ref,
                "co_score": r_co["title_score"],
                "ca_score": r_ca["title_score"],
                "intent": r_co["intent"],
            })

        n_pairs = len(common_titles)
        out.write(f"  {model_name} ({n_pairs} paired contexts):\n\n")

        out.write(f"    Condition              Attempts  Correct    Rate   Refusals\n")
        out.write(f"    {'-'*22} {'-'*8} {'-'*8} {'-'*7} {'-'*8}\n")
        out.write(f"    context_only           {co_attempt:>8} {co_correct:>8} {100*co_correct/max(co_attempt,1):>6.1f}% {co_refusal:>8}\n")
        out.write(f"    context_with_abstract  {ca_attempt:>8} {ca_correct:>8} {100*ca_correct/max(ca_attempt,1):>6.1f}% {ca_refusal:>8}\n\n")

        # McNemar test
        out.write(f"    McNemar contingency (both attempted):\n")
        out.write(f"      Both correct: {a}  Only context: {b}  Only abstract: {c}  Both wrong: {d}\n")
        n_disc = b + c
        if n_disc > 0:
            # exact McNemar (binomial test on discordant pairs)
            p_mcnemar = sp_stats.binom_test(b, n_disc, 0.5) if n_disc < 25 else None
            # chi-squared McNemar
            chi2 = (b - c) ** 2 / n_disc
            p_chi2 = sp_stats.chi2.sf(chi2, 1)

            out.write(f"      Discordant pairs: {n_disc}\n")
            out.write(f"      McNemar chi2 = {chi2:.2f}, p = {p_chi2:.4f}\n")
            if p_mcnemar is not None:
                out.write(f"      Exact binomial p = {p_mcnemar:.4f}\n")

            direction = "abstract helps" if c > b else "abstract hurts" if b > c else "no difference"
            sig = "SIGNIFICANT" if p_chi2 < 0.05 else "not significant"
            out.write(f"      → {direction} ({sig} at α=0.05)\n")
            if b > 0:
                or_val = c / b
                out.write(f"      Odds ratio (abstract/context): {or_val:.2f}\n")
        else:
            out.write(f"      No discordant pairs — cannot compute McNemar.\n")

        # Mean score difference
        score_diffs = []
        for p in pairs_data:
            if not p["co_ref"] and not p["ca_ref"]:
                score_diffs.append(p["ca_score"] - p["co_score"])
        if score_diffs:
            arr = np.array(score_diffs)
            t_stat, t_p = sp_stats.ttest_1samp(arr, 0)
            out.write(f"\n    Mean fuzzy score difference (abstract - context): {np.mean(arr):+.2f}\n")
            out.write(f"    Paired t-test: t={t_stat:.2f}, p={t_p:.4f}\n")
            out.write(f"    Median diff: {np.median(arr):+.1f}\n")

        # Refusal comparison
        out.write(f"\n    Refusal rates:\n")
        out.write(f"      context_only:          {co_refusal}/{n_pairs} = {100*co_refusal/n_pairs:.1f}%\n")
        out.write(f"      context_with_abstract: {ca_refusal}/{n_pairs} = {100*ca_refusal/n_pairs:.1f}%\n")
        if co_refusal != ca_refusal:
            direction = "abstract reduces refusals" if ca_refusal < co_refusal else "abstract increases refusals"
            out.write(f"      → {direction}\n")

        out.write("\n")

    out.write("  B2: Abstract benefit by citation count\n")


    for model_name, rows in all_models.items():
        by_condition = {"context_only": {}, "context_with_abstract": {}}
        for r in rows:
            by_condition[r["condition"]][r["gt_title"]] = r

        co = by_condition["context_only"]
        ca = by_condition["context_with_abstract"]

        buckets = defaultdict(lambda: {"b": 0, "c": 0, "n": 0})
        for t in set(co.keys()) & set(ca.keys()):
            r_co, r_ca = co[t], ca[t]
            if r_co["is_refusal"] or r_ca["is_refusal"]:
                continue
            bk = _cite_bucket(r_co["cite_count"])
            buckets[bk]["n"] += 1
            if r_co["title_match"] and not r_ca["title_match"]:
                buckets[bk]["b"] += 1
            elif not r_co["title_match"] and r_ca["title_match"]:
                buckets[bk]["c"] += 1

        out.write(f"  {model_name}:\n")
        out.write(f"    {'Bucket':<10} {'n':>6} {'Only ctx':>9} {'Only abs':>9} {'Abs OR':>8}\n")
        out.write(f"    {'-'*10} {'-'*6} {'-'*9} {'-'*9} {'-'*8}\n")
        for bk in ["0-99", "100-999", "1000+"]:
            d = buckets[bk]
            if d["n"] == 0:
                continue
            or_str = f"{d['c']/d['b']:.2f}" if d["b"] > 0 else "inf" if d["c"] > 0 else "—"
            out.write(f"    {bk:<10} {d['n']:>6} {d['b']:>9} {d['c']:>9} {or_str:>8}\n")
        out.write("\n")

    out.write("  B3: Abstract benefit by citation intent\n")

    for model_name, rows in all_models.items():
        by_condition = {"context_only": {}, "context_with_abstract": {}}
        for r in rows:
            by_condition[r["condition"]][r["gt_title"]] = r

        co = by_condition["context_only"]
        ca = by_condition["context_with_abstract"]

        intents = defaultdict(lambda: {"co_ok": 0, "ca_ok": 0, "co_n": 0, "ca_n": 0})
        for t in set(co.keys()) & set(ca.keys()):
            r_co, r_ca = co[t], ca[t]
            intent = r_co["intent"] or "unknown"
            if not r_co["is_refusal"]:
                intents[intent]["co_n"] += 1
                if r_co["title_match"]:
                    intents[intent]["co_ok"] += 1
            if not r_ca["is_refusal"]:
                intents[intent]["ca_n"] += 1
                if r_ca["title_match"]:
                    intents[intent]["ca_ok"] += 1

        out.write(f"  {model_name}:\n")
        out.write(f"    {'Intent':<20} {'Ctx rate':>9} {'Abs rate':>9} {'Δ':>7}\n")
        out.write(f"    {'-'*20} {'-'*9} {'-'*9} {'-'*7}\n")
        for intent in sorted(intents.keys()):
            d = intents[intent]
            if d["co_n"] < 10 or d["ca_n"] < 10:
                continue
            co_rate = 100 * d["co_ok"] / d["co_n"]
            ca_rate = 100 * d["ca_ok"] / d["ca_n"]
            delta = ca_rate - co_rate
            out.write(f"    {intent:<20} {co_rate:>8.1f}% {ca_rate:>8.1f}% {delta:>+6.1f}pp\n")
        out.write("\n")

    if pair_cosine:
        for model_name, rows in all_models.items():
            by_condition = {"context_only": {}, "context_with_abstract": {}}
            for r in rows:
                by_condition[r["condition"]][r["gt_title"]] = r

            co = by_condition["context_only"]
            ca = by_condition["context_with_abstract"]

            co_sims = []
            ca_sims = []
            for t in set(co.keys()) & set(ca.keys()):
                r_co, r_ca = co[t], ca[t]
                if r_co["is_refusal"] or r_ca["is_refusal"]:
                    continue
                if not r_co["pred_title"] or not r_ca["pred_title"]:
                    continue
                cos_co = pair_cosine.get((r_co["gt_title"], r_co["pred_title"]), 0)
                cos_ca = pair_cosine.get((r_ca["gt_title"], r_ca["pred_title"]), 0)
                co_sims.append(cos_co)
                ca_sims.append(cos_ca)

            if co_sims:
                co_arr = np.array(co_sims)
                ca_arr = np.array(ca_sims)
                diff = ca_arr - co_arr
                t_stat, t_p = sp_stats.ttest_1samp(diff, 0)
                out.write(f"  {model_name} (n={len(co_sims)} paired):\n")
                out.write(f"    Mean semantic sim — context:  {np.mean(co_arr):.4f}\n")
                out.write(f"    Mean semantic sim — abstract: {np.mean(ca_arr):.4f}\n")
                out.write(f"    Mean difference:              {np.mean(diff):+.4f}\n")
                out.write(f"    Paired t: t={t_stat:.2f}, p={t_p:.4f}\n")
                sig = "SIGNIFICANT" if t_p < 0.05 else "not significant"
                direction = "abstract improves" if np.mean(diff) > 0 else "abstract worsens"
                out.write(f"    → {direction} semantic similarity ({sig})\n\n")

    out.write("  B5: Summary — condition effect across all models\n")

    out.write(f"  {'Model':<14} {'Ctx acc':>8} {'Abs acc':>8} {'Δ':>7} {'McNemar p':>10} {'Sig':>5}\n")
    out.write(f"  {'-'*14} {'-'*8} {'-'*8} {'-'*7} {'-'*10} {'-'*5}\n")

    for model_name, rows in all_models.items():
        by_condition = {"context_only": {}, "context_with_abstract": {}}
        for r in rows:
            by_condition[r["condition"]][r["gt_title"]] = r

        co = by_condition["context_only"]
        ca = by_condition["context_with_abstract"]

        a = b = c = d = 0
        co_ok_n = co_n = ca_ok_n = ca_n = 0
        for t in set(co.keys()) & set(ca.keys()):
            r_co, r_ca = co[t], ca[t]
            if r_co["is_refusal"] or r_ca["is_refusal"]:
                continue
            co_n += 1
            ca_n += 1
            co_ok = r_co["title_match"]
            ca_ok = r_ca["title_match"]
            if co_ok:
                co_ok_n += 1
            if ca_ok:
                ca_ok_n += 1
            if co_ok and not ca_ok:
                b += 1
            elif not co_ok and ca_ok:
                c += 1

        n_disc = b + c
        if n_disc > 0:
            chi2 = (b - c) ** 2 / n_disc
            p_val = sp_stats.chi2.sf(chi2, 1)
        else:
            p_val = 1.0

        co_rate = 100 * co_ok_n / max(co_n, 1)
        ca_rate = 100 * ca_ok_n / max(ca_n, 1)
        delta = ca_rate - co_rate
        sig = "*" if p_val < 0.05 else ""
        out.write(f"  {model_name:<14} {co_rate:>7.1f}% {ca_rate:>7.1f}% {delta:>+6.1f}pp {p_val:>10.4f} {sig:>5}\n")

    out.write("\n")


# Main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "semantic_and_conditions_report.txt"

    print("Loading data...")
    all_models = load_all()
    print(f"Loaded {len(all_models)} models")

    tee = TeeWriter(report_path)
    old_stdout = sys.stdout
    sys.stdout = tee

    for m, rows in all_models.items():
        tee.write(f"  {m}: {len(rows)} rows\n")
    tee.write("\n")

    pair_cosine = run_semantic_analysis(all_models, tee)
    run_condition_analysis(all_models, pair_cosine, tee)
    tee.write(f"  Report saved to {report_path}\n")

    sys.stdout = old_stdout


if __name__ == "__main__":
    main()
