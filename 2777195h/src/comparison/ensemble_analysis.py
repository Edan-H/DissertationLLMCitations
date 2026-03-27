"""Ensemble analysis for V3 citation-context-prediction experiment."""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from context_prediction import (
    CITE_BUCKET_ORDER,
    TeeWriter,
    fmt_pct,
    fmt_rate_ci,
    load_and_enrich,
    wilson_ci,
)
from compare_models_v3 import _cohens_kappa, load_models


def section_overview(models: dict[str, list[dict]]) -> None:
    """1. Overview — models loaded, prompt counts, individual title-match rates."""
    print(f"\n  Models: {len(models)}")
    names = list(models.keys())
    cw = max(len(n) for n in names) + 2
    print(f"\n  {'Model':<{cw}} {'Prompts':>8} {'Title Match':>28}")
    print(f"  {'-'*cw} {'-'*8} {'-'*28}")
    for name in names:
        rows = models[name]
        n = len(rows)
        k = sum(1 for r in rows if r["title_match"])
        print(f"  {name:<{cw}} {n:>8} {fmt_rate_ci(k, n):>28}")
    print()


def _build_pid_maps(models: dict[str, list[dict]]) -> tuple[list[str], list[str], dict[str, dict[str, dict]]]:
    """Build prompt_id → row maps. Returns (names, common_pids, {model: {pid: row}})."""
    names = list(models.keys())
    pid_maps: dict[str, dict[str, dict]] = {}
    for name in names:
        pid_maps[name] = {r["prompt_id"]: r for r in models[name]}
    common = set(pid_maps[names[0]].keys())
    for name in names[1:]:
        common &= set(pid_maps[name].keys())
    return names, sorted(common), pid_maps


def section_oracle(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    """2. Oracle ensemble — correct if ANY model got it right."""
    print(" ORACLE ENSEMBLE (correct if ANY model matches)")
    n = len(common_pids)
    oracle_k = 0
    for pid in common_pids:
        if any(pid_maps[name][pid]["title_match"] for name in names):
            oracle_k += 1
    print(f"\n  Common prompts: {n}")
    print(f"  Oracle correct: {oracle_k}/{n} = {fmt_rate_ci(oracle_k, n)}")
    # Compare to best individual
    best_name, best_k = "", 0
    for name in names:
        k = sum(1 for pid in common_pids if pid_maps[name][pid]["title_match"])
        if k > best_k:
            best_name, best_k = name, k
    print(f"  Best individual: {best_name} = {fmt_rate_ci(best_k, n)}")
    lift = (oracle_k - best_k) / best_k * 100 if best_k else 0
    print(f"  Oracle lift over best: +{oracle_k - best_k} prompts ({lift:+.1f}%)")
    print()


def section_majority_vote(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    print("MAJORITY VOTE ENSEMBLE")
    n = len(common_pids)
    k_models = len(names)
    threshold = (k_models // 2) + 1  # strict majority
    vote_k = 0
    for pid in common_pids:
        correct_count = sum(1 for name in names if pid_maps[name][pid]["title_match"])
        if correct_count >= threshold:
            vote_k += 1
    print(f"\n  Voting threshold: ≥{threshold}/{k_models} models must agree")
    print(f"  Majority-vote correct: {vote_k}/{n} = {fmt_rate_ci(vote_k, n)}")
    # Also show ≥2 threshold if k_models > 3
    if k_models > 3:
        vote_2 = sum(1 for pid in common_pids
                     if sum(1 for name in names if pid_maps[name][pid]["title_match"]) >= 2)
        print(f"  ≥2 models correct:     {vote_2}/{n} = {fmt_rate_ci(vote_2, n)}")
    print()


def section_unique_contributions(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    print("UNIQUE CONTRIBUTIONS (only this model correct)")
    n = len(common_pids)
    cw = max(len(name) for name in names) + 2
    print(f"\n  {'Model':<{cw}} {'Unique':>7} {'% of total':>11}")
    print(f"  {'-'*cw} {'-'*7} {'-'*11}")
    for name in names:
        unique = 0
        for pid in common_pids:
            matches = [pid_maps[m][pid]["title_match"] for m in names]
            if pid_maps[name][pid]["title_match"] and sum(matches) == 1:
                unique += 1
        print(f"  {name:<{cw}} {unique:>7} {fmt_pct(unique, n):>11}")
    print()


def section_nway_overlap(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    print("  5. N-WAY OVERLAP")
    n = len(common_pids)
    k_models = len(names)

    counts = Counter()
    for pid in common_pids:
        num_correct = sum(1 for name in names if pid_maps[name][pid]["title_match"])
        counts[num_correct] += 1

    print(f"\n  {'Models correct':>15} {'Count':>7} {'%':>8} {'Cumul%':>8}")
    print(f"  {'-'*15} {'-'*7} {'-'*8} {'-'*8}")
    cumul = 0
    for i in range(k_models + 1):
        c = counts.get(i, 0)
        cumul += c
        label = f"{i}/{k_models}"
        if i == 0:
            label += " (none)"
        elif i == k_models:
            label += " (all)"
        print(f"  {label:>15} {c:>7} {fmt_pct(c, n):>8} {fmt_pct(cumul, n):>8}")
    print()


def section_fame_stratification(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    print("  6. FAME STRATIFICATION (oracle & majority vote by citation bucket)")
    k_models = len(names)
    threshold = (k_models // 2) + 1

    # Group by citation bucket
    bucket_pids: dict[str, list[str]] = defaultdict(list)
    for pid in common_pids:
        row = pid_maps[names[0]][pid]
        bucket_pids[row["citation_bucket"]].append(pid)

    cw = 12
    print(f"\n  {'Bucket':<{cw}} {'n':>5} {'Oracle':>24} {'Vote≥{}'.format(threshold):>24}")
    print(f"  {'-'*cw} {'-'*5} {'-'*24} {'-'*24}")

    for bucket in CITE_BUCKET_ORDER:
        pids = bucket_pids.get(bucket, [])
        n_b = len(pids)
        if n_b == 0:
            continue
        oracle_k = sum(1 for pid in pids if any(pid_maps[name][pid]["title_match"] for name in names))
        vote_k = sum(1 for pid in pids
                     if sum(1 for name in names if pid_maps[name][pid]["title_match"]) >= threshold)
        print(f"  {bucket:<{cw}} {n_b:>5} {fmt_rate_ci(oracle_k, n_b):>24} {fmt_rate_ci(vote_k, n_b):>24}")
    print()


def section_condition_stratification(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    conditions = ["context_only", "context_with_abstract"]
    cw = 24
    print(f"\n  {'Condition':<{cw}} {'n':>5} {'Oracle':>24} {'Best individual':>24}")
    print(f"  {'-'*cw} {'-'*5} {'-'*24} {'-'*24}")

    for cond in conditions:
        cond_pids = [pid for pid in common_pids if pid_maps[names[0]][pid]["condition"] == cond]
        n_c = len(cond_pids)
        if n_c == 0:
            continue
        oracle_k = sum(1 for pid in cond_pids if any(pid_maps[name][pid]["title_match"] for name in names))
        # Best individual for this condition
        best_k = 0
        for name in names:
            k = sum(1 for pid in cond_pids if pid_maps[name][pid]["title_match"])
            if k > best_k:
                best_k = k
        print(f"  {cond:<{cw}} {n_c:>5} {fmt_rate_ci(oracle_k, n_c):>24} {fmt_rate_ci(best_k, n_c):>24}")
    print()


def section_complementarity(names: list[str], common_pids: list[str], pid_maps: dict[str, dict[str, dict]]) -> None:
    """8. Complementarity ratio — union / intersection of successes."""

    n = len(common_pids)
    # Union = oracle (any correct)
    union = set()
    intersection = None
    for name in names:
        correct_set = {pid for pid in common_pids if pid_maps[name][pid]["title_match"]}
        union |= correct_set
        if intersection is None:
            intersection = correct_set.copy()
        else:
            intersection &= correct_set

    n_union = len(union)
    n_inter = len(intersection) if intersection else 0

    print(f"\n  Union (any model correct):      {n_union}/{n} = {fmt_pct(n_union, n)}")
    print(f"  Intersection (all correct):     {n_inter}/{n} = {fmt_pct(n_inter, n)}")
    if n_inter > 0:
        ratio = n_union / n_inter
        print(f"  Complementarity ratio (U/I):    {ratio:.2f}")
    else:
        print(f"  Complementarity ratio (U/I):    ∞ (no prompts correct by all models)")

    # Pairwise Cohen's kappa
    if len(names) >= 2:
        print(f"\n  Pairwise Cohen's kappa (title_match):")
        cw = max(len(n) for n in names) + 2
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_arr = np.array([pid_maps[names[i]][pid]["title_match"] for pid in common_pids])
                b_arr = np.array([pid_maps[names[j]][pid]["title_match"] for pid in common_pids])
                kappa = _cohens_kappa(a_arr, b_arr)
                print(f"    {names[i]} vs {names[j]}: κ = {kappa:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ensemble analysis for V3 citation-context-prediction"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--generations", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results_v3_ensemble"))
    args = parser.parse_args()

    if len(args.generations) < 2:
        parser.error("Need at least 2 generation files for ensemble analysis")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tee = TeeWriter(args.out_dir / "ensemble_report.txt")
    old_stdout = sys.stdout
    sys.stdout = tee

    try:
        models = load_models(args.data_dir, args.papers, args.generations)
        if len(models) < 2:
            print("ERROR: Could not load at least 2 models. Exiting.", file=sys.stderr)
            sys.exit(1)

        names, common_pids, pid_maps = _build_pid_maps(models)
        print(f"  Common prompt IDs across all models: {len(common_pids)}\n")

        section_overview(models)
        section_oracle(names, common_pids, pid_maps)
        section_majority_vote(names, common_pids, pid_maps)
        section_unique_contributions(names, common_pids, pid_maps)
        section_nway_overlap(names, common_pids, pid_maps)
        section_fame_stratification(names, common_pids, pid_maps)
        section_condition_stratification(names, common_pids, pid_maps)
        section_complementarity(names, common_pids, pid_maps)

    finally:
        sys.stdout = old_stdout
        tee.close()
        print(f"Report saved to {args.out_dir / 'ensemble_report.txt'}")

if __name__ == "__main__":
    main()
