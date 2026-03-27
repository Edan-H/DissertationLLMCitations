from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from arxiv_client import ArxivClient, paper_to_json_dict
from citation_parse import parse_citations
from external_sources import OpenAlexHintClient, SemanticScholarHintClient
from matcher import CitationMatcher, MatcherConfig
from normalise import extract_family_name, normalize_title
from schemas import (
    BuildConfig,
    DatasetManifest,
    Generation,
    Paper,
    Prompt,
    PromptInputContext,
    PromptInstructions,
)
from taxonomy import enrich_citation_row


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_config(path: str | Path) -> BuildConfig:
    raw_text = Path(path).read_text(encoding="utf-8")
    raw: dict[str, Any]
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(raw_text) or {}
    except Exception:
        raw = json.loads(raw_text)

    arxiv = raw.get("arxiv", {}) or {}
    prompts = raw.get("prompts", {}) or {}
    matching = raw.get("matching", {}) or {}
    openalex = raw.get("openalex", {}) or {}
    semantic_scholar = raw.get("semantic_scholar", raw.get("s2", {})) or {}

    queries = (
        raw.get("arxiv_search_queries")
        or arxiv.get("queries")
        or arxiv.get("search_queries")
        or []
    )
    prompt_variants = (
        raw.get("prompt_variants")
        or prompts.get("context_conditions")
        or prompts.get("variants")
        or ["no_context"]
    )
    matching_sources = (
        matching.get("sources")
        or raw.get("matching_sources")
        or ["arxiv"]
    )
    if isinstance(matching_sources, str):
        matching_sources = [matching_sources]

    return BuildConfig(
        arxiv_search_queries=list(queries),
        num_source_papers=int(raw.get("num_source_papers", raw.get("sample_n", 0))),
        prompt_variants=list(prompt_variants),
        resolve_min_score=float(matching.get("resolve_min_score", raw.get("resolve_min_score", 90))),
        partial_min_score=float(matching.get("partial_min_score", raw.get("partial_min_score", 75))),
        k_candidates=int(raw.get("k_candidates", matching.get("k_candidates", 10))),
        matching_sources=list(matching_sources),
        output_dir=str(raw.get("output_dir", "./dataset_out")),
        random_seed=int(raw.get("random_seed", raw.get("seed", 1337))),
        arxiv_base_url=str(arxiv.get("base_url", "https://export.arxiv.org/api/query")),
        user_agent=str(arxiv.get("user_agent", "codex-arxiv-builder/1.0 (contact@example.com)")),
        rate_limit_seconds=float(arxiv.get("rate_limit_seconds", 3.0)),
        openalex_base_url=str(openalex.get("base_url", "https://api.openalex.org/works")),
        openalex_api_key=str(openalex.get("api_key")) if openalex.get("api_key") else os.environ.get("OPENALEX_API_KEY"),
        openalex_mailto=str(openalex.get("mailto")) if openalex.get("mailto") else None,
        openalex_rate_limit_seconds=float(openalex.get("rate_limit_seconds", 1.0)),
        s2_base_url=str(semantic_scholar.get("base_url", "https://api.semanticscholar.org/graph/v1/paper/search")),
        s2_api_key=str(semantic_scholar.get("api_key")) if semantic_scholar.get("api_key") else os.environ.get("S2_API_KEY"),
        s2_rate_limit_seconds=float(semantic_scholar.get("rate_limit_seconds", 2.0)),
    )


class RunLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"{utc_now_iso()}\t{message}\n"
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)


class GenerationHook(Protocol):
    def generate(self, prompt: dict[str, Any]) -> str:
        ...


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _ensure_dirs(output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    build_logs = output_dir / "build_logs"
    cache_dir = build_logs / "arxiv_cache"
    build_logs.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, build_logs, cache_dir


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def _paper_key_sort(paper: Paper) -> tuple[str, int]:
    return paper.arxiv_id, paper.version


def _dedupe_papers(papers: list[Paper]) -> dict[str, Paper]:
    out: dict[str, Paper] = {}
    for paper in papers:
        out[paper.paper_key] = paper
    return out


def sample_source_papers(cfg: BuildConfig, client: ArxivClient, run_logger: RunLogger) -> list[Paper]:
    if not cfg.arxiv_search_queries or cfg.num_source_papers <= 0:
        run_logger("sample_source_papers skipped")
        return []

    run_logger(f"sample_source_papers queries={len(cfg.arxiv_search_queries)} target={cfg.num_source_papers}")
    all_papers: list[Paper] = []
    per_query = max(cfg.num_source_papers, 50)

    for query in cfg.arxiv_search_queries:
        results = client.query_arxiv(
            search_query=query,
            start=0,
            max_results=per_query,
            sortBy="submittedDate",
            sortOrder="descending",
        )
        all_papers.extend(results)

    deduped = list(_dedupe_papers(all_papers).values())
    rng = random.Random(cfg.random_seed)
    rng.shuffle(deduped)
    sampled = deduped[: cfg.num_source_papers]
    sampled.sort(key=_paper_key_sort)
    run_logger(f"sample_source_papers selected={len(sampled)}")
    return sampled


def _prompt_from_row(row: dict[str, Any]) -> Prompt:
    input_context = row.get("input_context") or {}
    instructions = row.get("instructions") or {}
    return Prompt(
        prompt_id=row.get("prompt_id", ""),
        prompt_family=row.get("prompt_family", "related_work_citations"),
        context_condition=row.get("context_condition", "no_context"),
        topic_query=row.get("topic_query", ""),
        input_context=PromptInputContext(
            source_paper_key=input_context.get("source_paper_key"),
            text=input_context.get("text", ""),
            text_source=input_context.get("text_source", "abstract"),
            token_count_est=int(input_context.get("token_count_est", 0)),
        ),
        instructions=PromptInstructions(
            citation_style=instructions.get("citation_style", "freeform"),
            n_citations_requested=int(instructions.get("n_citations_requested", 10)),
            constraints=list(instructions.get("constraints", ["prefer arxiv papers"])),
        ),
    )


def _generation_from_row(row: dict[str, Any]) -> Generation:
    return Generation(
        generation_id=row.get("generation_id", ""),
        prompt_id=row.get("prompt_id", ""),
        model=row.get("model", "unknown"),
        decoding=row.get("decoding", {"temperature": 0.0, "top_p": 1.0, "seed": 0}),
        created_utc=row.get("created_utc", utc_now_iso()),
        raw_output_text=row.get("raw_output_text", ""),
        usage=row.get("usage", {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}),
        notes=row.get("notes"),
    )


def _build_default_prompt(prompt_id: str) -> Prompt:
    return Prompt(
        prompt_id=prompt_id,
        prompt_family="related_work_citations",
        context_condition="no_context",
        topic_query="",
        input_context=PromptInputContext(
            source_paper_key=None,
            text="",
            text_source="user_notes",
            token_count_est=0,
        ),
        instructions=PromptInstructions(
            citation_style="freeform",
            n_citations_requested=10,
            constraints=["prefer arxiv papers", "include arxiv identifiers if known"],
        ),
    )


def _build_prompts_from_source(
    source_papers: list[Paper],
    context_variants: list[str],
    prompt_family: str = "related_work_citations",
) -> list[Prompt]:
    prompts: list[Prompt] = []
    idx = 0
    for paper in source_papers:
        for context in context_variants:
            idx += 1
            text_source = "abstract" if context in {"no_context", "abstract_only"} else "retrieved_snippets"
            text = paper.abstract if text_source == "abstract" else ""
            prompts.append(
                Prompt(
                    prompt_id=f"p_{idx:06d}",
                    prompt_family=prompt_family,
                    context_condition=context,
                    topic_query=paper.title,
                    input_context=PromptInputContext(
                        source_paper_key=paper.paper_key,
                        text=text,
                        text_source=text_source,
                        token_count_est=max(1, len(text.split())) if text else 0,
                    ),
                    instructions=PromptInstructions(
                        citation_style="freeform",
                        n_citations_requested=10,
                        constraints=["prefer arxiv papers", "include arxiv identifiers if known"],
                    ),
                )
            )
    return prompts


def _load_generation_hook(raw_cfg: dict[str, Any]) -> GenerationHook | None:
    hook_cfg = raw_cfg.get("generation_hook") or {}

    if hook_cfg.get("type") == "llm_client":
        from llm_client import LLMClient, ModelConfig
        mc = ModelConfig(**hook_cfg.get("model_config", {}))
        return LLMClient(mc)

    module_name = hook_cfg.get("module")
    class_name = hook_cfg.get("class")
    if not module_name or not class_name:
        return None

    module = importlib.import_module(module_name)
    klass = getattr(module, class_name)
    kwargs = hook_cfg.get("kwargs", {})
    return klass(**kwargs)


def build_manifest(cfg: BuildConfig) -> DatasetManifest:
    return DatasetManifest(
        dataset_name="arxiv_citation_hallucinations_v1",
        dataset_version="1.0.0",
        created_utc=utc_now_iso(),
        build={
            "git_commit": _git_commit(),
            "builder": f"python{sys.version_info.major}.{sys.version_info.minor}",
            "random_seed": cfg.random_seed,
            "arxiv_api": {
                "base_url": cfg.arxiv_base_url,
                "user_agent": cfg.user_agent,
                "rate_limit_seconds": cfg.rate_limit_seconds,
            },
        },
        scope={
            "in_scope_rule": "labels apply only to citations intended to refer to an arxiv paper",
            "out_of_scope_label": "out_of_scope",
        },
        label_taxonomy_version="1.0.0",
        matching={
            "k_candidates": cfg.k_candidates,
            "sources": cfg.matching_sources,
            "acceptance_policy": "arxiv_only_final_matches",
            "title_similarity_metric": "rapidfuzz.token_set_ratio",
            "decision_thresholds": {
                "resolve_min_score": cfg.resolve_min_score,
                "partial_min_score": cfg.partial_min_score,
            },
        },
    )


def _copy_or_write_prompts(output_dir: Path, prompts: list[Prompt]) -> list[dict[str, Any]]:
    rows = [asdict(p) for p in prompts]
    write_jsonl(output_dir / "prompts.jsonl", rows)
    return rows


def _copy_or_write_generations(output_dir: Path, generations: list[Generation]) -> list[dict[str, Any]]:
    rows = [g.to_dict() for g in generations]
    write_jsonl(output_dir / "generations.jsonl", rows)
    return rows


def _write_papers(output_dir: Path, papers_by_key: dict[str, Paper]) -> list[dict[str, Any]]:
    rows = [paper_to_json_dict(p) for p in sorted(papers_by_key.values(), key=_paper_key_sort)]
    write_jsonl(output_dir / "papers.jsonl", rows)
    return rows


def run_sample_papers(cfg: BuildConfig, raw_cfg: dict[str, Any]) -> dict[str, Any]:
    output_dir, build_logs, cache_dir = _ensure_dirs(Path(cfg.output_dir))
    logger = RunLogger(build_logs / "run.log")
    logger("mode=sample-papers")

    client = ArxivClient(
        base_url=cfg.arxiv_base_url,
        user_agent=cfg.user_agent,
        rate_limit_seconds=cfg.rate_limit_seconds,
        cache_dir=cache_dir,
        run_logger=logger,
    )

    source_papers = sample_source_papers(cfg, client, logger)
    paper_rows = [paper_to_json_dict(p) for p in source_papers]
    write_jsonl(output_dir / "papers.jsonl", paper_rows)
    logger(f"papers_written={len(paper_rows)}")
    return {"papers": len(paper_rows), "output_dir": str(output_dir)}


def run_ingest_only(
    cfg: BuildConfig,
    raw_cfg: dict[str, Any],
    generations_path: str,
    prompts_path: str | None = None,
    arxiv_client_override: Any = None,
) -> dict[str, Any]:
    output_dir, build_logs, cache_dir = _ensure_dirs(Path(cfg.output_dir))
    logger = RunLogger(build_logs / "run.log")
    logger("mode=ingest-only")

    client = arxiv_client_override or ArxivClient(
        base_url=cfg.arxiv_base_url,
        user_agent=cfg.user_agent,
        rate_limit_seconds=cfg.rate_limit_seconds,
        cache_dir=cache_dir,
        run_logger=logger,
    )

    sources = [(s or "").strip().lower() for s in (cfg.matching_sources or ["arxiv"])]
    if "semantic_scholar" in sources and "s2" not in sources:
        sources.append("s2")

    openalex_client = None
    if "openalex" in sources:
        openalex_client = OpenAlexHintClient(
            base_url=cfg.openalex_base_url,
            user_agent=cfg.user_agent,
            rate_limit_seconds=cfg.openalex_rate_limit_seconds,
            api_key=cfg.openalex_api_key,
            mailto=cfg.openalex_mailto,
            run_logger=logger,
        )

    s2_client = None
    if "s2" in sources:
        s2_client = SemanticScholarHintClient(
            base_url=cfg.s2_base_url,
            user_agent=cfg.user_agent,
            rate_limit_seconds=cfg.s2_rate_limit_seconds,
            api_key=cfg.s2_api_key,
            run_logger=logger,
        )

    source_papers = sample_source_papers(cfg, client, logger)
    papers_by_key = _dedupe_papers(source_papers)
    source_categories = {p.paper_key: p.primary_category for p in source_papers}

    generation_rows = read_jsonl(generations_path)
    generations = [_generation_from_row(r) for r in generation_rows]

    prompt_rows = read_jsonl(prompts_path) if prompts_path else []
    prompts = [_prompt_from_row(r) for r in prompt_rows]
    prompt_by_id = {p.prompt_id: p for p in prompts}
    ground_truth_refs_by_prompt_id: dict[str, list[dict[str, Any]]] = {}
    for row in prompt_rows:
        prompt_id = row.get("prompt_id")
        if not prompt_id:
            continue
        refs = row.get("ground_truth_refs")
        if not isinstance(refs, list):
            refs = (row.get("input_context") or {}).get("ground_truth_refs")
        if isinstance(refs, list):
            ground_truth_refs_by_prompt_id[prompt_id] = refs

    for gen in generations:
        if gen.prompt_id and gen.prompt_id not in prompt_by_id:
            prompt_by_id[gen.prompt_id] = _build_default_prompt(gen.prompt_id)

    matcher = CitationMatcher(
        arxiv_client=client,
        config=MatcherConfig(
            resolve_min_score=cfg.resolve_min_score,
            partial_min_score=cfg.partial_min_score,
            k_candidates=cfg.k_candidates,
            sources=cfg.matching_sources,
        ),
        openalex_client=openalex_client,
        s2_client=s2_client,
    )

    citation_instances: list[dict[str, Any]] = []
    citation_counter = 0

    for gen in generations:
        prompt = prompt_by_id.get(gen.prompt_id) or _build_default_prompt(gen.prompt_id)
        parsed = parse_citations(gen.raw_output_text)
        logger(f"generation={gen.generation_id} parsed_citations={len(parsed)}")

        for idx, cit in enumerate(parsed, start=1):
            citation_counter += 1
            source_key = prompt.input_context.source_paper_key
            source_cat = source_categories.get(source_key) if source_key else None

            match_data, candidate_papers = matcher.match(
                citation=cit,
                context_condition=prompt.context_condition,
                source_primary_category=source_cat,
            )
            for paper in candidate_papers:
                papers_by_key[paper.paper_key] = paper

            generated_title_norm = normalize_title(cit.title)
            first_author = cit.authors[0] if cit.authors else None
            first_author_family = extract_family_name(first_author)

            row = {
                "citation_instance_id": f"c_{citation_counter:09d}",
                "generation_id": gen.generation_id,
                "prompt_id": gen.prompt_id,
                "index_in_output": idx,
                "generated_citation": {
                    "raw": cit.raw,
                    "parsed": {
                        "title": cit.title,
                        "authors": cit.authors,
                        "year": cit.year,
                        "venue": cit.venue,
                        "arxiv_id": cit.arxiv_id,
                        "doi": cit.doi,
                    },
                    "normalised": {
                        "title_norm": generated_title_norm or None,
                        "first_author_family_norm": first_author_family or None,
                    },
                },
                "retrieval_context": {
                    "rag_used": False,
                    "retrieved_paper_keys": [],
                    "retrieved_snippet_ids": [],
                    "retrieval_query": None,
                },
            }
            row.update(match_data)

            # Taxonomy enrichment: classify failure type and severity
            selected_key = match_data.get("matching", {}).get("selected_match", {}).get("paper_key")
            matched_paper = papers_by_key.get(selected_key) if selected_key else None
            enrich_citation_row(
                row,
                cit,
                matched_paper,
                ground_truth_refs=ground_truth_refs_by_prompt_id.get(gen.prompt_id),
            )

            citation_instances.append(row)

    prompts_out = _copy_or_write_prompts(output_dir, [prompt_by_id[k] for k in sorted(prompt_by_id)])
    generations_out = _copy_or_write_generations(output_dir, generations)
    papers_out = _write_papers(output_dir, papers_by_key)
    write_jsonl(output_dir / "citation_instances.jsonl", citation_instances)

    manifest = build_manifest(cfg)
    write_json(output_dir / "dataset_manifest.json", manifest.to_dict())

    logger(f"prompts_written={len(prompts_out)}")
    logger(f"generations_written={len(generations_out)}")
    logger(f"papers_written={len(papers_out)}")
    logger(f"citation_instances_written={len(citation_instances)}")

    return {
        "prompts": len(prompts_out),
        "generations": len(generations_out),
        "papers": len(papers_out),
        "citation_instances": len(citation_instances),
        "output_dir": str(output_dir),
    }


def run_generate_and_ingest(
    cfg: BuildConfig,
    raw_cfg: dict[str, Any],
    generations_path: str | None = None,
    prompts_path: str | None = None,
) -> dict[str, Any]:
    if generations_path:
        return run_ingest_only(cfg, raw_cfg, generations_path=generations_path, prompts_path=prompts_path)

    output_dir, build_logs, cache_dir = _ensure_dirs(Path(cfg.output_dir))
    logger = RunLogger(build_logs / "run.log")
    logger("mode=generate+ingest")

    client = ArxivClient(
        base_url=cfg.arxiv_base_url,
        user_agent=cfg.user_agent,
        rate_limit_seconds=cfg.rate_limit_seconds,
        cache_dir=cache_dir,
        run_logger=logger,
    )
    source_papers = sample_source_papers(cfg, client, logger)
    prompts = _build_prompts_from_source(source_papers, cfg.prompt_variants)

    hook = _load_generation_hook(raw_cfg)
    if hook is None:
        raise RuntimeError(
            "generate+ingest requires either --generations input or generation_hook config."
        )

    generations: list[Generation] = []
    for idx, prompt in enumerate(prompts, start=1):
        output = hook.generate(asdict(prompt))
        generations.append(
            Generation(
                generation_id=f"g_{idx:06d}",
                prompt_id=prompt.prompt_id,
                model=getattr(hook, "model_name", "hook"),
                decoding={"temperature": 0.0, "top_p": 1.0, "seed": cfg.random_seed},
                created_utc=utc_now_iso(),
                raw_output_text=output,
                usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                notes=None,
            )
        )

    tmp_generations = output_dir / "build_logs" / "generated_tmp_generations.jsonl"
    write_jsonl(tmp_generations, [g.to_dict() for g in generations])

    tmp_prompts = output_dir / "build_logs" / "generated_tmp_prompts.jsonl"
    write_jsonl(tmp_prompts, [asdict(p) for p in prompts])

    return run_ingest_only(
        cfg,
        raw_cfg,
        generations_path=str(tmp_generations),
        prompts_path=str(tmp_prompts),
    )


def parse_raw_config(path: str | Path) -> dict[str, Any]:
    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(raw_text) or {}
    except Exception:
        return json.loads(raw_text)


def run_builder(
    config_path: str,
    mode: str,
    generations: str | None = None,
    prompts: str | None = None,
    arxiv_client_override: Any = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    raw_cfg = parse_raw_config(config_path)

    if mode == "sample-papers":
        return run_sample_papers(cfg, raw_cfg)

    if mode == "ingest-only":
        if not generations:
            raise RuntimeError("--generations is required for ingest-only mode")
        return run_ingest_only(
            cfg,
            raw_cfg,
            generations_path=generations,
            prompts_path=prompts,
            arxiv_client_override=arxiv_client_override,
        )

    if mode == "generate+ingest":
        return run_generate_and_ingest(cfg, raw_cfg, generations_path=generations, prompts_path=prompts)

    raise RuntimeError(f"Unknown mode: {mode}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build arXiv-scoped citation hallucination dataset")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["sample-papers", "ingest-only", "generate+ingest"],
        help="Build mode",
    )
    parser.add_argument("--generations", help="Path to generations.jsonl for ingest-only/generate+ingest")
    parser.add_argument("--prompts", help="Optional prompts.jsonl for ingest")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_builder(
        config_path=args.config,
        mode=args.mode,
        generations=args.generations,
        prompts=args.prompts,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
