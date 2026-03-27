# User Manual

This manual describes how to use the citation hallucination pipeline and analysis tools.

## Overview

The software has three main stages:

1. **Dataset construction** — fetch papers from arXiv, extract citation contexts from Semantic Scholar, and build structured prompts.
2. **LLM generation** — send prompts to one or more LLMs and collect citation predictions.
3. **Analysis** — score predictions against ground truth, classify failure modes and produce figures and tables for the dissertation.

## 1. Dataset Construction

### 1.1 Configure the pipeline

Edit `config/config_v3_context_prediction.json`:

| Field | Description |
|---|---|
| `prompt_variants` | List of conditions, e.g. `["context_only", "context_with_abstract"]` |
| `matching.resolve_min_score` | Minimum fuzzy score to count as a resolved match (default 90) |
| `matching.partial_min_score` | Minimum fuzzy score for a partial match (default 75) |
| `matching.sources` | Which APIs to query: `["arxiv", "s2"]` |
| `k_candidates` | Number of candidate papers to retrieve per citation |
| `output_dir` | Where to write the dataset |
| `arxiv.rate_limit_seconds` | Delay between arXiv API calls (minimum 3) |
| `semantic_scholar.api_key` | Optional S2 API key for higher rate limits |

### 1.2 Build the dataset

```bash
cd pipeline
python builder.py --config ../config/config_v3_context_prediction.json
```

This produces the following files in the output directory:

| File | Contents |
|---|---|
| `papers.jsonl` | Source paper metadata (arXiv ID, title, authors, categories) |
| `prompts.jsonl` | One prompt per citation context, with ground-truth references |
| `citation_instances.jsonl` | Matched citation records with scores and failure labels |
| `dataset_manifest.json` | Build metadata (timestamp, config, counts) |

To merge paper sets from separate runs:

```bash
python merge_papers.py papers_a.jsonl papers_b.jsonl --output merged_papers.jsonl
```

### 1.3 Enrich and validate

Add metadata and failure taxonomy labels to citation instances:

```bash
python enrich_cited_papers.py --data-dir ../dataset_v3
```

Validate ground-truth quality on a stratified sample:

```bash
python auto_validate.py --data-dir ../dataset_v3
```

Or validate the full dataset:

```bash
python auto_validate_full.py --data-dir ../dataset_v3
```

## 2. LLM Generation

### 2.1 Generate citations with OpenAI-compatible models

Set your API key:

```bash
export OPENAI_API_KEY=your_key_here
```

Run generation:

```bash
cd pipeline
python generate_multicond_openai.py \
    --prompts ../dataset_v3/prompts.jsonl \
    --output ../dataset_v3/generations.jsonl \
    --model gpt-4o-mini
```

Key options:

| Flag | Default | Description |
|---|---|---|
| `--model` | `gpt-4o-mini` | Model name (any OpenAI-compatible endpoint) |
| `--base-url` | `https://api.openai.com/v1` | API base URL (change for local models) |
| `--temperature` | `0.7` | Sampling temperature |
| `--max-tokens` | `900` | Maximum output tokens |
| `--workers` | `1` | Parallel request workers |
| `--retries` | `8` | Retry count on failure |
| `--sleep-seconds` | `0.3` | Delay between requests |

Generation is **resumable**: if the output file already exists, completed rows are skipped and only missing entries are regenerated.

### 2.2 Using non-OpenAI models

Set `--base-url` to point at any OpenAI-compatible API (e.g. vLLM, Ollama, Together AI):

```bash
python generate_multicond_openai.py \
    --prompts ../dataset_v3/prompts.jsonl \
    --output ../dataset_v3/generations_llama.jsonl \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --base-url http://localhost:8000/v1
```

## 3. Analysis

All analysis scripts are in the `analysis/` directory. Most read from the dataset directory and write reports to an output directory.

### 3.1 Core analysis

```bash
cd analysis
python context_prediction.py --data-dir ../dataset_v3 --out-dir ../results
```

Produces `analysis_report.txt` with accuracy metrics, Wilson confidence intervals, stratified breakdowns by condition, field, year, citation count, and intent, plus logistic regression results.

### 3.2 Specialised analyses

Script -  What it produces
`enriched.py` - Field and year enrichment effects 
`extended.py` - Topic-stratified analysis with extended strata 
`failure_modes.py` - Failure type distributions and taxonomy breakdown 
`robustness.py` - Memorisation tests, ground-truth audit, threshold sensitivity, leakage checks 
`semantic_conditions.py` - Semantic similarity scoring and condition effect (McNemar test) 
`multinomial_failure.py` - Multinomial logistic regression predicting failure type from covariates 
`deep.py` - Detailed error mechanism analysis 
`metric_split.py` - Precision/coverage/support metric decomposition 

### 3.3 Cross-model comparison
```bash
cd comparison
python compare_models_v3.py --data-dir ../dataset_v3
python ensemble_analysis.py --data-dir ../dataset_v3
```
