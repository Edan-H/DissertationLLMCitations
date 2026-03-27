# Citation Hallucination in Large Language Models

## Description

This project investigates citation hallucination in large language models. It implements an end-to-end pipeline that: (1) extracts real citation contexts from academic papers via arXiv and Semantic Scholar, (2) prompts LLMs to generate citations under controlled conditions, (3) matches generated citations against ground-truth sources, and (4) classifies failures using a detailed taxonomy. Analysis scripts produce the statistical tests, figures, and tables used in the dissertation.

### File structure

**Pipeline** — these files build the dataset and run LLM generation. Run in order.

| File | Purpose |
|---|---|
| `pipeline/builder.py` | Main build orchestrator |
| `pipeline/build_context_prediction_prompts.py` | Extract citation contexts from Semantic Scholar and build prompts |
| `pipeline/generate_multicond_openai.py` | Generate citations via OpenAI-compatible API |
| `pipeline/enrich_cited_papers.py` | Enrich citations with metadata and failure labels |
| `pipeline/merge_papers.py` | Merge and deduplicate paper sets |

**Shared libraries** — imported by pipeline and analysis scripts.

| File | Purpose |
|---|---|
| `utils/arxiv_client.py` | Thread-safe arXiv API client with caching |
| `utils/citation_parse.py` | Parse LLM output into structured citations |
| `utils/extended_seeds.py` | Seed set of foundational ML/NLP papers |
| `utils/external_sources.py` | OpenAlex and Semantic Scholar API clients |
| `utils/llm_client.py` | OpenAI-compatible LLM client wrapper |
| `utils/matcher.py` | Citation matching engine with fuzzy scoring |
| `utils/normalise.py` | Text normalisation (LaTeX, Unicode, titles) |
| `utils/schemas.py` | Dataclass definitions for all domain objects |
| `utils/taxonomy.py` | Failure taxonomy classifier |

**Analysis** — these scripts analyse the generated dataset. They read from the output directory and produce reports, figures, and tables. They do not modify the dataset.

| File | Purpose | Used in dissertation |
|---|---|---|
| `analysis/context_prediction.py` | Core accuracy metrics, GEE regression, error analysis | Ch. 4 (all sections) |
| `analysis/enriched.py` | Field and year effects controlling for citation count | Ch. 4, Sec. 4.6.3 |
| `analysis/make_figures.py` | Generate PDF figures | Ch. 4 (all figures) |
| `analysis/export_tables.py` | Export LaTeX tables and CSV | Ch. 4 (all tables) |
| `comparison/compare_models_v3.py` | Multi-model comparison and significance testing | Ch. 4, Sec. 4.1-4.2 |
| `comparison/ensemble_analysis.py` | Oracle ensemble, majority vote, complementarity | Ch. 4, Sec. 4.4 |
| `analysis/failure_modes.py` | Failure taxonomy breakdown and leakage analysis | Ch. 4, Sec. 4.5 |
| `analysis/robustness.py` | Memorisation, threshold sensitivity, refusal bounds | Supplementary |
| `analysis/deep.py` | Extended error mechanism analysis | Supplementary |
| `analysis/extended.py` | Topic-stratified analysis with extended strata | Supplementary |
| `analysis/semantic_conditions.py` | Semantic similarity scoring (requires sentence-transformers) | Supplementary |
| `analysis/multinomial_failure.py` | Multinomial logistic regression on failure types | Supplementary |
| `analysis/metric_split.py` | Precision/coverage metric decomposition | Supplementary |

**Configuration**

| File | Purpose |
|---|---|
| `config/config_v3_context_prediction.json` | API endpoints, thresholds, prompt variants, random seed |

## Build instructions

### Requirements

* Python 3.10+
* Packages: listed in `requirements.txt`
* API keys (set as environment variables or in config):
  * `OPENAI_API_KEY` — required for generation
  * Semantic Scholar API key — optional, improves rate limits
* Tested on macOS 14 with Python 3.11

### Build steps

1. **Configure** — edit `config/config_v3_context_prediction.json` with your API keys and desired output directory.

2. **Build the dataset** — fetch papers, extract contexts, and generate prompts:
   ```bash
   cd pipeline
   python builder.py --config ../config/config_v3_context_prediction.json
   ```

3. **Generate citations** — prompt LLMs to produce citations under each condition:
   ```bash
   python generate_multicond_openai.py --prompts ../dataset_v3/prompts.jsonl --output ../dataset_v3/generations.jsonl --model gpt-4o-mini
   ```

4. **Enrich** — add metadata and classify failures:
   ```bash
   python enrich_cited_papers.py --data-dir ../dataset_v3
   ```

5. **Run analysis** — produce reports, figures, and tables:
   ```bash
   cd ../analysis
   python context_prediction.py --data-dir ../dataset_v3
   python make_figures.py --data-dir ../dataset_v3
   python export_tables.py --data-dir ../dataset_v3
   ```