# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

Hypothetical QA is a FastAPI service that accepts text chunks (as a JSON file upload) and generates hypothetical question-answer pairs using a local LLM via Ollama. The generated Q&A pairs are designed to enrich RAG pipelines and vector databases with synthetic retrieval-optimized data.

## Commands

### Run the API server
```bash
uvicorn hypothetical_qa_api:app --reload --host 0.0.0.0 --port 8000
```

### Install dependencies
```bash
pip install -r requirements.txt
# For testing:
pip install -r requirements-test.txt
```

### Run tests
```bash
# All tests (from repo root)
python -m pytest test/test_qa_api.py -v

# Single test
python -m pytest test/test_qa_api.py::test_build_prompt_with_curly_braces -v

# Unit tests only (no Ollama required)
python -m pytest test/test_qa_api.py -v -m unit

# Integration tests (require Ollama running)
python -m pytest test/test_qa_api.py -v -m integration

# With coverage
python -m pytest test/test_qa_api.py --cov=hypothetical_qa_api --cov-report=html
```

### Docker deployment
```bash
# CPU
cd docker && docker compose --profile cpu up -d

# GPU
cd docker && docker compose --profile gpu up -d
```

## Architecture

The entire application lives in a single file: **`hypothetical_qa_api.py`**.

### Key components

**`Settings` (pydantic-settings)** — All configuration, loaded from env vars prefixed with `QA_APP_` (e.g. `QA_APP_OLLAMA_BASE_URL`). Cached via `@lru_cache` through `get_settings()`. Key defaults: `llm_model="gemma3:4b"`, `temperature=0.2`, `context_window=16384`, `llm_max_workers=2`.

**Prompt system** — Two-part design:
- `DEFAULT_INSTRUCTIONS`: the system prompt (user-replaceable via `custom_instructions` API param)
- `CHUNK_WRAPPER`: a fixed template appended after instructions containing `{num_pairs}` and `{chunk}` placeholders
- `build_prompt(chunk, num_pairs, instructions, wrapper)`: combines them using `.replace()` instead of `.format()` to safely handle chunks containing `{` or `}` characters (JSON/code)

**`parse_and_validate_qa(response_text, expected_pairs, chunk_id)`** — Parses LLM output. Primary method: regex matching `<Q>...</Q><A>...</A>` tags. Falls back to line-based extraction. Returns `(formatted_text, metrics_dict)` where metrics include `parsing_successful`, `pairs_found`, `parsing_method`, and `quality_score`.

**`/process-chunks/` POST endpoint** — Accepts a JSON file upload with this structure:
```json
{"chunks": [{"text": "...", "id": 1, "token_count": 150}]}
```
Uses `ThreadPoolExecutor` (configurable via `llm_max_workers`) to process chunks concurrently. Returns generated Q&A pairs with full processing metadata.

**`/` GET endpoint** — Health check; returns API version and Ollama connectivity status.

### Data flow
1. File upload → JSON parse → chunk list
2. Pre-validation per chunk (empty, short, special-chars-only)
3. Parallel LLM calls via `ThreadPoolExecutor`
4. `build_prompt` → Ollama `/api/generate` → `parse_and_validate_qa`
5. Retry with exponential backoff on network/parse failures
6. Assemble `QAItem` list + `Metadata` → return JSON

### Pydantic models
- `Chunk`: input chunk (`text`, `id`, `token_count`)
- `QAItem`: output Q&A item (same fields + `id_source` linking back to source chunk)
- `Metadata`: processing stats (quality scores, timing, model config, failure counts)
- `ProcessChunksRequest`: groups all `/process-chunks/` request parameters

## Test structure

Tests are in `test/test_qa_api.py`. Test markers:
- `unit` — fast, no external dependencies (pure function tests like `parse_and_validate_qa`, `build_prompt`, parameter validation)
- `integration` — require Ollama running with a model loaded
- `quality` — validate Q&A output format and quality scores
- `performance` — measure processing time

The `test/conftest.py` provides shared fixtures (`sample_chunks_data`, `invalid_json_file`, `empty_json_file`, `large_json_file`). Test data lives in `test/test_data/test_chunks.json` (auto-created by fixtures if missing).

There are two `pytest.ini` files: one at the repo root (minimal config used when running from root) and one in `test/` (requires `pytest-timeout` and `pytest-cov` plugins). Run from the repo root to use the simpler config.
