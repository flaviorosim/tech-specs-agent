# Tech-Specs Agent

[![CI](https://github.com/flaviorosim/tech-specs-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/flaviorosim/tech-specs-agent/actions/workflows/ci.yml)

A microcontroller datasheet can mention a timer on dozens of pages and give its counter width in a single table cell. An engineer needs to know which device, row and column support the answer.

**TechSpec is a local retrieval-augmented generation (RAG) assistant for microcontroller datasheets.** Hybrid search combines BM25 keyword matches with dense vector retrieval. A LangGraph workflow then generates an answer or reads selected values directly from a table. Each citation points back to a retrieved passage and PDF page.

- **1,751 indexed passages** from the original STM32L432KC and ATtiny25/45/85 datasheets.
- **226 deterministic tests** passed on both Python 3.11 and 3.12 in [GitHub Actions](https://github.com/flaviorosim/tech-specs-agent/actions/runs/51888234969).
- **Docker Compose** runs Streamlit and Ollama on CPU by default, with optional NVIDIA GPU acceleration.
- **Model Context Protocol (MCP)** gives external clients read-only access to search, passage lookup and question answering through a native Python server.

For example, when asked about the STM32L432KC random number generator, TechSpec reported **32-bit numbers** and cited `stm32l432kc_p038_c002`. You can verify the width in [section 3.20, page 38](https://www.st.com/resource/en/datasheet/stm32l432kc.pdf#page=38). The workflow flagged uncertainty about coverage. It can withhold an answer when the evidence checks fail.

<!-- Future demo: show a real Streamlit query, the cited passage and the corresponding PDF page. -->

[Architecture](#architecture) · [Docker Compose](#docker-compose) · [Native setup](#native-setup) · [MCP](#mcp-integration) · [Tests and CI](#automated-tests-and-ci) · [Evaluation](#evaluation)

## Architecture

```mermaid
flowchart TD
    PDF["Manufacturer or uploaded PDF"] --> Parse["PyMuPDF · text and tables"]
    Parse --> Chunks["Passages with page and chunk IDs"]
    Chunks --> Lex["BM25 in memory"]
    Chunks --> Vec["FastEmbed + Qdrant Local"]
    Web["Streamlit"] --> Plan["LangGraph · scope and plan"]
    MCP["MCP over stdio"] -->|Ask| Plan
    MCP -->|Search| Search
    Plan --> Search["BM25, vector or hybrid retrieval"]
    Lex --> Search
    Vec --> Search
    Search --> Evidence["Ranked evidence · optional reranking"]
    Evidence -->|Search only| Hits["Ranked passages and page IDs"]
    Evidence -->|Question| Route{"Supported table and direct extraction enabled?"}
    Route -->|Yes| Cells["Read and check source cells"]
    Route -->|No| LLM["Ollama · Qwen3 4B"]
    LLM --> Checks["Check citations, claims and coverage"]
    Checks -->|At most one repair| LLM
    Checks --> Result["Display, flag for review or withhold"]
    Cells --> Result
    Result --> Output["Answer status, sources and diagnostics"]
    Output -.-> Trace["Optional local trace"]
```

- **Hybrid retrieval** combines BM25 and vector rankings with Reciprocal Rank Fusion (RRF). BM25 preserves identifiers such as `TIM2` and `0x3F`. FastEmbed uses `BAAI/bge-small-en-v1.5` to encode passages and queries into 384-dimensional vectors.
- **Evidence checks** validate citation IDs, look for quoted text in the cited chunks and ask a local model to assess support and coverage. When quote checks justify it, the interface removes redundant citations while retaining the original audit trail. Selected ATtiny and STM32 tables support direct cell extraction without model rewriting.
- **Deployment** uses two Compose services. `app` runs Streamlit, LangGraph and both retrievers. `ollama` serves the language model on the Compose network. Qdrant runs inside the application process. The optional [MCP server](scripts/mcp_server.py) runs separately in a native Python environment.

## Getting started

Run commands from the repository root. Choose [Docker Compose](#docker-compose) for the packaged app or [native setup](#native-setup) for development, evaluation scripts and MCP. The two setups use separate storage.

The first setup needs internet access for dependencies, models and any missing PDFs. The default local setup requires no hosted LLM API key. Allow space for the images, model weights and indexes. The Qwen3 4B model used in validation occupied about 2.5 GB.

The original corpus uses the [STM32L432KC datasheet from ST](https://www.st.com/resource/en/datasheet/stm32l432kc.pdf) and the [ATtiny25/45/85 datasheet from Microchip](https://ww1.microchip.com/downloads/en/DeviceDoc/atmel-2586-avr-8-bit-microcontroller-attiny25-attiny45-attiny85_datasheet.pdf). To work only with [your own PDFs](#import-a-datasheet), skip the original corpus preparation steps.

### Docker Compose

Use Docker Desktop with Linux containers on Windows, or Docker Engine with Compose v2 on Linux. Start Docker and choose **one** launch command. The commands work in PowerShell and Bash.

**CPU (default)**

```sh
docker compose up --build -d --wait
```

**NVIDIA GPU (optional)**

Use Docker Desktop with WSL 2 and a compatible NVIDIA driver on Windows, or configure the NVIDIA Container Toolkit on Linux. The [GPU override](compose.gpu.yaml) requests one GPU for Ollama. Embeddings still run on CPU.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d --wait
```

**First run.** Both services can become healthy with an empty model list. Check the installed models and run the pull command if `qwen3:4b` is missing. The following `exec` commands work with either launch option.

```sh
docker compose ps
docker compose exec ollama ollama list
docker compose exec ollama ollama pull qwen3:4b
```

Prepare the original documents before the first query. Skip the final command for BM25 alone. Vector and hybrid search require it. The first indexing run downloads the embedding model.

```sh
docker compose exec app python scripts/download_docs.py
docker compose exec app python scripts/build_corpus.py
docker compose exec app python scripts/index_vectors.py
```

Open [Streamlit on localhost](http://127.0.0.1:8501). Only Streamlit publishes a host port, bound to loopback. The app contacts Ollama at `http://ollama:11434`. To inspect CPU/GPU allocation while a model is loaded, run `docker compose exec ollama ollama ps`.

| Named volume | Container path | Contents |
|---|---|---|
| `techspec_data` | `/app/data` | Original manifest, PDFs, chunks, Qdrant indexes, imports and optional traces |
| `embedding_cache` | `/cache` | FastEmbed and Hugging Face caches, including the optional reranker |
| `ollama_models` | `/root/.ollama` | Ollama model files and metadata |

**Later runs.** Use the same launch command. The volumes survive `docker compose down`. Adding `-v` removes them, including imported PDFs. Skip preparation when the corpus and indexes are current.

### Native setup

Use Python 3.12 (recommended) and [Ollama](https://ollama.com/download). CI also tests Python 3.11. Create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Both platforms**

```sh
python -m pip install --upgrade pip
python -m pip install -e ".[web,retrieval,vectors,agent]"
```

Start the Ollama application or run `ollama serve` in another terminal if the server is stopped. The default URL is `http://127.0.0.1:11434`. To use a different trusted endpoint, set `TECH_SPECS_OLLAMA_URL` before starting the application. The selected server receives prompts and retrieved evidence.

```sh
ollama list
ollama pull qwen3:4b
python scripts/download_docs.py
python scripts/build_corpus.py
python scripts/index_vectors.py
python -m streamlit run scripts/web_app.py --server.address 127.0.0.1
```

Skip the model pull if it is already installed. As with Docker, indexing is optional for BM25. Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

### Index maintenance

The download script reuses valid PDFs. Check its output for errors and confirm that both source files exist before building the corpus. BM25 builds in memory from `data/processed/chunks.jsonl`. The vector index persists alongside a manifest that records the model, vector dimensions, corpus hash and point count.

Only one process should open a given Qdrant Local directory at a time. Stop Streamlit and any MCP or evaluation process using that index before rebuilding it. The `--rebuild` option replaces the existing collection. Use it only when you intend to recreate the index.

For a native rebuild, run `python scripts/index_vectors.py --rebuild`. In Docker, use a temporary container with the same volumes.

```sh
docker compose stop app
docker compose run --rm --no-deps app python scripts/index_vectors.py --rebuild
docker compose start app
```

## Using the application

Select **Auto-detect** for the original corpus or choose one datasheet. Select **BM25**, **Vector** or **Hybrid (RRF)** and ask a question in English.

- What is the TIM2 counter resolution on STM32L432KC?
- How does programming the WDTON fuse affect the watchdog on ATtiny25/45/85?
- Can STM32L432xx timers trigger ADC/DAC conversions in Stop 2?

Inspect **Sources and PDF pages** to check the evidence. **Agent diagnostics** shows the plan, checks and revisions. **Download JSON report** exports the run for inspection. Treat reports as potentially sensitive because they can contain source text.

| Status | What the user sees |
|---|---|
| `source_table_checked` | An answer checked against extracted cells from a recognized table |
| `local_checks_passed` | An answer that passed the local citation and model checks |
| `coverage_review_recommended` | A visible answer with a warning about potentially missing information |
| `review_required` or failed checks | A withheld answer and diagnostic information |

### Import a datasheet

Choose **Add a PDF datasheet → Import PDF**, then select the new document. The importer accepts text-based PDFs up to 30 MiB and 800 pages. BM25 is available immediately. Choose **Build vector index** for vector and hybrid search.

Each import has its own PDF, chunks and optional index under `data/user_docs/<document_id>/`. Imported documents use a single-document plan with evidence-focused search for selected question types. The specialized source-table rules apply only to the original corpus. The app does not compare multiple imported PDFs automatically.

### MCP integration

The read-only Model Context Protocol server exposes `list_datasheets`, `search_datasheet`, `get_chunk` and `ask_datasheet` over stdio. A client can search and inspect a passage without invoking the LLM. Add `--ask` to the demo command to run the full workflow.

Use a native Python environment with the documents prepared locally. The Docker image includes the [MCP service module](src/tech_specs/mcp_service.py). The [build context](.dockerignore) excludes `scripts/mcp_server.py` and `scripts/demo_mcp_client.py`, and the image does not install the optional MCP SDK.

```sh
python -m pip install "mcp>=2,<3"
python scripts/demo_mcp_client.py --document attiny85 --question "How does BOD affect sleep power consumption?"
```

For an external MCP host, use the virtual environment's Python executable with the absolute path to `scripts/mcp_server.py` as its argument. Only connect trusted clients that may read the indexed documents.

### Optional tracing

Enable **Record local performance trace** under **Advanced settings**. The app records timings, logical model operations, outcomes and approximate resource usage in `data/telemetry/runs.jsonl`. It omits full prompts, answers and PDF passages. Keep traces private.

```sh
python scripts/summarize_telemetry.py --input data/telemetry/runs.jsonl
```

For Docker, prefix that command with `docker compose exec app`. For native process sampling and OpenTelemetry support, install `psutil opentelemetry-api opentelemetry-sdk` with pip. Set `TECH_SPECS_OTEL_STDERR=1` to opt into console spans on stderr.

## Automated tests and CI

[GitHub Actions](.github/workflows/ci.yml) runs pytest and Ruff on Ubuntu with Python 3.11 and 3.12 for pushes, pull requests and manual runs. The workflow covers continuous integration only. Image publishing and deployment remain manual.

Run the same checks from the native environment with development dependencies installed.

```sh
python -m pip install -e ".[dev,retrieval,vectors,agent]"
python -m pytest -m "not pdf" -ra
python -m ruff check src scripts tests
```

CI excludes the `pdf` marker because those regression tests require the original manufacturer files. After preparing them, run `python -m pytest -q` for the full suite.

## Evaluation

### Original corpus

The [source-anchored benchmark](evaluation/README_BENCHMARK_V3_QUESTIONS.md) contains 30 questions split evenly between the two datasheets. The [18 development questions](evaluation/questions_v3_dev.json) support iteration. The [12 held-out questions](evaluation/questions_v3_test.json) are reserved for evaluation after tuning.

The earlier v5 workflow ran on the same 18 development questions with each retriever below. The counts describe what the workflow displayed. A visible answer can still contain mistakes.

| Retriever | Checked against source cells | Visible with coverage warning | Withheld |
|---|---:|---:|---:|
| [BM25](evaluation/manual_review/v5_bm25_reviewed.csv) | 2 | 13 | 3 |
| [Hybrid](evaluation/manual_review/v5_hybrid_reviewed.csv) | 2 | 14 | 2 |

The [question-level review](evaluation/manual_review/v3_v5_dev_by_question.csv) illustrates two failure modes. Some correct answers triggered coverage warnings, and some drafts missed a second required piece of evidence. No held-out score is reported here.

### Reranking on imported documents

A separate [16-question study](evaluation/rerank_validation_v1.jsonl) used eight questions each for ESP32-C3 and RP2040. Both methods used the same 20 hybrid candidates. The optional `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder reordered that pool. The [evaluation script](scripts/evaluate_rerank_validation.py) warmed the models, alternated execution order across two repetitions and summarized the per-question median retrieval times.

| Method | Hit@5 | MRR@5 | Median warm retrieval |
|---|---:|---:|---:|
| Hybrid | 15/16 (93.75%) | 0.721 | 72 ms |
| Hybrid + cross-encoder | 16/16 (100%) | 0.695 | 1,213 ms |

Hit@5 counts questions with at least one labeled passage in the first five results. MRR@5 averages the reciprocal rank of the first match, assigning zero to misses. Reranking found one additional labeled target but reduced mean reciprocal rank and increased latency. Labels cover selected evidence quotes only. This experiment measured retrieval without generating answers. **Cross-encoder reranking** remains off by default under **Advanced settings**.

### Local timing observations

An earlier trace of nine RAG requests recorded a median end-to-end time of **48.8 s**. Claim auditing had the largest median stage time.

### Docker functional validation

On one machine, both services started with empty volumes. After setup, six searches exercised BM25, vector and hybrid retrieval. Of two end-to-end RAG requests, one returned a verifiable citation with a coverage warning and one was withheld for review. Ollama offloaded 26 of 37 layers to an NVIDIA RTX 2050. After a container restart, the models, corpus and vector index persisted, and BM25 rebuilt from the stored passages.

This functional check was separate from the benchmarks. It cannot establish typical latency, answer accuracy or GPU speedup.

### Running the evaluations

Use the native environment with the original corpus, the relevant indexes and Ollama running. The development runs write reports under `data/processed/`. If the code or settings have changed since a previous run, choose a fresh directory with `--output-dir` to keep the results separate.

```sh
python scripts/evaluate_verified_dev.py --method bm25
python scripts/evaluate_verified_dev.py --method hybrid
```

The reranking study requires matching imported PDFs, document IDs and vector indexes. Check the quote labels first. Choose a new output filename for each run.

```sh
python scripts/evaluate_rerank_validation.py --labels-only
python scripts/evaluate_rerank_validation.py --output data/processed/rerank_replication.json
```

## Repository guide

| Path | Purpose |
|---|---|
| [src/tech_specs/](src/tech_specs/) | PDF ingestion, search, agent graphs, evidence checks, MCP service and tracing |
| [scripts/](scripts/) | Streamlit, MCP, indexing, diagnostics and evaluation entry points |
| [tests/](tests/) | Automated tests and PDF regression cases |
| [evaluation/](evaluation/) | Question sets, evidence annotations and review tables |
| [data/manifest.json](data/manifest.json) | Original document metadata and checksums |
| [Dockerfile](Dockerfile) · [Compose](compose.yaml) · [GPU override](compose.gpu.yaml) | Application image, local services and optional NVIDIA access |
| [pyproject.toml](pyproject.toml) · [Docker constraints](requirements-docker.lock) | Python dependency groups and pinned Linux AMD64 runtime versions |

## Limits and attribution

PyMuPDF can lose structure in complex layouts, figures and borderless tables. There is no OCR. See the [parsing notes](docs/parsing_notes.md). The local judge can miss unsupported or contradictory claims. Check the original manufacturer document before relying on a result for a hardware decision.

The app targets local, single-user use. Public or concurrent deployment would require additional access controls and storage coordination. Inference time depends on hardware, model size and the number of review calls.

The manufacturers retain rights to their datasheets. The repository includes metadata and evaluation excerpts, while users obtain the PDFs from the manufacturers. Third-party language, embedding and reranking models have their own licenses.
