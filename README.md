# Tech-Specs Agent

**A local, evidence-grounded RAG assistant for microcontroller datasheets.**

[![CI](https://github.com/flaviorosim/tech-specs-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/flaviorosim/tech-specs-agent/actions/workflows/ci.yml)

Tech-Specs Agent lets you ask technical questions about hardware documentation and inspect the PDF passages used to answer them. It combines keyword and semantic retrieval, a LangGraph workflow, a local language model, and explicit evidence checks. A Streamlit interface supports the original benchmark documents and user-imported datasheets. A read-only MCP server also exposes the document tools to compatible external clients.

The application runs locally with **Ollama**.

## Features

- **Multiple retrieval strategies:** BM25, dense vector search (FastEmbed + Qdrant Local), and hybrid retrieval using Reciprocal Rank Fusion (RRF). Imported PDFs also support evidence-focused retrieval; an optional cross-encoder reranker is available for comparison and is **off by default**.
- **Agent workflow:** document selection, query planning, evidence retrieval, answer generation, citation validation, and bounded review/repair using LangGraph.
- **Traceable answers:** chunk IDs, PDF page numbers, retrieved passages, and downloadable JSON diagnostics. Unsupported answers may be withheld; uncertain coverage is labeled rather than silently accepted. Where supported by local quote checks, redundant citations can be removed from the displayed answer while retaining the original audit trail.
- **Source-table verification:** for recognized tables in the original ATtiny/STM32 corpus, selected answers can be reconstructed from extracted cells and checked without LLM rewriting.
- **Additional datasheets:** import text-based PDF files through the web UI. New documents are isolated from the original benchmark; BM25 is available after import, with vector/hybrid search after indexing.
- **MCP integration:** a local, read-only server provides datasheet discovery, search, chunk lookup, and RAG question answering to external MCP clients.
- **Optional performance tracing:** locally record stage latency, logical LLM operations, outcomes, and approximate process resource usage for debugging and evaluation.
- **Local-first:** PDFs, indexes, model inference, and telemetry stay on the user's computer.

## Architecture

```mermaid
flowchart TD
    PDF[Manufacturer PDF / uploaded datasheet] --> ING[Text and table extraction]
    ING --> CH[Page-aware chunks]
    CH --> B[BM25]
    CH --> V[FastEmbed + Qdrant Local]
    Q[Question] --> P[LangGraph: document scope and query plan]
    P --> R[BM25 / Vector / Hybrid RRF]
    B --> R
    V --> R
    R --> X{Optional reranking?}
    X -->|Yes| CE[Local cross-encoder]
    X -->|No| E[Retrieved evidence]
    CE --> E
    E --> T{Recognized source table?}
    T -->|Yes, original corpus| C[Cell-based answer and validation]
    T -->|Otherwise| L[Ollama: grounded answer]
    L --> J[Citation and evidence checks]
    J --> D[Bounded review / revision]
    D --> O[Answer / review warning / abstention]
    C --> O
    O --> UI[Streamlit: answer, sources, diagnostics]
    R --> MCP[Read-only MCP tools]
    O --> MCP
    O -.-> TEL[Optional local performance trace]
```

**Main stack:** Python, PyMuPDF, rank-bm25, FastEmbed, Qdrant Local, LangGraph, Ollama (Qwen3 4B by default), Streamlit, and pytest. Optional integrations use the Python MCP SDK, OpenTelemetry, and psutil.

## Getting started

### Requirements

- Python **3.12** recommended
- Git and an internet connection for the initial installation, model download, and official PDFs
- [Ollama](https://ollama.com/download) installed and running locally
- Enough RAM/disk space to run a quantized local model and store the vector indexes; GPU acceleration is optional

The commands below use **Windows PowerShell** and assume you are in the repository root.

### 1. Install dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,retrieval,vectors,agent]"
python -m pip install streamlit
```

For the optional MCP server and performance tracing:

```powershell
python -m pip install "mcp>=2,<3" psutil opentelemetry-api opentelemetry-sdk
```

The optional dependency groups above are the groups used during development. If you change `pyproject.toml`, update this command accordingly.

### 2. Start the local model

```powershell
ollama pull qwen3:4b
ollama list
```

Keep the Ollama application running. The app uses its local server (normally `127.0.0.1:11434`); it does not require an OpenAI or Anthropic API key.

### 3. Prepare the original datasheets

The original evaluation corpus covers:

- [STM32L432KC — STMicroelectronics](https://www.st.com/resource/en/datasheet/stm32l432kc.pdf)
- [ATtiny25/45/85 — Microchip](https://ww1.microchip.com/downloads/en/DeviceDoc/atmel-2586-avr-8-bit-microcontroller-attiny25-attiny45-attiny85_datasheet.pdf)

Download the PDFs and build the search corpus:

```powershell
python scripts/download_docs.py
python scripts/build_corpus.py
python scripts/index_vectors.py
```

The last command creates the original Qdrant Local index. **BM25 only needs the corpus**, so you may skip vector indexing if you intend to use BM25 exclusively. The initial embedding download can take some time. Close any other process using the same Qdrant Local directory before rebuilding its index.

If the corpus and vector index already exist on your computer, you can skip this step.

### 4. Launch the web application

```powershell
python -m streamlit run scripts/web_app.py --server.address 127.0.0.1
```

Open **http://127.0.0.1:8501** (or the port shown by Streamlit).

## Using the application

1. Select **Auto-detect** for the two original documents, or explicitly select a datasheet in the sidebar.
2. Choose **BM25**, **Vector**, or **Hybrid (RRF)**. Vector and Hybrid require a built index.
3. Ask a question in English and review the response alongside **Sources and PDF pages**.
4. Open **Agent diagnostics** to inspect the query plan, checks, and any revision attempts. Download the JSON report when investigating a result.

Example questions:

```text
What is TIM2 counter resolution on STM32L432KC?
How does programming the WDTON fuse affect the watchdog on ATtiny25/45/85?
Can STM32L432xx timers trigger ADC/DAC conversions in Stop 2?
```

Under **Advanced settings**, you can enable **Cross-encoder reranking (experimental, slower)** or **Record local performance trace**. Both are optional; reranking is disabled by default.

### Import a new datasheet

In the sidebar, choose **Add a PDF datasheet → Import PDF**, then select the imported document. BM25 can query it immediately. To enable semantic or hybrid search, click **Build vector index** for that document.

The PDF, extracted chunks, and optional Qdrant index are stored independently under `data/user_docs/<document_id>/`. These files are local and excluded from Git.

**Current scope:** imported documents use a generic *single-document* retrieval plan, with optional evidence-focused retrieval for certain technical questions. The specialized source-table extraction rules used for the original corpus are not applied to arbitrary new PDFs. Automatic comparison across multiple imported PDFs is not implemented.

### Use the MCP server

The read-only MCP server exposes four tools: `list_datasheets`, `search_datasheet`, `get_chunk`, and `ask_datasheet`. A local client demonstration is included:

```powershell
python scripts/demo_mcp_client.py --document attiny85 --question "How does BOD affect sleep power consumption?"
```

Add `--ask` to run the full RAG workflow with Ollama. External MCP hosts can launch `scripts/mcp_server.py` over stdio using the project's Python environment. When using Qdrant Local, avoid running Streamlit and a separate MCP process against the same index simultaneously.

### Inspect performance traces

Enable **Record local performance trace** in the Streamlit interface, then run a few queries. The records are saved to `data/telemetry/runs.jsonl`; they contain timings and metadata, not full questions, answers, or PDF passages. Summarize them with:

```powershell
python scripts/summarize_telemetry.py --input data/telemetry/runs.jsonl
```

Keep `data/telemetry/` out of Git. Trace status and answer visibility describe workflow behavior, **not factual accuracy**.

## Evaluation

The project includes a **30-question benchmark** for the original two datasheets: **18 development questions** and **12 held-out questions**. Development experiments compared BM25, vector, and hybrid retrieval, as well as answer generation and local evidence checks. The held-out questions are kept separate from tuning.

A separate **16-question evaluation** on imported ESP32-C3 and RP2040 datasheets compared Hybrid retrieval with and without the optional cross-encoder. On these annotated evidence targets, reranking increased Hit@5 from **93.75% to 100%**, but MRR@5 decreased from **0.721 to 0.695**, while median warm retrieval latency increased from **72 ms to about 1.21 s**. These are small-sample, partial-label retrieval metrics, **not answer accuracy**. The reranker therefore remains opt-in.

Optional local performance tracing has also been tested on nine RAG requests: median end-to-end latency was **48.8 s**, with claim auditing taking the largest median stage time. These observations describe the local test setup, not general deployment performance.

The system still exhibits false coverage warnings, incomplete multi-evidence answers, and occasional unsupported or contradictory model claims. **A locally checked answer is not a guarantee of technical correctness.**

Run the test suite:

```powershell
python -m pytest -q
```

To run the guarded agent's original *development* evaluation (requires the corpus, indexes where applicable, and Ollama):

```powershell
python scripts/evaluate_verified_dev.py --method bm25
python scripts/evaluate_verified_dev.py --method hybrid
```

To repeat the separate reranking evaluation (requires the imported documents and their indexes):

```powershell
python scripts/evaluate_rerank_validation.py --labels-only
python scripts/evaluate_rerank_validation.py --output data/processed/rerank_valid_01.json
```

These commands save run reports under `data/processed/`; they do not constitute an independent accuracy audit.

## Repository layout

```text
tech-specs-agent/
├── src/tech_specs/          # Parsing, retrieval, LangGraph, verification, MCP, telemetry
├── scripts/
│   ├── web_app.py           # Streamlit application
│   ├── mcp_server.py        # Read-only MCP server
│   ├── download_docs.py     # Original manufacturer PDFs
│   ├── build_corpus.py      # Original searchable corpus
│   ├── index_vectors.py     # Original vector index
│   └── ...                  # Evaluation, inspection, and telemetry utilities
├── tests/                   # Automated tests
├── evaluation/              # Benchmark and additional annotated questions
├── data/                    # PDFs, chunks, indexes, telemetry, run outputs (mostly gitignored)
├── pyproject.toml
├── .gitignore
└── README.md
```

## Limitations

- Complex PDF layouts, figures, and borderless tables may not be reconstructed accurately. Imported PDFs must contain extractable text; OCR is not implemented.
- Citation checks validate references and may use a local LLM to assess support, but the judge can be wrong. Some correct answers are flagged for review, and some incorrect answers may still be displayed.
- The original source-table rules cover recognized patterns, **not all tables or devices**.
- The cross-encoder is experimental: it adds latency and can worsen ranking for specific questions. It is not enabled by default.
- Imported documents are searched one at a time; the app is not designed for public deployment or concurrent users without additional security and infrastructure.
- Inference latency depends on the local hardware, model size, and number of verification calls.

## Data and attribution

Datasheets belong to their respective manufacturers and are **not distributed in this repository**. Use the official links above to obtain the source PDFs. Local runs may download third-party model weights and embedding/reranking models under their own licenses.
