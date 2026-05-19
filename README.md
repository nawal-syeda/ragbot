# Multimodal Research RAG Ingestion Pipeline

Production-oriented multimodal RAG ingestion system designed for AI-powered research assistants capable of processing books, research papers, and technical documents with progressive semantic enrichment.

---

# Features

## Two-Tier Ingestion Architecture

### Tier 1 — Fast Ingestion
Lightweight text-only pipeline for immediate querying within seconds of upload.

Pipeline:
```text
PDF → PyPDFLoader → Semantic Chunking → Vector Store
```

Features:
- Fast document availability
- Lightweight extraction
- Semantic chunking
- Query-ready within seconds
- Optimized for rapid retrieval

---

### Tier 2 — Rich Multimodal Ingestion
Background enrichment pipeline for research-grade retrieval quality.

Pipeline:
```text
PDF
 → Markdown Extraction
 → Table Extraction
 → Image Extraction
 → Gemini Image Captioning
 → Semantic Enrichment
 → Multimodal Chunks
 → Vector Store
```

Features:
- Technical figure understanding
- Table-aware retrieval
- Diagram captioning
- Semantic image injection
- Rich metadata generation
- Cross-document retrieval readiness

---

# Architecture Overview

```text
                     ┌─────────────────────┐
                     │      PDF Upload     │
                     └──────────┬──────────┘
                                │
                ┌───────────────┴────────────────┐
                │                                │
                ▼                                ▼

      ┌───────────────────┐          ┌─────────────────────┐
      │  Fast Ingestion   │          │ Rich Multimodal     │
      │                   │          │ Ingestion            │
      └─────────┬─────────┘          └──────────┬──────────┘
                │                               │
                ▼                               ▼

     PyPDFLoader                     pymupdf4llm + pdfplumber
     Lightweight Parsing             Image + Table Extraction

                │                               │
                ▼                               ▼

      Semantic Chunking              Gemini Image Captioning
      Gemini Metadata                Semantic Enrichment

                │                               │
                ▼                               ▼

         Fast Chunks                    Rich Multimodal Chunks
                │                               │
                └──────────────┬────────────────┘
                               ▼

                        Vector Database
```

---

# Core Features

## Hybrid Semantic Chunking

Combines:
- Deterministic recursive chunking
- LLM-powered semantic enrichment

Each chunk receives:
- Section title
- Topic classification
- Semantic summary
- Page range metadata

Example metadata:
```json
{
  "section_title": "Transformer Architectures",
  "topic": "Self-attention mechanisms",
  "summary": "Explains how transformers use self-attention to model contextual token relationships."
}
```

---

## Multimodal Document Understanding

Supports:
- Technical diagrams
- Architecture workflows
- Charts and graphs
- Tables
- Screenshots
- Figure-aware retrieval

Example enrichment:
```text
[DIAGRAM]
Transformer encoder-decoder architecture showing multi-head attention layers and feed-forward blocks.
```

---

## Parallel Semantic Enrichment

Uses:
- ThreadPoolExecutor
- Batched Gemini requests
- Retry handling with exponential backoff

Optimized for:
- Throughput
- Cost reduction
- API rate limits
- Large-scale ingestion

---

## Adaptive Document Processing

Supports multiple document strategies:
- Books
- Research papers
- Reference material

Future-ready for:
- Dynamic chunking
- Hierarchical retrieval
- Document-aware enrichment

---

# Tech Stack

## Core Technologies

- Python
- LangChain
- Gemini API
- Pydantic
- FastAPI-ready architecture

## Document Processing

- pymupdf4llm
- PyPDFLoader
- pdfplumber

## AI / LLM

- Gemini 2.5 Flash Lite
- Gemini multimodal image captioning

## Concurrency

- ThreadPoolExecutor
- Parallel enrichment workflows

---

# Installation

```bash
git clone <repo-url>

cd project

uv venv
uv sync
```

---

# Environment Variables

Create `.env`:

```env
GEMINI_API_KEY=your_api_key
```

---

# Usage

## Initialize Processor

```python
from smart_pdf_processor import SmartPDFProcessor

processor = SmartPDFProcessor(
    gemini_api_key="YOUR_API_KEY",
    gemini_model="gemini-2.5-flash-lite",
    max_workers=1,
    document_type="book"
)
```

---

# Fast Ingestion

```python
chunks = processor.process_pdf_fast(
    "documents/ai_book.pdf"
)
```

Use when:
- Immediate querying is needed
- Large books
- Rapid indexing

---

# Rich Multimodal Ingestion

```python
chunks = processor.process_pdf_rich(
    "documents/ai_book.pdf"
)
```

Use when:
- Technical figures matter
- Research retrieval quality matters
- Background enrichment pipeline

---

# Inspect Extraction

```python
inspection = processor.inspect_extraction(
    "documents/paper.pdf"
)
```

Returns:
- text previews
- extracted tables
- image captions
- page-level inspection data

---

# Example Chunk Metadata

```json
{
  "document_type": "research_paper",
  "section_title": "Transformer Attention",
  "topic": "Self-attention scaling",
  "summary": "Explains scaled dot-product attention and multi-head attention.",
  "page_start": 12,
  "page_end": 14
}
```

---

# Design Goals

This project is designed for:
- AI-powered research assistants
- Cross-paper semantic reasoning
- Cross-book retrieval
- Multimodal RAG systems
- Research memory systems
- Figure-grounded retrieval
- Semantic academic search

---

# Planned Improvements

- Stable document/chunk IDs
- Persistent image storage
- Async task queues
- Hybrid retrieval (vector + BM25)
- Citation-aware retrieval
- Knowledge graph integration
- Cross-document semantic linking
- Local VLM fallback pipelines
- Reranking systems

---

# Why This Project Is Different

Most RAG pipelines:
- chunk plain text
- ignore figures
- ignore tables
- lack semantic metadata

This system:
- semantically enriches chunks
- understands technical figures
- injects multimodal context into retrieval
- progressively upgrades document quality
- supports research-grade retrieval workflows

---

# Future Direction

This architecture is evolving toward:
- multimodal research memory systems
- agentic research assistants
- semantic knowledge graphs
- citation-aware AI systems
- cross-document reasoning engines

---

# Example Use Cases

- AI/ML textbook retrieval
- Research paper comparison
- Technical diagram search
- Semantic literature review systems
- Academic assistant pipelines
- Knowledge-grounded AI agents
