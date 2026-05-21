# Research RAG System

A modular academic RAG (Retrieval-Augmented Generation) system for research papers and books.

Supports:
- PDF ingestion
- section-aware chunking
- semantic enrichment
- equation-aware retrieval
- Chroma Cloud vector storage
- fast + accurate retrieval modes
- streaming responses
- retrieval/answer evaluation

---

# Features

## Smart PDF Processing

Two-tier ingestion pipeline.

### Fast Tier
- PyPDFLoader text extraction
- pdfplumber table extraction
- structure-aware chunking
- no LLM calls
- instant ingestion

### Rich Tier
- pymupdf4llm extraction
- Gemini image captioning
- semantic enrichment via Groq
- equation-aware metadata
- richer retrieval quality

---

# Architecture

```text
smartpdfprocessor/
├── processor.py
├── chunker.py
├── enrichment.py
├── cleaner.py
├── equation_extractor.py
├── structure_detector.py
├── text_extractor.py
├── table_extractor.py
├── image_captioner.py
├── metadata.py
```

---

# Retrieval Pipeline

## Fast Mode

Optimized for:
- voice agents
- low latency
- real-time chat

Pipeline:

```text
query
→ embedding retrieval
→ answer generation
```

---

## Accurate Mode

Optimized for:
- research QA
- difficult reasoning
- equation-heavy queries

Pipeline:

```text
query
→ query rewrite
→ retrieval
→ reranking
→ answer generation
```

---

# Chunking Strategy

The system uses structure-aware chunking.

Depending on document structure:
- section-based chunking
- header-based chunking
- recursive text splitting fallback

Metadata stored per chunk:

```python
{
    "section_title": "...",
    "topic": "...",
    "summary": "...",
    "contains_equation": True,
    "equation_description": "...",
    "page_start": 1,
    "page_end": 2,
}
```

---

# Equation-Aware Retrieval

The system detects equation-heavy chunks and augments embeddings using semantic equation descriptions.

Example:

```text
MultiHead(Q,K,V) = Concat(head1,...,headh)WO
```

becomes:

```text
Defines multi-head attention as concatenating outputs from
parallel attention heads followed by a learned projection.
```

This improves retrieval for:
- mathematical queries
- symbolic formulas
- technical explanations

---

# Vector Database

Uses:
- ChromaDB Cloud
- OpenAI embeddings (`text-embedding-3-small`)

Supports:
- cloud-only deployment
- metadata filtering
- document deletion
- multi-document retrieval

---

# Models

## Retrieval + Answering
- Groq `openai/gpt-oss-120b`
- Groq `openai/gpt-oss-20b`
- Groq `llama-3.1-8b-instant`

## Image Captioning
- Gemini 2.5 Flash Lite

## Embeddings
- OpenAI `text-embedding-3-small`

---

# Evaluation System

Includes:
- retrieval evaluation
- answer evaluation
- Gradio dashboard

Metrics:
- MRR
- nDCG
- keyword coverage
- accuracy
- completeness
- relevance

---

# Streaming Support

Supports token streaming for:
- voice agents
- real-time UI
- conversational interfaces

---

# Current Retrieval Improvements

Implemented:
- section-aware chunking
- metadata enrichment
- reranking
- equation-aware metadata
- reference filtering
- semantic query rewriting

Planned:
- hybrid retrieval (BM25 + vectors)
- cross-encoder reranking
- table-aware retrieval
- figure-aware retrieval
- equation-specific indexing

---

# Installation

```bash
uv sync
```

---

# Environment Variables

```env
OPENAI_API_KEY=
GROQ_API_KEY=
GEMINI_API_KEY=

CHROMA_API_KEY=
CHROMA_TENANT=
CHROMA_DATABASE=
```

---

# Example Usage

## Ingestion

```python
processor = SmartPDFProcessor(
    gemini_api_key=GEMINI_API_KEY,
    groq_api_key=GROQ_API_KEY,
)

chunks = processor.process_pdf_rich("attention.pdf")
```

---

## Answering

```python
answer, chunks = answer_question(
    question="What architecture did the paper introduce?",
    mode="accurate",
    use_cloud=True,
)
```

---

## Streaming

```python
for token in stream_answer_question(
    question="Explain multi-head attention",
    mode="fast",
):
    print(token, end="")
```

---

# Current Status

The system is currently optimized for:
- academic PDFs
- research papers
- technical books
- equation-heavy documents

Focus areas:
- retrieval quality
- low-latency voice RAG
- modular ingestion architecture
- semantic chunk enrichment