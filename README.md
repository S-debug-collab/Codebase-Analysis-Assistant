# Codebase Analysis Assistant

## Overview

Codebase Analysis Assistant is an AI-powered RAG-based application that helps developers understand, explore, and analyze software repositories using natural language. The system combines Hybrid Retrieval with an LLM to generate repository-aware responses, provides dependency-based impact analysis, and grounds every answer with deterministic citations from the source code.

## Features

* RAG-based repository analysis for natural language code understanding.
* Hybrid Retrieval using FAISS and BM25 for accurate code search.
* Cross-Encoder Reranking for improved retrieval relevance.
* Repository Intelligence to extract classes, functions, imports, and dependencies.
* Dependency Graph-based Impact Analysis to identify affected files, services, APIs, and tests.
* Deterministic citations with exact file names, functions, and line ranges.
* Interactive Streamlit interface for analyzing software repositories.

## Architecture

```text
Repository
     │
     ▼
Repository Ingestion
     │
     ▼
Tree-sitter Code Parsing
     │
     ▼
Repository Intelligence
     │
     ▼
Sentence Transformers Embeddings
     │
     ▼
FAISS Vector Store
     │
     ▼
Hybrid Retrieval (FAISS + BM25)
     │
     ▼
Cross-Encoder Reranking
     │
     ▼
Google Gemini API
     │
     ▼
Repository-aware Answer
     │
     ▼
Deterministic Citations & Impact Analysis
```

## Tech Stack

* Python
* Streamlit
* LlamaIndex
* FAISS
* Sentence Transformers
* BM25
* Tree-sitter
* Google Gemini API

## Installation

```bash
git clone <repository-url>
cd <repository>

pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=YOUR_API_KEY
LLM_PROVIDER=gemini
```

Run the application:

```bash
streamlit run app.py
```

## Example Queries

* Explain the authentication flow.
* Describe the project architecture.
* How does the login API work?
* What depends on AuthService?
* What could break if I modify UserController?
* Explain the repository structure.
* Trace the request flow from frontend to database.

## Project Structure

```text
src/
├── ingest.py
├── query_engine.py
├── hybrid_retriever.py
├── dependency_graph.py
├── impact_analysis.py
├── code_intel.py
├── llm_providers.py
└── config.py

app.py
storage/
```
