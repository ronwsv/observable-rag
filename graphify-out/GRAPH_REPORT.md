# Graph Report - RAG_ZANG  (2026-09-28)

## Corpus Check
- Corpus is ~15,986 words - fits in a single context window. You may not need a graph.

## Summary
- 427 nodes · 811 edges · 21 communities (19 shown, 2 thin omitted)
- Extraction: 87% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 101 edges (avg confidence: 0.9)
- Token cost: 86,484 input · 0 output

## Community Hubs (Navigation)
- LLM Provider Implementations
- LangGraph Orchestration
- Observability & Cost Tracing
- Chunking & LangChain Retriever
- FastAPI & MCP Server
- Config & Eval Harness
- Embedding Providers
- Vector Store & Retrieval
- CLI Commands
- Lambda Handler & API Tests
- RAG Evaluation Concepts
- Chunking, Prompting & Serverless Docs
- AI Architecture Pattern Doc
- Project Features & CD
- Agents & AI Gateway
- RAG Fundamentals
- Embeddings & FAISS
- Hybrid Search & Local Stack
- LLM Observability Concepts
- Package Root

## God Nodes (most connected - your core abstractions)
1. `VectorStore` - 22 edges
2. `Padrao de Arquitetura - Sistemas de IA/Chat/RAG` - 22 edges
3. `build_pipeline()` - 20 edges
4. `Chunk` - 17 edges
5. `LLMResult` - 17 edges
6. `build_embedding_provider()` - 17 edges
7. `get_settings()` - 16 edges
8. `EmbeddingProvider` - 16 edges
9. `Retriever` - 16 edges
10. `Observable RAG README` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Hexagonal / Ports & Adapters` --semantically_similar_to--> `Provider-agnostic LLM/Embedding Backends`  [INFERRED] [semantically similar]
  padrao-arquitetura-ia (1).md → README.md
- `LangGraph State / Nodes / Conditional Edges` --semantically_similar_to--> `LangGraph State-machine Orchestrator`  [INFERRED] [semantically similar]
  padrao-arquitetura-ia (1).md → README.md
- `test_bedrock_embedding_reports_titan_dim()` --calls--> `build_embedding_provider()`  [INFERRED]
  tests/test_bedrock_provider.py → src/gaprag/providers/embeddings.py
- `test_gemini_embedding_reports_dim()` --calls--> `build_embedding_provider()`  [INFERRED]
  tests/test_gemini_provider.py → src/gaprag/providers/embeddings.py
- `Padrao de Arquitetura - Sistemas de IA/Chat/RAG` --conceptually_related_to--> `Observable RAG`  [AMBIGUOUS]
  padrao-arquitetura-ia (1).md → README.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Offline hermetic run (hash embeddings + mock LLM)** — readme_hash_embedding_backend, readme_mock_llm_provider, _github_workflows_ci_test, deploy_template_observableragfunction, docker_compose_app [INFERRED 0.85]
- **Retrieval metrics computed by eval harness** — data_corpus_evaluating_rag_systems_hit_rate_at_k, data_corpus_evaluating_rag_systems_mrr, data_corpus_evaluating_rag_systems_precision_at_k, evals_readme_run_eval_harness, evals_readme_dataset_jsonl [INFERRED 0.95]
- **Serverless deploy: API Gateway -> Lambda (Mangum) via SAM** — deploy_template, deploy_template_observableragfunction, deploy_readme_mangum_adapter, deploy_readme_api_gateway_http_api, deploy_requirements [EXTRACTED 1.00]

## Communities (21 total, 2 thin omitted)

### Community 0 - "LLM Provider Implementations"
Cohesion: 0.07
Nodes (28): httpx, approx_tokens(), Cheap token estimate (~4 chars/token) for providers that do not report usage., LLMResult, The text a model returned plus its token usage (for cost/latency tracing)., Provider registry: embeddings and LLMs behind a common interface., AnthropicLLM, BedrockLLM (+20 more)

### Community 1 - "LangGraph Orchestration"
Cohesion: 0.08
Nodes (24): json, Protocol, re, build_rag_graph(), RagState, LangGraph orchestration of the agentic RAG flow. The same route -> retrieve ->…, State threaded through the graph; each node returns a partial update., Build and compile the LangGraph agent for the RAG flow. (+16 more)

### Community 2 - "Observability & Cost Tracing"
Cohesion: 0.08
Nodes (25): contextlib, logging, _emit_langfuse(), estimate_cost_usd(), Lightweight observability: per-request tracing, structured logs, cost…, Write one structured log line and forward to Langfuse if configured., Best-effort Langfuse export. No-op if the extra or keys are missing., Context manager yielding a callable that returns elapsed milliseconds. (+17 more)

### Community 3 - "Chunking & LangChain Retriever"
Cohesion: 0.09
Nodes (24): dataclasses, Chunk, chunk_markdown(), Structure-aware markdown chunking. Documents are split on headings first, then…, A retrievable passage plus the metadata needed for citation and debugging., Text actually embedded: heading prefixed so the passage keeps its context., Split ``text`` into character windows of ``size`` with ``overlap`` between them., Chunk one markdown document into a list of :class:`Chunk`. (+16 more)

### Community 4 - "FastAPI & MCP Server"
Cohesion: 0.10
Nodes (30): Any, BaseModel, FastAPI, get, mcp_server_fastmcp, mcp_server_mcpserver, post, pydantic (+22 more)

### Community 5 - "Config & Eval Harness"
Cohesion: 0.11
Nodes (29): BaseSettings, evaluate_generation(), evaluate_retrieval(), load_dataset(), main(), Evaluation harness for the RAG pipeline. Retrieval quality (always, no LLM…, Optional: generate answers and LLM-judge their faithfulness. Needs a real LLM., write_reports() (+21 more)

### Community 6 - "Embedding Providers"
Cohesion: 0.08
Nodes (19): collections_abc, hashlib, numpy, l2_normalize(), ndarray, Provider protocols and shared result types. Both LLM and embedding backends are…, Return a float32 array of shape ``(len(texts), dim)``, L2-normalized., L2-normalize rows, guarding against division by zero. (+11 more)

### Community 7 - "Vector Store & Retrieval"
Cohesion: 0.10
Nodes (16): HashEmbedding, Deterministic hashed bag-of-words embedding (the "feature hashing" trick). Each…, Retriever, ndarray, Path, Holds chunk metadata and their embeddings, and searches by cosine similarity., Return the ``k`` most similar chunks with their inner-product scores., VectorStore (+8 more)

### Community 8 - "CLI Commands"
Cohesion: 0.12
Nodes (21): command, rich_console, rich_panel, rich_table, ask(), eval(), ingest(), mcp() (+13 more)

### Community 9 - "Lambda Handler & API Tests"
Cohesion: 0.09
Nodes (9): AWS Lambda entry point. Adapts the FastAPI ASGI app to AWS Lambda + API Gateway…, fastapi_testclient, mangum, pytest, Observable RAG — a production-grade, evaluated and observable RAG service.…, Tests for the optional LangChain retrieval backend. Skipped automatically when…, test_pipeline_runs_on_langchain_backend(), MCP server wiring (no pipeline build). Skipped when the mcp SDK is absent. (+1 more)

### Community 10 - "RAG Evaluation Concepts"
Cohesion: 0.16
Nodes (18): CI Workflow, CI test job (lint, pytest, retrieval eval), Evaluating RAG Systems (corpus), Versioned Evaluation Set, Faithfulness (Groundedness), LLM-as-Judge, Mean Reciprocal Rank (MRR), Precision @ k (+10 more)

### Community 11 - "Chunking, Prompting & Serverless Docs"
Cohesion: 0.12
Nodes (18): Chunking Strategies (corpus), Chunk Metadata (source, heading, chunk id), Chunk Size and Overlap, Index as Reproducible Derived Data, Prompt Engineering for RAG (corpus), Answer-only-from-Context Guardrail, Low Temperature for Factual RAG, Prompt Injection (+10 more)

### Community 12 - "AI Architecture Pattern Doc"
Cohesion: 0.16
Nodes (15): Padrao de Arquitetura - Sistemas de IA/Chat/RAG, Antipadroes a Evitar, Arquitetura em Camadas (Entrada, API, Orquestracao, Conhecimento, Integracoes, Persistencia, Mensageria, Governanca), Design Patterns aplicados a IA (Strategy, Adapter, Facade, ...), Hexagonal / Ports & Adapters, KAG (Knowledge-Augmented Generation), LangGraph State / Nodes / Conditional Edges, LangGraph vs CrewAI / Multi-agente (+7 more)

### Community 13 - "Project Features & CD"
Cohesion: 0.27
Nodes (10): Publish Image Workflow (GHCR CD), docker job (buildx + build-push to ghcr.io), Observable RAG README, Agentic Query Router (retrieve vs direct), AWS Bedrock Provider (Converse API + Titan), Google Gemini Provider, GHCR Docker Image (observable-rag), LangGraph State-machine Orchestrator (+2 more)

### Community 14 - "Agents & AI Gateway"
Cohesion: 0.22
Nodes (10): Agents and Tool Use (corpus), Agentic RAG, Function Calling / Tool Use, Query Routing, Keeping Agents Reliable (validate, log, fallback), AI Gateway (cost control), Model Routing por Complexidade, Resiliencia (retry, circuit breaker, timeout, fallback) (+2 more)

### Community 15 - "RAG Fundamentals"
Cohesion: 0.25
Nodes (9): Structure-aware Chunking, Hit Rate @ k, RAG Fundamentals (corpus), RAG Failure Modes (retrieval miss, context dilution, lost in the middle), Retrieval-Augmented Generation (RAG), RAG Pipeline (ingestion, retrieval, generation), RAG vs Fine-tuning, Quando usar RAG vs Fine-tuning (+1 more)

### Community 16 - "Embeddings & FAISS"
Cohesion: 0.33
Nodes (7): Embeddings and Vector Search (corpus), Approximate Indexes (IVF, HNSW), Cosine Similarity / Normalized Inner Product, Embedding (dense vector), FAISS IndexFlatIP, Serverless Production Trade-offs (binary deps, secrets, cold starts, cost), FAISS Vector Store with NumPy Fallback

### Community 17 - "Hybrid Search & Local Stack"
Cohesion: 0.33
Nodes (7): Hybrid Search (dense + BM25), Docker Compose Local Stack, app service (RAG API), ollama service, Busca Hibrida + Re-ranking, Fluxo RAG com Re-ranking, Hash Lexical Embedding Backend

### Community 18 - "LLM Observability Concepts"
Cohesion: 0.47
Nodes (6): LLM Observability (corpus), Per-request Tracing (inputs, retrieval, latency, tokens, cost), Structured JSON Logging with Request ID, Tracing Tools (Langfuse, LangSmith, Phoenix), Langfuse Trace Export, Per-request Structured JSON Trace

## Ambiguous Edges - Review These
- `Observable RAG` → `Padrao de Arquitetura - Sistemas de IA/Chat/RAG`  [AMBIGUOUS]
  padrao-arquitetura-ia (1).md · relation: conceptually_related_to
- `Hash Lexical Embedding Backend` → `Hybrid Search (dense + BM25)`  [AMBIGUOUS]
  README.md · relation: conceptually_related_to

## Knowledge Gaps
- **14 isolated node(s):** `gaprag`, `retrieve(query, k) -> [RetrievedChunk] Contract`, `AWS Bedrock Provider (Converse API + Titan)`, `Google Gemini Provider`, `Function Calling / Tool Use` (+9 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 155 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `Observable RAG` and `Padrao de Arquitetura - Sistemas de IA/Chat/RAG`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Hash Lexical Embedding Backend` and `Hybrid Search (dense + BM25)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `build_pipeline()` connect `FastAPI & MCP Server` to `LLM Provider Implementations`, `LangGraph Orchestration`, `Observability & Cost Tracing`, `Chunking & LangChain Retriever`, `Config & Eval Harness`, `Vector Store & Retrieval`, `CLI Commands`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Why does `VectorStore` connect `Vector Store & Retrieval` to `Observability & Cost Tracing`, `Chunking & LangChain Retriever`, `FastAPI & MCP Server`, `Config & Eval Harness`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Why does `build_embedding_provider()` connect `Config & Eval Harness` to `LLM Provider Implementations`, `Observability & Cost Tracing`, `Chunking & LangChain Retriever`, `FastAPI & MCP Server`, `Embedding Providers`, `Vector Store & Retrieval`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `VectorStore` (e.g. with `evaluate_generation()` and `evaluate_retrieval()`) actually correct?**
  _`VectorStore` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `build_pipeline()` (e.g. with `Settings` and `VectorStore`) actually correct?**
  _`build_pipeline()` has 2 INFERRED edges - model-reasoned connections that need verification._