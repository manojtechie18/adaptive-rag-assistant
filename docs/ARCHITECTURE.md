# Architecture

## 1. System overview

```mermaid
flowchart LR
    UI["Streamlit UI<br/>frontend/"] --> SVC["Service layer<br/>services/"]
    SVC --> ING["Ingestion pipeline"]
    SVC --> QRY["Query pipeline"]
    ING --> SQL[("SQLite<br/>users, documents, chunks, FTS5, chat")]
    ING --> VEC[("ChromaDB<br/>vectors")]
    QRY --> SQL
    QRY --> VEC
    QRY --> LLM["Ollama<br/>Qwen2.5 1.5B"]
    ING --> OCR["Tesseract"]
```

SQLite is the **source of truth**. ChromaDB is **derived** data and can be rebuilt from the chunk text
(`reconcile_index`). The UI never imports retrieval, chunking or storage.

## 2. Ingestion

```mermaid
flowchart TD
    A["Upload"] --> B["Validate: extension, size, safe name, SHA-256"]
    B --> C{"Same file already indexed?"}
    C -- yes --> X["Friendly duplicate error"]
    C -- no --> D["Detect real type from content"]
    D --> E["Analyze: pages, scanned pages, tables, headings, schema, language"]
    E --> F["Preprocessing router: text / table / OCR per page"]
    F --> G["Chunking router: strategy per block"]
    G --> H[("SQLite: chunks + FTS5")]
    H --> I["Embed in batches of 16"]
    I --> J[("ChromaDB with user_id metadata")]
```

Failures at any step mark the document `failed` and remove its file, chunks and vectors.

## 3. Question answering

```mermaid
flowchart TD
    Q["Question"] --> R["Query analyzer (rules)"]
    R -->|numeric or comparison| S["pandas on matching table"]
    S -->|no matching table| H
    R -->|exact fact| H["Hybrid: vectors + BM25, fused with RRF"]
    R -->|concept| M["Semantic search"]
    R -->|several parts| T["One hybrid search per part, merged"]
    S --> P["Prompt builder: redact, delimit, budget"]
    H --> F["Relevance floor + keyword overlap"]
    M --> F
    T --> F
    F -->|nothing relevant| N["Not found, LLM is not called"]
    F --> P
    P --> L["LLM (streamed)"]
    L --> V["Validator: citations, numbers"]
    V --> A["Answer + sources + warnings"]
```

## 4. Data model

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    DOCUMENTS ||--o{ CHUNKS : has
    DOCUMENTS ||--o{ PROCESSING_JOBS : tracks
    USERS ||--o{ CHAT_SESSIONS : has
    CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
```

`UNIQUE (user_id, sha256)` blocks duplicates. `ON DELETE CASCADE` plus triggers keep chunks and the
keyword index consistent with documents.

## 5. Key decisions

| Decision | Why | Alternative |
|---|---|---|
| Chunk target 200 tokens | MiniLM ignores text after 256 tokens (measured: 0.847 vs 0.112 similarity) | Larger chunks with a bigger embedder |
| Tokenizer of the embedder for counting | Counts match what the model reads | Word estimates |
| ChromaDB, not FAISS | Needs persistence, per-user filters and delete by document | FAISS for huge scale |
| SQLite FTS5 for BM25 | Persistent, no extra RAM | `rank_bm25` (in-memory) |
| Rule-based router | No latency or RAM cost, easy to test | LLM classifier (seconds on this CPU) |
| pandas for numbers | A 1.5B model cannot be trusted with arithmetic | Free-form text-to-SQL |
| No FastAPI | One process and one client, so an API adds complexity only | Add when a second client exists |
| Refuse when evidence is weak | Avoids made-up answers | Always answer |
| Redact instruction-like text | Measured: the model obeyed a hidden instruction before this | Larger model |

## 6. From prototype to production

| Concern | Prototype | Production |
|---|---|---|
| Scale | Hundreds of pages | Background workers, streaming extraction, queue |
| Vector store | Embedded ChromaDB | Qdrant or pgvector |
| Database | SQLite | PostgreSQL |
| LLM | 1.5B on CPU | Larger model on GPU, or a hosted private deployment |
| Auth | Local accounts | SSO, audit log |
| Tables | Loaded in memory | SQL tables per dataset |