# RAG pipeline

```
PDF bytes -> validate -> extract (per page) -> clean -> chunk -> embed -> store (pgvector) ... query -> embed -> top-k cosine -> threshold
```
Code: `backend/app/rag/` (`extraction.py`, `cleaning.py`, `chunking.py`, `embeddings.py`, `retriever.py`), orchestrated by
`backend/app/services/ingestion.py`.

## 1. Validation (`services/ingestion.py`)
Extension is `.pdf`, size within `MAX_UPLOAD_MB`, non-empty, and the content starts with `%PDF-` (the extension and client
content-type are not trusted). Filenames are sanitised for display; the stored file name is a server-generated UUID. Encrypted and
over-long (`MAX_PDF_PAGES`) files are rejected. Duplicates are detected by SHA-256 of the bytes.

## 2. Extraction (`extraction.py`)
pypdf extracts text page by page, keeping 1-based page numbers, plus the PDF's title/author metadata. A PDF with no text layer
(a scan) is rejected with a message explaining that OCR is not supported.

## 3. Cleaning (`cleaning.py`)
- Unicode NFKC (expands ligatures such as "fi"), control characters removed, hyphenated line breaks repaired.
- **Repeated headers/footers and bare page numbers** are removed by looking at the first/last two lines of every page (a line
  that repeats on at least half the pages, after replacing digits, is boilerplate).
- **Reflow:** wrapped prose lines are joined into paragraphs; headings, bullets and **table rows stay on their own lines**,
  because financial figures are the facts users ask about most.

## 4. Chunking (`chunking.py`)
Structure-aware rather than fixed-size:
- Chunks **never cross a page**, so every citation names exactly one page.
- A **heading** starts a new chunk and is stored as `section_title`; it is also prepended to the text that is embedded, so
  "Revenue rose 12%" still knows it came from "Risk Factors".
- Splits fall on paragraph/sentence boundaries; a ~40-word sentence-level **overlap** keeps facts that straddle a split retrievable;
  a tiny trailing fragment is folded into the previous chunk. Target 200 words, hard maximum 300 (configurable).
- Table header lines (`Metric FY2025 FY2024`) are treated as table lines, **not** headings, so the column labels stay in the same
  chunk as the rows. (Found and fixed while building the evaluation corpus; covered by regression tests.)

## 5. Embeddings (`embeddings.py`)
`SentenceTransformerEmbedder` (default `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, normalised vectors) behind an
`Embedder` protocol, so the model is a configuration change. The model is loaded lazily and baked into the Docker image.
A `HashingEmbedder` exists **for tests only** (signed feature hashing of words; it measures word overlap, not meaning) and is
rejected when `APP_ENV=production`.

## 6. Storage
`document_chunks` holds text, page, section, word count and the vector, with an **HNSW index** (`vector_cosine_ops`) and a unique
`(document_id, chunk_index)`. Document, chunks and file are written in one transaction.

## 7. Retrieval (`retriever.py`)
`Retriever` is a protocol; `PgVectorRetriever` embeds the query and runs a cosine-distance `ORDER BY ... LIMIT k`, optionally
restricted to selected documents. Each result carries document, page, section, chunk id and a similarity score. The agent keeps
passages scoring at least `EVIDENCE_MIN_SCORE`; exact-text and metadata matches (which have no score) count as strong evidence.

### Calibrating the threshold
Similarity scales differ between embedders, so the threshold must be tuned. `evaluation/scripts/eval_retrieval.py` sweeps it and
reports, for each value, the share of answerable questions that still pass and the share of unanswerable ones that are refused.
Reference run with the *test* embedder: 0.20 passes only 33% of answerable questions (it needs about 0.05), which is why the
default is documented as untuned for MiniLM.

## Known limitations
- **Scanned PDFs:** rejected, no OCR.
- **Tables:** read as text lines. A wrapped *prose* line containing two or more numbers looks like a table row; its text is kept in
  the chunk and embedded, only its line break differs (pinned by a test).
- **Heading detection is heuristic** (casing, length, numbering). Unusual heading styles can be missed or over-detected.
- **Multi-column page layouts** may interleave columns in the extracted text.
- **Section spanning pages:** split at the page boundary by design.
- **Duplicates** are by exact bytes only.
- **Retrieval is purely semantic** at the search step: exact figures are better found through `query_document_database`
  (`search_text`), which the agent can choose.
