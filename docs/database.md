# Database schema

Vector Scan stores the file index and web settings in one SQLite database. The
schema definitions live in [the SQLite store](../vector_scan/sqlite_store.py),
[scan jobs](../vector_scan/scan_jobs.py), and [endpoint settings](../vector_scan/endpoints.py).

## Relationships

```mermaid
flowchart LR
    files["files"] -->|hash and media_type| documents["documents"]
    documents -->|configuration, hash and media_type| embeddings["embeddings"]
    scan_directories["scan_directories"] -->|path copied when queued| scan_jobs["scan_jobs"]
    embedding_endpoints["embedding_endpoints"]
```

The arrows show relationships managed by the application. The schema declares
no foreign keys. Several file paths can refer to the same content, and that
content can have one document row per embedding configuration. A document can
have zero or more embeddings. A saved directory can have several historical
jobs. Each job stores its directory path so its history survives removal of
the saved directory. Endpoint URLs are stored independently of the index.

## Index tables

| Table | Primary key | Contents |
| --- | --- | --- |
| `files` | `path` | Absolute path as seen by the scanner, nanosecond modification time (`mtime_ns`), size in bytes (`size`), SHA-256 of the file bytes (`hash`), and `media_type`. |
| `documents` | `(configuration, hash, media_type)` | Records that a piece of content was processed for an embedding configuration. A blank text file gets a document row with zero embeddings. |
| `embeddings` | `(configuration, hash, media_type, chunk)` | One vector per zero-based chunk. The `vector` BLOB contains little-endian 32-bit floats. Images currently have one chunk. |

The content key is `(hash, media_type)`. `files_content` indexes those two
columns so the ranker can find every path that refers to a vector. The
`configuration` value is a JSON array containing the model alias and the
embedding recipe version, currently `1`. Servers using the same alias share
that configuration. Use compatible embeddings when switching endpoints.

### Scanning and search

- The scanner uses size and modification time to skip unchanged files. It
  hashes new or changed files so duplicate and renamed files can reuse vectors.
- Each completed file is committed in its own transaction. Embedding requests
  run outside the write transaction. An interrupted scan can reuse completed work.
- After a successful directory walk, the scanner removes stale paths under the
  scan root. The content and vector rows remain cached for future reuse.
- Search filters eligible paths and media types before scoring their live
  chunks with sqlite-vec. It uses the highest-scoring chunk per content item,
  then returns eligible file paths up to the requested limit. Matching copies
  are returned separately.
- **Find similar** reads the winning chunk from the selected result and uses it
  as the query vector. The source path is excluded from the new results.

## Web tables

| Table | Primary key | Contents |
| --- | --- | --- |
| `scan_directories` | `id` | Unique absolute paths saved in the Scan page. |
| `scan_jobs` | `id` | Directory path, job `status`, UTC queue/start/finish timestamps, current file, latest embedding duration in seconds, and counts for embedded, reused, unchanged, and removed files, plus a total error count. `errors` is a JSON array of up to ten recent messages. |
| `embedding_endpoints` | `id` | Unique llama.cpp base URLs and an `active` flag. The partial unique index allows at most one active endpoint. |

A partial unique index on `scan_jobs.directory` allows at most one queued or
running job per directory. The web worker preserves queued jobs across
restarts and marks previously running jobs as interrupted.

Writable web mode creates the endpoint table on startup. The scan tables are
created when web scans are enabled. With no active saved endpoint, web search
and scanning fall back to the deployment's `VECTOR_SCAN_URL` when it is set.

## Schema and embedding changes

The current schema definitions create missing tables and indexes on demand.
If a future change reshapes an existing table, add an explicit migration for
existing databases. If a change affects how vectors are generated, give it a
new embedding configuration so searches use vectors from the matching recipe.
