# vector-scan

Index local files in SQLite and search them with text using a llama.cpp
embedding server. The CLI uses only the Python standard library.

## Docker

```sh
docker build -t vector-scan .
docker volume create vector-scan-data
docker volume create vector-scan-models

docker run --rm \
  --mount "type=bind,src=$PWD/documents,dst=/files,readonly" \
  --mount "type=volume,src=vector-scan-data,dst=/data" \
  --mount "type=volume,src=vector-scan-models,dst=/models" \
  vector-scan scan --path /files

docker run --rm \
  --mount "type=volume,src=vector-scan-data,dst=/data" \
  --mount "type=volume,src=vector-scan-models,dst=/models" \
  vector-scan search "a photo of a lighthouse" --limit 5
```

The image bundles a CPU build of llama.cpp, pinned to b13004 by default.
On first local use, llama.cpp downloads the BF16 model and projector from
Hugging Face. The model volume retains these downloads between runs. With
`VECTOR_SCAN_URL` set, the CLI uses that endpoint and does not start a child
process or download models.

Keep the input mount at the same container path across scans. Results report
absolute paths as seen by the scanner.

Run locally from this directory with Python 3.10+ using
`python -m vector_scan scan --path ./documents` and
`python -m vector_scan search "a photo of a lighthouse"`.

| Environment variable | Default |
| --- | --- |
| `VECTOR_SCAN_URL` | Unset, so the CLI starts a local server |
| `VECTOR_SCAN_PORT` | `9931` for managed local mode, overridden by `--port` |
| `VECTOR_SCAN_STARTUP_TIMEOUT` | `600` seconds for download and startup |
| `VECTOR_SCAN_REQUEST_TIMEOUT` | HTTP timeout in seconds per embedding request, `300` in managed local mode and `60` with an explicit URL |
| `VECTOR_SCAN_MODEL` | `embeddinggemma-2` |
| `VECTOR_SCAN_API_KEY` | Unset |
| `VECTOR_SCAN_DB` | `./vector-scan.sqlite3` locally, `/data/index.sqlite3` in Docker |

For native local mode, install `llama-server` or `llama` on your PATH. If the
default port is occupied, use a different one:

```sh
python -m vector_scan search "a photo of a lighthouse" --port 9940
```

To use an already running instance, set `VECTOR_SCAN_URL` to its URL.
The CLI stops only the server it starts. The managed server uses
EmbeddingGemma 2 BF16 with mean pooling. Use the same model alias and a
compatible embedding configuration when sharing an index with a remote scanner.

Pass overrides to Docker with `--env NAME` after exporting them in your shell.
The URL is the server base URL. The client calls `/v1/embeddings`. The server
receives file contents and search queries. PNG and JPEG require a llama.cpp
build and model configuration that accept image input at this endpoint.

## Index behavior

- The scanner handles UTF-8 text files with extensions TXT, MD, RST, LOG, CSV,
  TSV, JSON, YAML and YML, plus PNG, JPG and JPEG. It skips symlinks inside the
  scan root. Blank text files have no searchable chunks.
- Unchanged paths use size and nanosecond mtime as a fast check. Changed and
  new paths use SHA-256 of the bytes to reuse embeddings. Successful traversal
  removes missing paths under the scan root. Cached embeddings remain
  available if the same content is rediscovered.
- A file that fails to update keeps its last indexed contents, if any.
  The scan reports file errors and returns a nonzero exit status.
- Search uses exact cosine similarity and the best chunk per file. Duplicate
  paths are returned individually. If the model behind the same alias changes,
  use a fresh database or a new model alias.
- A future web UI can call `scan(store, embedder, root)` and
  `search(store, embedder, query)` in `vector_scan.index`. These functions
  depend on the `IndexStore` interface in `vector_scan.storage`. The CLI
  opens a `SQLiteStore` from `vector_scan.sqlite_store`. Existing index
  files use the same schema and vector format.

[llama.cpp embedding API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1embeddings-openai-compatible-embeddings-api)
