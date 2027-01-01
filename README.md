# vector-scan

Index local files in SQLite and search them with text using a llama.cpp
embedding server. Search uses the sqlite-vec extension for exact cosine
ranking. The web UI uses Jinja.

Set `VECTOR_SCAN_URL` to the base URL of a running llama.cpp embedding
server for CLI scans and searches. The web UI can use that URL or an endpoint
saved on its Endpoints page. In Docker, use a URL reachable from inside the
scanner container.

## Docker

```sh
docker build -t vector-scan .
docker volume create vector-scan-data
export VECTOR_SCAN_URL=https://llamacpp.example.com

docker run --rm --env VECTOR_SCAN_URL \
  --mount "type=bind,src=$PWD/documents,dst=/files,readonly" \
  --mount "type=volume,src=vector-scan-data,dst=/data" \
  vector-scan scan --path /files

docker run --rm --env VECTOR_SCAN_URL \
  --mount "type=volume,src=vector-scan-data,dst=/data" \
  vector-scan search "a photo of a lighthouse" --limit 5
```

Keep the input mount at the same container path across scans. Results report
absolute paths as seen by the scanner.

For native use, install dependencies with `python -m pip install -r requirements.txt`
in a Python 3.10+ environment with SQLite extension loading enabled. Then run
`python -m vector_scan scan --path ./documents` or
`python -m vector_scan search "a photo of a lighthouse"`. The Docker image
includes the dependencies.

| Environment variable | Default |
| --- | --- |
| `VECTOR_SCAN_URL` | Required for CLI scan, CLI search, and read-only web mode. Optional web fallback otherwise. |
| `VECTOR_SCAN_REQUEST_TIMEOUT` | `60` seconds per embedding request |
| `VECTOR_SCAN_MODEL` | `embeddinggemma-2` |
| `VECTOR_SCAN_API_KEY` | Unset |
| `VECTOR_SCAN_DB` | `./vector-scan.sqlite3` locally, `/data/index.sqlite3` in Docker |

Use the same model alias and a compatible embedding configuration when
sharing an index across servers.

Pass overrides to Docker with `--env NAME` after exporting them in your shell.
The URL is the server base URL. The client calls `/v1/embeddings`. The server
receives file contents and search queries. PNG, JPEG, GIF, WebP, and AVIF require
a llama.cpp build and model configuration that accept image input at this endpoint.
Vector Scan uses Pillow to convert the first frame of WebP and AVIF files to
PNG in memory for embedding. Previews and downloads use the original files.
Animated GIFs are sent as images, so llama.cpp's image decoder embeds the
first frame. Browser previews can still show the animation.

## Web search

Web templates live in `vector_scan/templates/`.

Populate the index with `scan` or through the Scan page. Start the web UI
with the same `VECTOR_SCAN_MODEL` and `VECTOR_SCAN_DB` as the CLI.

```sh
python -m vector_scan serve --host 127.0.0.1 --port 8080 --media-root ./documents
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). The UI shows cosine scores for the top 10, 50, or 100 matches. The optional
path filter matches a case-insensitive substring of the full indexed path.
The file type selector offers All files, Images, and Documents. An image preview is available when its
indexed path resolves to an existing image inside an allowed media root.
Repeat `--media-root` to allow more directories. Click a thumbnail to open the
GLightbox gallery. The browser loads GLightbox from jsDelivr and can still
open the original image in a new tab if the CDN is unavailable.

In Docker, mount the database volume and the media at the same container
paths used for the scan:

```sh
docker run --rm --env VECTOR_SCAN_URL \
  --publish 127.0.0.1:8080:8080 \
  --mount "type=volume,src=vector-scan-data,dst=/data" \
  --mount "type=bind,src=$PWD/documents,dst=/files,readonly" \
  vector-scan serve --host 0.0.0.0 --port 8080 --media-root /files
```

The web UI serves image previews from the original files. It has no login.
Keep it on loopback or restrict access to trusted users through your existing
network or proxy.

Click **Find similar** on a result to search using its stored vector.
For a text result, this uses the best-matching chunk. The source file is
omitted, and copies at other paths can still appear. The path and file type filters,
result count, image previews, and gallery also work in this mode. Similarity
search uses SQLite alone and works even if llama.cpp is unavailable. Open
similarity links remain valid until the web server restarts or the source
changes in the index.

Successful web searches log the number of vectors scored and results returned,
plus embedding, ranking, page, and total times in milliseconds. Similarity
searches have zero embedding time. Page time covers server-side result
preparation and the HTML response. Preview downloads are separate requests.

## Web endpoints

Open **Endpoints** to add or delete server URLs. Choose a radio button and
click **Set active endpoint**. The choice is stored in SQLite and persists
across restarts. Web searches and scans use it when they begin. Deleting the
active entry falls back to `VECTOR_SCAN_URL` if configured.

The endpoint controls need a writable database. To keep a search-only
deployment on a read-only volume, use `serve --read-only` with an existing
index and `VECTOR_SCAN_URL` set. The deployment API key is only used for the
URL configured in `VECTOR_SCAN_URL`. Saved URLs use the existing model alias,
so choose servers with compatible embeddings when sharing an index.

## Web scans

Enable the Scan page by passing one or more `--scan-root` options. The web
process can save and scan directories within those roots. Use absolute paths
as seen by the scanner container. Preview roots are configured separately.

```sh
python -m vector_scan serve --scan-root /images --media-root /images
```

In Docker, add `--scan-root /files` to the `serve` command from the web
search example. Source mounts can stay read-only. Run one web scan worker per database on a POSIX host or
in Docker.

The Scan page lets you add or remove directories, queue scans, and see the
current file, elapsed embedding time, counts, and recent errors. Removing a
saved directory leaves its indexed files and previous jobs available. On
restart an unfinished running job is marked interrupted. Queue a new scan to
reuse already committed embeddings. Queued jobs persist across restarts.
The two scan management tables are created on startup when scans are enabled.
Search-only deployments can use `--read-only` with a read-only database mount.

## Index behavior

- The scanner handles UTF-8 text files with extensions TXT, MD, RST, LOG, CSV,
  TSV, JSON, YAML and YML, plus PNG, JPG, JPEG, GIF, WebP and AVIF. It skips symlinks
  inside the scan root. Blank text files have no searchable chunks.
- Unchanged paths use size and nanosecond mtime as a fast check. Changed and
  new paths use SHA-256 of the bytes to reuse embeddings. Successful traversal
  removes missing paths under the scan root. Cached embeddings remain
  available if the same content is rediscovered.
- Each completed file is committed before the next embedding request. Search
  can read the index during a scan, and restarting an interrupted scan can
  reuse the completed work.
- A file that fails to update keeps its last indexed contents, if any.
  The scan reports file errors and returns a nonzero exit status.
- Search uses exact cosine similarity inside SQLite and the best chunk per file. Duplicate
  paths are returned individually. If the model behind the same alias changes,
  use a fresh database or a new model alias.
- A future web UI can call `scan(store, embedder, root)` and
  `search(store, embedder, query)` in `vector_scan.index`. These functions
  depend on the `IndexStore` interface in `vector_scan.storage`. The CLI
  opens a `SQLiteStore` from `vector_scan.sqlite_store`. Existing index
  files use the same schema and vector format.

## Development

See the [database schema](docs/database.md) for the table relationships, storage
format, and scan and search behaviour.

[llama.cpp embedding API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1embeddings-openai-compatible-embeddings-api)
