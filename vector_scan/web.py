import base64
import hmac
import json
import secrets
import shutil
import sys
from contextlib import closing, nullcontext
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import fstat
from pathlib import Path
from struct import Struct
from time import perf_counter
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from .embedding import Embedder, EmbeddingError
from .endpoints import EndpointSettings, NoEndpointError
from .index import (
    IMAGE_TYPES, Match, SearchTimings, SourceNotIndexed, VectorReference, find_similar, search,
)
from .scan_jobs import ScanJobs
from .sqlite_store import SQLiteStore
from .storage import StorageError

PREVIEW_FILE_ID = Struct(">q")
SIMILARITY_FILE_CHUNK = Struct(">qq")
SIGNATURE_SIZE = 32
MAX_QUERY_LENGTH = 1000
MAX_FORM_BYTES = 16_384
MAX_FILENAME_FILTER_LENGTH = 255
RESULT_LIMITS = ("10", "50", "100")
DEFAULT_RESULT_LIMIT = RESULT_LIMITS[0]
FILE_TYPES = {
    "all": ("All files", ()),
    "images": ("Images", tuple(dict.fromkeys(IMAGE_TYPES.values()))),
    "documents": ("Documents", ("text/plain",)),
}
SEARCH_OPTIONS_ERROR = (
    f"Use at most {MAX_FILENAME_FILTER_LENGTH} path characters, choose a file type, and select 10, 50, or 100 results."
)


def _decode_reference(token: str, reference_size: int) -> tuple[bytes, bytes] | None:
    size = reference_size + SIGNATURE_SIZE
    if len(token) != (4 * size + 2) // 3:
        return None
    try:
        padded = token + "=" * (-len(token) % 4)
        payload = base64.b64decode(padded, altchars=b"-_", validate=True)
    except ValueError:
        return None
    if len(payload) != size:
        return None
    return payload[:reference_size], payload[reference_size:]


class SearchServer(ThreadingHTTPServer):
    def __init__(
        self, host: str, port: int, database: Path, embedder: Embedder, media_roots: list[Path], jobs: ScanJobs | None = None,
        endpoints: EndpointSettings | None = None,
    ):
        self.database = database.resolve()
        self.embedder = embedder
        self.media_roots = tuple(root.resolve(strict=True) for root in media_roots)
        for root in self.media_roots:
            if not root.is_dir():
                raise ValueError(f"Media root is not a directory: {root}")
        self.jobs = jobs
        self.endpoints = endpoints
        self.form_token = secrets.token_urlsafe()
        self.scan_script = Path(__file__).with_name("scan.js").read_bytes() if jobs else b""
        self.preview_key = secrets.token_bytes(32)
        self.similarity_key = secrets.token_bytes(32)
        self.templates = Environment(
            loader=FileSystemLoader(Path(__file__).with_name("templates")),
            autoescape=select_autoescape(("html",)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.lightbox_script = Path(__file__).with_name("lightbox.js").read_bytes()
        self.view_script = Path(__file__).with_name("view.js").read_bytes()
        self.stylesheet = Path(__file__).with_name("web.css").read_bytes()
        if jobs is None:
            with closing(SQLiteStore(self.database, read_only=True)) as store, store.transaction():
                # Check the existing index before accepting search-only requests.
                next(iter(store.files()), None)
                next(iter(store.live_vectors(embedder.configuration)), None)
        super().__init__((host, port), SearchHandler)

    def active_embedder(self) -> Embedder:
        return self.endpoints.embedder() if self.endpoints else self.embedder

    def image_path(self, raw_path: str) -> Path | None:
        try:
            indexed = Path(raw_path)
            if not indexed.is_absolute() or indexed.suffix.lower() not in IMAGE_TYPES:
                return None
            resolved = indexed.resolve(strict=True)
            if (
                resolved.suffix.lower() in IMAGE_TYPES
                and any(resolved.is_relative_to(root) for root in self.media_roots)
                and resolved.is_file()
            ):
                return resolved
        except (OSError, ValueError, RuntimeError):
            pass
        return None

    def preview_url(self, file_id: int, raw_path: str) -> str | None:
        if not self.media_roots or self.image_path(raw_path) is None:
            return None
        packed_id = PREVIEW_FILE_ID.pack(file_id)
        signature = hmac.digest(self.preview_key, packed_id + raw_path.encode(), "sha256")
        token = base64.urlsafe_b64encode(packed_id + signature).decode().rstrip("=")
        return f"/preview/{token}"

    def preview_path(self, token: str) -> Path | None:
        if not self.media_roots:
            return None
        parts = _decode_reference(token, PREVIEW_FILE_ID.size)
        if parts is None:
            return None
        packed_id, signature = parts
        file_id, = PREVIEW_FILE_ID.unpack(packed_id)
        with closing(SQLiteStore(self.database, read_only=True)) as store:
            file = store.get_file_by_id(file_id)
        if file is None:
            return None
        # Binding the signature to the path invalidates links if SQLite reuses the row ID.
        expected = hmac.digest(self.preview_key, packed_id + file.path.encode(), "sha256")
        if not hmac.compare_digest(signature, expected):
            return None
        return self.image_path(file.path)

    def _similarity_signature(self, packed_reference: bytes, source: VectorReference) -> bytes:
        # The path and content key bind the signature and stay out of the URL.
        binding = json.dumps([source.configuration, source.path, source.content]).encode()
        return hmac.digest(self.similarity_key, packed_reference + binding, "sha256")

    def similarity_token(self, file_id: int, source: VectorReference) -> str:
        packed_reference = SIMILARITY_FILE_CHUNK.pack(file_id, source.chunk)
        signature = self._similarity_signature(packed_reference, source)
        return base64.urlsafe_b64encode(packed_reference + signature).decode().rstrip("=")

    def similarity_source(self, store: SQLiteStore, token: str) -> VectorReference | None:
        parts = _decode_reference(token, SIMILARITY_FILE_CHUNK.size)
        if parts is None:
            return None
        packed_reference, signature = parts
        file_id, chunk = SIMILARITY_FILE_CHUNK.unpack(packed_reference)
        if chunk < 0:
            return None
        file = store.get_file_by_id(file_id)
        if file is None:
            return None
        source = VectorReference(self.embedder.configuration, file.path, file.content, chunk)
        if not hmac.compare_digest(signature, self._similarity_signature(packed_reference, source)):
            return None
        return source


class SearchHandler(BaseHTTPRequestHandler):
    server: SearchServer

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            self._page()
        elif path == "/search":
            try:
                form = parse_qs(url.query, max_num_fields=10)
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            query = form.get("q", [""])[0].strip()
            if not query:
                self._redirect("/")
                return
            self._search(
                query, form.get("filename", [""])[0].strip(),
                form.get("limit", [DEFAULT_RESULT_LIMIT])[0], form.get("type", ["all"])[0],
            )
        elif path == "/similar":
            try:
                form = parse_qs(url.query, max_num_fields=10)
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            self._similar(
                form.get("source", [""])[0], form.get("filename", [""])[0].strip(),
                form.get("limit", [DEFAULT_RESULT_LIMIT])[0], form.get("type", ["all"])[0],
            )
        elif self.server.endpoints and path == "/endpoints":
            self._endpoints_page()
        elif self.server.jobs and path == "/scan":
            self._scan_page()
        elif self.server.jobs and path == "/scan/jobs":
            try:
                self._render("_jobs.html", jobs=self._job_list())
            except StorageError:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
        elif self.server.jobs and path == "/scan.js":
            self._bytes(HTTPStatus.OK, "text/javascript; charset=utf-8", self.server.scan_script)
        elif path == "/view.js":
            self._bytes(HTTPStatus.OK, "text/javascript; charset=utf-8", self.server.view_script)
        elif path == "/lightbox.js":
            self._bytes(HTTPStatus.OK, "text/javascript; charset=utf-8", self.server.lightbox_script)
        elif path == "/web.css":
            self._bytes(HTTPStatus.OK, "text/css; charset=utf-8", self.server.stylesheet)
        elif path.startswith("/preview/"):
            self._preview(path.removeprefix("/preview/"), download=url.query == "download=1")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not (
            (self.server.jobs and self.path == "/scan")
            or (self.server.endpoints and self.path == "/endpoints")
        ):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        form = self._form()
        if form is None:
            return
        token = form.get("token", [""])[0]
        if not token.isascii() or not hmac.compare_digest(token, self.server.form_token):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path == "/scan":
            self._scan_action(form)
        else:
            self._endpoint_action(form)

    def _form(self) -> dict[str, list[str]] | None:
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_FORM_BYTES:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        try:
            return parse_qs(self.rfile.read(length).decode(), max_num_fields=10)
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return

    def _search(self, query: str, filename_filter: str, limit: str, file_type: str) -> None:
        started = perf_counter()
        options = self._search_options(filename_filter, limit, file_type)
        if not 0 < len(query) <= MAX_QUERY_LENGTH:
            self._page(
                query[:MAX_QUERY_LENGTH], error=f"Enter between 1 and {MAX_QUERY_LENGTH} characters.",
                status=HTTPStatus.BAD_REQUEST, **options,
            )
            return
        if (
            len(filename_filter) > MAX_FILENAME_FILTER_LENGTH
            or limit not in RESULT_LIMITS or file_type not in FILE_TYPES
        ):
            self._page(
                query, error=SEARCH_OPTIONS_ERROR,
                status=HTTPStatus.BAD_REQUEST, **options,
            )
            return
        timings = SearchTimings()
        try:
            with closing(SQLiteStore(self.server.database, read_only=True)) as store:
                matches = search(
                    store, self.server.active_embedder(), query, int(limit),
                    filename_filter=filename_filter, media_types=FILE_TYPES[file_type][1],
                    timings=timings,
                )
        except NoEndpointError as error:
            self._page(query, error=str(error), status=HTTPStatus.SERVICE_UNAVAILABLE, **options)
        except EmbeddingError:
            self.log_error("Embedding request failed")
            self._page(query, error="The embedding server couldn’t complete this search.",
                       status=HTTPStatus.BAD_GATEWAY, **options)
        except (StorageError, OSError):
            self.log_error("Could not read the search index")
            self._page(query, error="The search index is unavailable.",
                       status=HTTPStatus.SERVICE_UNAVAILABLE, **options)
        else:
            self._timed_results("text", started, timings, matches, query=query, **options)

    @staticmethod
    def _search_options(filename_filter: str, limit: str, file_type: str) -> dict[str, str]:
        return {
            "filename_filter": filename_filter[:MAX_FILENAME_FILTER_LENGTH],
            "limit": limit if limit in RESULT_LIMITS else DEFAULT_RESULT_LIMIT,
            "file_type": file_type if file_type in FILE_TYPES else "all",
        }

    def _similar(self, token: str, filename_filter: str, limit: str, file_type: str) -> None:
        started = perf_counter()
        options = self._search_options(filename_filter, limit, file_type)
        timings = SearchTimings()
        try:
            with closing(SQLiteStore(self.server.database, read_only=True)) as store:
                source = self.server.similarity_source(store, token)
                if source is None:
                    self._page(
                        error="This similarity link is invalid or expired. Run a new search to continue.",
                        status=HTTPStatus.NOT_FOUND, **options,
                    )
                    return
                options.update(source_token=token, source_name=Path(source.path).name)
                if (
                    len(filename_filter) > MAX_FILENAME_FILTER_LENGTH
                    or limit not in RESULT_LIMITS or file_type not in FILE_TYPES
                ):
                    self._page(error=SEARCH_OPTIONS_ERROR, status=HTTPStatus.BAD_REQUEST, **options)
                    return
                matches = find_similar(
                    store, source, int(limit), filename_filter=filename_filter,
                    media_types=FILE_TYPES[file_type][1], timings=timings,
                )
        except SourceNotIndexed as error:
            self._page(error=str(error), status=HTTPStatus.NOT_FOUND, **options)
        except (EmbeddingError, StorageError, OSError):
            self.log_error("Could not rank similar images from the search index")
            self._page(error="Could not compare the stored vectors.",
                       status=HTTPStatus.SERVICE_UNAVAILABLE, **options)
        else:
            self._timed_results("similar", started, timings, matches, **options)

    def _timed_results(
        self, mode: str, started: float, timings: SearchTimings, matches: list[Match], **options,
    ) -> None:
        page_started = perf_counter()
        self._page(matches=matches, elapsed_ms=(page_started - started) * 1000, **options)
        finished = perf_counter()
        self.log_message(
            "search mode=%s vectors_scored=%d results=%d limit=%s embedding_ms=%.1f ranking_ms=%.1f "
            "page_ms=%.1f total_ms=%.1f",
            mode, timings.vectors_scored, len(matches), options["limit"],
            timings.embedding_seconds * 1000, timings.ranking_seconds * 1000,
            (finished - page_started) * 1000, (finished - started) * 1000,
        )

    def _preview(self, token: str, *, download: bool = False) -> None:
        try:
            path = self.server.preview_path(token)
        except (StorageError, OSError):
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            source = path.open("rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with source:
            self._headers(
                HTTPStatus.OK, IMAGE_TYPES[path.suffix.lower()], fstat(source.fileno()).st_size,
                download_name=path.name, attachment=download,
            )
            shutil.copyfileobj(source, self.wfile)

    def _headers(
        self, status: HTTPStatus, content_type: str, length: int, *,
        lightbox: bool = False, download_name: str | None = None, attachment: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        if download_name is not None:
            fallback = "".join(
                char if " " <= char <= "~" and char not in ('"', '\\', "%") else "_"
                for char in download_name
            )
            encoded = quote(download_name, safe="")
            disposition = "attachment" if attachment else "inline"
            self.send_header(
                "Content-Disposition", f"{disposition}; filename=\"{fallback}\"; filename*=UTF-8''{encoded}",
            )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        cdn = " https://cdn.jsdelivr.net/npm/glightbox@3.3.1/dist/" if lightbox else ""
        # GLightbox writes sizing styles and a scrollbar compensation rule at runtime.
        inline_styles = " 'unsafe-inline'" if lightbox else ""
        self.send_header(
            "Content-Security-Policy",
            f"default-src 'none'; style-src 'self'{cdn}{inline_styles}; img-src 'self'; "
            f"script-src 'self'{cdn}; connect-src 'self'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()

    def _bytes(
        self, status: HTTPStatus, content_type: str, content: bytes, *, lightbox: bool = False,
    ) -> None:
        self._headers(status, content_type, len(content), lightbox=lightbox)
        self.wfile.write(content)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        # Keep search terms and signed references out of access logs.
        pass

    def _page(
        self, query: str = "", matches: list[Match] | None = None,
        *, filename_filter: str = "", limit: str = DEFAULT_RESULT_LIMIT, file_type: str = "all",
        source_token: str = "", source_name: str = "", elapsed_ms: float | None = None,
        error: str = "", status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        results = None
        if matches is not None:
            results = []
            for match in matches:
                path = Path(match.path)
                is_image = path.suffix.lower() in IMAGE_TYPES
                similar_url = "/similar?" + urlencode({
                    "source": self.server.similarity_token(match.file_id, match.reference),
                    "filename": filename_filter,
                    "type": file_type,
                    "limit": limit,
                })
                results.append({
                    "name": path.name,
                    "path": match.path,
                    "directory": str(path.parent),
                    "score": match.score,
                    "is_image": is_image,
                    "preview": self.server.preview_url(match.file_id, match.path) if is_image else None,
                    "similar_url": similar_url,
                })
        self._render(
            "search.html", status, page="search", query=query, results=results, error=error,
            lightbox=any(result["preview"] for result in results or []),
            max_query_length=MAX_QUERY_LENGTH, filename_filter=filename_filter,
            max_filename_filter_length=MAX_FILENAME_FILTER_LENGTH, limit=limit, result_limits=RESULT_LIMITS,
            file_type=file_type, file_types=FILE_TYPES,
            source_token=source_token, source_name=source_name, elapsed_ms=elapsed_ms, view=self._view(),
        )

    def _view(self) -> str:
        try:
            morsel = SimpleCookie(self.headers.get("Cookie", "")).get("view")
        except CookieError:
            return "list"
        return "grid" if morsel is not None and morsel.value == "grid" else "list"

    def _scan_action(self, form: dict[str, list[str]]) -> None:
        jobs = self.server.jobs
        action = form.get("action", [""])[0]
        try:
            if action == "add":
                jobs.add(form.get("path", [""])[0].strip())
            elif action == "enqueue":
                self.server.active_embedder()
                jobs.enqueue(int(form.get("id", ["0"])[0]))
            elif action == "remove":
                jobs.remove(int(form.get("id", ["0"])[0]))
            else:
                raise ValueError("Choose a scan action.")
        except (ValueError, NoEndpointError) as error:
            self._scan_page(str(error), HTTPStatus.BAD_REQUEST)
            return
        except StorageError:
            self._scan_page("Could not update the scan queue.", HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self._redirect("/scan")

    def _redirect(self, path: str) -> None:
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", path)
        self.end_headers()

    def _endpoint_action(self, form: dict[str, list[str]]) -> None:
        endpoints = self.server.endpoints
        action = form.get("action", [""])[0]
        try:
            if action == "add":
                endpoints.add(form.get("url", [""])[0])
            elif action == "select":
                endpoints.select(int(form.get("endpoint_id", [""])[0]))
            elif action.startswith("delete:"):
                endpoints.delete(int(action.removeprefix("delete:")))
            else:
                raise ValueError("Choose an endpoint action.")
        except ValueError as error:
            self._endpoints_page(str(error), HTTPStatus.BAD_REQUEST)
            return
        except StorageError:
            self._endpoints_page("Could not update the saved endpoints.", HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self._redirect("/endpoints")

    def _endpoints_page(self, error: str = "", status: HTTPStatus = HTTPStatus.OK) -> None:
        try:
            entries = self.server.endpoints.saved()
        except StorageError:
            self._render(
                "endpoints.html", HTTPStatus.SERVICE_UNAVAILABLE, page="endpoints",
                available=False, error="Could not load the saved endpoints.",
            )
            return
        self._render(
            "endpoints.html", status, page="endpoints", available=True, error=error,
            entries=entries, active_id=next((row["id"] for row in entries if row["active"]), 0),
            default_configured=bool(self.server.embedder.url), token=self.server.form_token,
        )

    def _scan_page(self, error: str = "", status: HTTPStatus = HTTPStatus.OK) -> None:
        jobs = self.server.jobs
        try:
            directories = jobs.directories()
            recent = self._job_list()
        except StorageError:
            self._render(
                "scan.html", HTTPStatus.SERVICE_UNAVAILABLE, page="scan",
                error="The scan queue is unavailable.", available=False,
            )
            return
        self._render(
            "scan.html", status, page="scan", available=True, error=error,
            roots=jobs.roots, token=self.server.form_token, directories=directories, jobs=recent,
        )

    def _job_list(self) -> list[dict]:
        return [
            dict(row, errors=json.loads(row["errors"]),
                 timestamp=row["finished_at"] or row["started_at"] or row["queued_at"])
            for row in self.server.jobs.recent()
        ]

    def _render(
        self, template: str, status: HTTPStatus = HTTPStatus.OK, *, lightbox: bool = False, **context,
    ) -> None:
        html = self.server.templates.get_template(template).render(
            scans_enabled=self.server.jobs is not None,
            endpoints_enabled=self.server.endpoints is not None, lightbox=lightbox, **context,
        )
        self._bytes(status, "text/html; charset=utf-8", html.encode(), lightbox=lightbox)


def serve(
    host: str, port: int, database: Path, embedder: Embedder, media_roots: list[Path],
    scan_roots: list[Path], *, read_only: bool = False,
) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Web port must be between 1 and 65535")
    endpoints = None if read_only else EndpointSettings(database, embedder)
    jobs = (
        ScanJobs(database, embedder, scan_roots, get_embedder=endpoints.embedder)
        if scan_roots and endpoints is not None else None
    )
    worker = jobs.running() if jobs else nullcontext()
    with SearchServer(host, port, database, embedder, media_roots, jobs, endpoints) as server, worker:
        print(f"Vector Scan is serving at http://{host}:{port}", file=sys.stderr, flush=True)
        server.serve_forever()
