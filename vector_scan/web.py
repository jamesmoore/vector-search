import base64
import hmac
import json
import secrets
import shutil
import sys
from contextlib import closing, nullcontext
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import fstat
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from .embedding import Embedder, EmbeddingError
from .index import IMAGE_TYPES, Match, search
from .scan_jobs import ScanJobs
from .sqlite_store import SQLiteStore
from .storage import StorageError

MAX_QUERY_LENGTH = 1000
MAX_FORM_BYTES = 16_384
RESULT_LIMIT = 10


class SearchServer(ThreadingHTTPServer):
    def __init__(
        self, host: str, port: int, database: Path, embedder: Embedder, media_roots: list[Path], jobs: ScanJobs | None = None,
    ):
        self.database = database.resolve()
        self.embedder = embedder
        self.media_roots = tuple(root.resolve(strict=True) for root in media_roots)
        for root in self.media_roots:
            if not root.is_dir():
                raise ValueError(f"Media root is not a directory: {root}")
        self.jobs = jobs
        self.scan_token = secrets.token_urlsafe()
        self.scan_script = Path(__file__).with_name("scan.js").read_bytes() if jobs else b""
        self.preview_key = secrets.token_bytes(32)
        self.templates = Environment(
            loader=FileSystemLoader(Path(__file__).with_name("templates")),
            autoescape=select_autoescape(("html",)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.stylesheet = Path(__file__).with_name("web.css").read_bytes()
        if jobs is None:
            with closing(SQLiteStore(self.database, read_only=True)) as store, store.transaction():
                # Check the existing index before accepting search-only requests.
                next(iter(store.files()), None)
                next(iter(store.live_vectors(embedder.configuration)), None)
        super().__init__((host, port), SearchHandler)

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

    def preview_url(self, raw_path: str) -> str | None:
        if not self.media_roots or self.image_path(raw_path) is None:
            return None
        path = base64.urlsafe_b64encode(raw_path.encode()).decode()
        signature = hmac.digest(self.preview_key, path.encode(), "sha256").hex()
        return f"/preview/{signature}/{path}"

    def preview_path(self, token: str) -> Path | None:
        signature, separator, encoded = token.partition("/")
        if not separator or not encoded.isascii():
            return None
        expected = hmac.digest(self.preview_key, encoded.encode(), "sha256").hex()
        if not signature.isascii() or not hmac.compare_digest(signature, expected):
            return None
        return self.image_path(base64.urlsafe_b64decode(encoded).decode())


class SearchHandler(BaseHTTPRequestHandler):
    server: SearchServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._page()
        elif self.server.jobs and path == "/scan":
            self._scan_page()
        elif self.server.jobs and path == "/scan/jobs":
            try:
                self._render("_jobs.html", jobs=self._job_list())
            except StorageError:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
        elif self.server.jobs and path == "/scan.js":
            self._bytes(HTTPStatus.OK, "text/javascript; charset=utf-8", self.server.scan_script)
        elif path == "/web.css":
            self._bytes(HTTPStatus.OK, "text/css; charset=utf-8", self.server.stylesheet)
        elif path.startswith("/preview/"):
            self._preview(path.removeprefix("/preview/"))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/search" and not (self.server.jobs and self.path == "/scan"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        form = self._form()
        if form is None:
            return
        if self.path == "/scan":
            self._scan_action(form)
            return
        self._search(form.get("q", [""])[0].strip())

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

    def _search(self, query: str) -> None:
        if not 0 < len(query) <= MAX_QUERY_LENGTH:
            self._page(query[:MAX_QUERY_LENGTH], error=f"Enter between 1 and {MAX_QUERY_LENGTH} characters.",
                       status=HTTPStatus.BAD_REQUEST)
            return
        try:
            with closing(SQLiteStore(self.server.database, read_only=True)) as store:
                matches = search(store, self.server.embedder, query, RESULT_LIMIT)
        except EmbeddingError:
            self.log_error("Embedding request failed")
            self._page(query, error="The embedding server couldn’t complete this search.",
                       status=HTTPStatus.BAD_GATEWAY)
        except (StorageError, OSError):
            self.log_error("Could not read the search index")
            self._page(query, error="The search index is unavailable.",
                       status=HTTPStatus.SERVICE_UNAVAILABLE)
        else:
            self._page(query, matches)

    def _preview(self, token: str) -> None:
        path = self.server.preview_path(token)
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            source = path.open("rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with source:
            self._headers(HTTPStatus.OK, IMAGE_TYPES[path.suffix.lower()], fstat(source.fileno()).st_size)
            shutil.copyfileobj(source, self.wfile)

    def _headers(self, status: HTTPStatus, content_type: str, length: int) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'self'; img-src 'self'; script-src 'self'; connect-src 'self'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()

    def _bytes(self, status: HTTPStatus, content_type: str, content: bytes) -> None:
        self._headers(status, content_type, len(content))
        self.wfile.write(content)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        # Preview URLs contain signed file paths.
        pass

    def _page(
        self, query: str = "", matches: list[Match] | None = None,
        *, error: str = "", status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        results = None
        if matches is not None:
            results = []
            for match in matches:
                path = Path(match.path)
                is_image = path.suffix.lower() in IMAGE_TYPES
                results.append({
                    "name": path.name,
                    "directory": str(path.parent),
                    "score": match.score,
                    "is_image": is_image,
                    "preview": self.server.preview_url(match.path) if is_image else None,
                })
        self._render(
            "search.html", status, page="search", query=query, results=results, error=error,
            max_query_length=MAX_QUERY_LENGTH,
        )

    def _scan_action(self, form: dict[str, list[str]]) -> None:
        token = form.get("token", [""])[0]
        if not token.isascii() or not hmac.compare_digest(token, self.server.scan_token):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        jobs = self.server.jobs
        action = form.get("action", [""])[0]
        try:
            if action == "add":
                jobs.add(form.get("path", [""])[0].strip())
            elif action == "enqueue":
                jobs.enqueue(int(form.get("id", ["0"])[0]))
            elif action == "remove":
                jobs.remove(int(form.get("id", ["0"])[0]))
            else:
                raise ValueError("Choose a scan action.")
        except ValueError as error:
            self._scan_page(str(error), HTTPStatus.BAD_REQUEST)
            return
        except StorageError:
            self._scan_page("Could not update the scan queue.", HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/scan")
        self.end_headers()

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
            roots=jobs.roots, token=self.server.scan_token, directories=directories, jobs=recent,
        )

    def _job_list(self) -> list[dict]:
        return [
            dict(row, errors=json.loads(row["errors"]),
                 timestamp=row["finished_at"] or row["started_at"] or row["queued_at"])
            for row in self.server.jobs.recent()
        ]

    def _render(self, template: str, status: HTTPStatus = HTTPStatus.OK, **context) -> None:
        html = self.server.templates.get_template(template).render(
            scans_enabled=self.server.jobs is not None, **context,
        )
        self._bytes(status, "text/html; charset=utf-8", html.encode())


def serve(
    host: str, port: int, database: Path, embedder: Embedder, media_roots: list[Path],
    scan_roots: list[Path],
) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Web port must be between 1 and 65535")
    jobs = ScanJobs(database, embedder, scan_roots) if scan_roots else None
    worker = jobs.running() if jobs else nullcontext()
    with SearchServer(host, port, database, embedder, media_roots, jobs) as server, worker:
        print(f"Vector Scan is serving at http://{host}:{port}", file=sys.stderr, flush=True)
        server.serve_forever()
