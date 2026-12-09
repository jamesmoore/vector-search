import argparse
import math
import os
import sys
from contextlib import closing
from pathlib import Path

from .embedding import Embedder, EmbeddingError
from .index import scan, search
from .sqlite_store import SQLiteStore
from .storage import StorageError


def main() -> int:
    parser = argparse.ArgumentParser(prog="vector-scan")
    commands = parser.add_subparsers(dest="command", required=True)
    scan_parser = commands.add_parser("scan", help="Index supported files recursively")
    scan_parser.add_argument("--path", required=True, type=Path)
    search_parser = commands.add_parser("search", help="Find files matching a text query")
    search_parser.add_argument("text")
    search_parser.add_argument("--limit", type=int, default=10)
    serve_parser = commands.add_parser("serve", help="Run the web search UI")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument(
        "--media-root", type=Path, action="append", default=[],
        help="Directory allowed to serve image previews. May be repeated.",
    )
    serve_parser.add_argument(
        "--scan-root", type=Path, action="append", default=[],
        help="Directory allowed for web-triggered scans. May be repeated.",
    )
    serve_parser.add_argument(
        "--read-only", action="store_true",
        help="Disable endpoint management and open the index read-only",
    )
    args = parser.parse_args()
    url = os.environ.get("VECTOR_SCAN_URL", "").strip()
    if args.command == "serve" and args.read_only and args.scan_root:
        parser.error("--read-only cannot be used with --scan-root")
    if not url and (args.command != "serve" or args.read_only):
        parser.error("set VECTOR_SCAN_URL to the base URL of a running llama.cpp server")
    model = os.environ.get("VECTOR_SCAN_MODEL", "embeddinggemma-2")
    database = Path(os.environ.get("VECTOR_SCAN_DB", "vector-scan.sqlite3"))
    try:
        timeout = float(os.environ.get("VECTOR_SCAN_REQUEST_TIMEOUT", "60"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("VECTOR_SCAN_REQUEST_TIMEOUT must be a positive number of seconds")
        api_key = os.environ.get("VECTOR_SCAN_API_KEY", "")
        embedder = Embedder(url, model, api_key, timeout=timeout)
        if args.command == "serve":
            try:
                from .web import serve
            except ModuleNotFoundError as error:
                if error.name != "jinja2":
                    raise
                raise ValueError(
                    "Web UI dependencies are missing. Run python -m pip install -r requirements.txt"
                ) from error
            serve(
                args.host, args.port, database, embedder, args.media_root, args.scan_root,
                read_only=args.read_only,
            )
            return 0
        with closing(SQLiteStore(database)) as store:
            if args.command == "scan":
                result = scan(
                    store, embedder, args.path,
                    on_embedded=lambda path, seconds: print(
                        f"Vectorised {path} in {seconds:.3f}s", file=sys.stderr, flush=True,
                    ),
                )
                for error in result.errors:
                    print(error, file=sys.stderr)
                print(
                    f"Indexed {result.embedded}, reused {result.reused}, "
                    f"unchanged {result.unchanged}, removed {result.removed}, "
                    f"errors {len(result.errors)}"
                )
                return int(bool(result.errors))
            matches = search(store, embedder, args.text, args.limit)
            for match in matches:
                print(f"{match.score:.4f}\t{match.path}")
            if not matches:
                print("No indexed matches for this embedding configuration.", file=sys.stderr)
            return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, StorageError, ValueError, EmbeddingError) as error:
        print(f"vector-scan: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
