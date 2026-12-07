import argparse
import math
import os
import sys
from contextlib import closing, nullcontext
from pathlib import Path

from .embedding import Embedder, EmbeddingError
from .index import scan, search
from .local_server import local_server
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
    for command in (scan_parser, search_parser):
        command.add_argument(
            "--port", type=int, help="Port for managed local llama.cpp (default: 9931)"
        )
    args = parser.parse_args()
    url = os.environ.get("VECTOR_SCAN_URL")
    model = os.environ.get("VECTOR_SCAN_MODEL", "embeddinggemma-2")
    database = Path(os.environ.get("VECTOR_SCAN_DB", "vector-scan.sqlite3"))
    try:
        timeout = float(os.environ.get("VECTOR_SCAN_REQUEST_TIMEOUT", "60" if url else "300"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("VECTOR_SCAN_REQUEST_TIMEOUT must be a positive number of seconds")
        server = nullcontext(url) if url else _local_server(args.port, model)
        with server as endpoint, closing(SQLiteStore(database)) as store:
            api_key = os.environ.get("VECTOR_SCAN_API_KEY", "") if url else ""
            embedder = Embedder(endpoint, model, api_key, timeout=timeout)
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


def _local_server(port: int | None, model: str):
    if port is None:
        port = int(os.environ.get("VECTOR_SCAN_PORT", "9931"))
    if not 1 <= port <= 65535:
        raise ValueError("Local llama.cpp port must be between 1 and 65535")
    timeout = float(os.environ.get("VECTOR_SCAN_STARTUP_TIMEOUT", "600"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("VECTOR_SCAN_STARTUP_TIMEOUT must be a positive number of seconds")
    return local_server(port, model, timeout)


if __name__ == "__main__":
    raise SystemExit(main())
