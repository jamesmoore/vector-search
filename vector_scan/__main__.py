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
    args = parser.parse_args()
    url = os.environ.get("VECTOR_SCAN_URL", "").strip()
    if not url:
        parser.error("set VECTOR_SCAN_URL to the base URL of a running llama.cpp server")
    model = os.environ.get("VECTOR_SCAN_MODEL", "embeddinggemma-2")
    database = Path(os.environ.get("VECTOR_SCAN_DB", "vector-scan.sqlite3"))
    try:
        timeout = float(os.environ.get("VECTOR_SCAN_REQUEST_TIMEOUT", "60"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("VECTOR_SCAN_REQUEST_TIMEOUT must be a positive number of seconds")
        api_key = os.environ.get("VECTOR_SCAN_API_KEY", "")
        embedder = Embedder(url, model, api_key, timeout=timeout)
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
