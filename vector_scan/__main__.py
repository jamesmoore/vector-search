import argparse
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
    embedder = Embedder(
        os.environ.get("VECTOR_SCAN_URL", "http://127.0.0.1:9931"),
        os.environ.get("VECTOR_SCAN_MODEL", "embeddinggemma-2"),
        os.environ.get("VECTOR_SCAN_API_KEY", ""),
    )
    database = Path(os.environ.get("VECTOR_SCAN_DB", "vector-scan.sqlite3"))
    try:
        with closing(SQLiteStore(database)) as store:
            if args.command == "scan":
                result = scan(store, embedder, args.path)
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
    except (OSError, StorageError, ValueError, EmbeddingError) as error:
        print(f"vector-scan: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
