import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from time import perf_counter

from .embedding import Embedder, EmbeddingError
from .storage import IndexedFile, IndexStore, Vector

TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".log", ".csv", ".tsv", ".json", ".yaml", ".yml"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 160

@dataclass
class ScanResult:
    embedded: int = 0
    reused: int = 0
    unchanged: int = 0
    removed: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Match:
    path: str
    score: float


def scan(
    store: IndexStore,
    embedder: Embedder,
    root: Path,
    *,
    on_embedded: Callable[[Path, float], None] | None = None,
) -> ScanResult:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Scan path is not a directory: {root}")
    result = ScanResult()
    seen = set()
    walk_errors = []
    with store.transaction(write=True):
        for directory, _, names in os.walk(root, onerror=walk_errors.append):
            for name in names:
                path = Path(directory) / name
                suffix = path.suffix.lower()
                media_type = IMAGE_TYPES.get(suffix, "text/plain")
                if suffix not in TEXT_EXTENSIONS and suffix not in IMAGE_TYPES:
                    continue
                seen.add(str(path))
                try:
                    if path.is_symlink() or not path.is_file():
                        seen.discard(str(path))
                        continue
                    status, embedding_seconds = _index_file(store, embedder, path, media_type)
                    setattr(result, status, getattr(result, status) + 1)
                except (OSError, ValueError, EmbeddingError) as error:
                    result.errors.append(f"{path}: {error}")
                    continue
                if embedding_seconds is not None and on_embedded is not None:
                    on_embedded(path, embedding_seconds)
        result.errors.extend(map(str, walk_errors))
        if not walk_errors:
            result.removed = store.remove_missing_files(root, seen)
    return result


def _index_file(
    store: IndexStore, embedder: Embedder, path: Path, media_type: str
) -> tuple[str, float | None]:
    configuration = embedder.configuration
    before = path.stat()
    metadata = (before.st_mtime_ns, before.st_size)
    existing = store.get_file(str(path))
    if existing and (existing.mtime_ns, existing.size) == metadata:
        if existing.content[1] == media_type and store.has_document(configuration, existing.content):
            return "unchanged", None

    data = path.read_bytes()
    after = path.stat()
    if (after.st_mtime_ns, after.st_size, after.st_ino) != (*metadata, before.st_ino):
        raise OSError("File changed while it was being read; scan again")
    digest = hashlib.sha256(data).hexdigest()
    content = (digest, media_type)
    status = "reused"
    embedding_seconds = None
    if not store.has_document(configuration, content):
        started = perf_counter()
        vectors = _document_vectors(embedder, data, media_type)
        if vectors:
            embedding_seconds = perf_counter() - started
        store.put_document(configuration, content, vectors)
        status = "embedded"
    store.put_file(IndexedFile(str(path), *metadata, content))
    return status, embedding_seconds


def _document_vectors(embedder: Embedder, data: bytes, media_type: str) -> list[Vector]:
    if media_type != "text/plain":
        return [embedder.image(data, media_type)]
    text = data.decode("utf-8-sig").strip()
    vectors = []
    for start in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
        end = start + CHUNK_SIZE
        vectors.append(embedder.document(text[start:end]))
        if end >= len(text):
            break
    return vectors


def search(store: IndexStore, embedder: Embedder, query: str, limit: int = 10) -> list[Match]:
    if not query.strip() or limit < 1:
        raise ValueError("Search requires non-empty text and a positive result limit")
    with store.transaction():
        rows = iter(store.live_vectors(embedder.configuration))
        if (first := next(rows, None)) is None:
            return []
        query_vector = embedder.query(query.strip())
        best = {}
        for content, vector in chain((first,), rows):
            if len(vector) != len(query_vector):
                raise EmbeddingError("Vector dimensions differ; check the model and rebuild the index")
            score = sum(a * b for a, b in zip(query_vector, vector))
            best[content] = max(best.get(content, -1.0), min(score, 1.0))
        matches = [
            Match(file.path, best[file.content])
            for file in store.files()
            if file.content in best
        ]
    return sorted(matches, key=lambda match: (-match.score, match.path))[:limit]
