import hashlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from os import stat_result
from pathlib import Path
from time import perf_counter

from .embedding import Embedder, EmbeddingError
from .storage import ContentKey, IndexedFile, IndexStore, StorageError, Vector

TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".log", ".csv", ".tsv", ".json", ".yaml", ".yml"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 160

@dataclass
class ScanResult:
    embedded: int = 0
    reused: int = 0
    unchanged: int = 0
    removed: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class SearchTimings:
    embedding_seconds: float = 0.0
    ranking_seconds: float = 0.0
    vectors_scored: int = 0


@dataclass(frozen=True)
class VectorReference:
    configuration: str
    path: str
    content: ContentKey
    chunk: int


class SourceNotIndexed(Exception):
    pass


@dataclass(frozen=True)
class Match:
    path: str
    score: float
    reference: VectorReference


def scan(
    store: IndexStore,
    embedder: Embedder,
    root: Path,
    *,
    on_embedded: Callable[[Path, float], None] | None = None,
    on_started: Callable[[Path], None] | None = None,
    on_progress: Callable[[ScanResult, float | None], None] | None = None,
) -> ScanResult:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Scan path is not a directory: {root}")
    result = ScanResult()
    seen = set()
    walk_errors = []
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
            except OSError as error:
                result.errors.append(f"{path}: {error}")
                continue
            if on_started is not None:
                on_started(path)
            embedding_seconds = None
            try:
                status, embedding_seconds = _index_file(store, embedder, path, media_type)
                setattr(result, status, getattr(result, status) + 1)
            except (OSError, ValueError, EmbeddingError) as error:
                result.errors.append(f"{path}: {error}")
            if embedding_seconds is not None and on_embedded is not None:
                on_embedded(path, embedding_seconds)
            if on_progress is not None:
                on_progress(result, embedding_seconds)
    result.errors.extend(map(str, walk_errors))
    if not walk_errors:
        with store.transaction(write=True):
            result.removed = store.remove_missing_files(root, seen)
    return result


def _index_file(
    store: IndexStore, embedder: Embedder, path: Path, media_type: str
) -> tuple[str, float | None]:
    configuration = embedder.configuration
    before = path.stat(follow_symlinks=False)
    metadata = (before.st_mtime_ns, before.st_size)
    with store.transaction():
        existing = store.get_file(str(path))
        if existing and (existing.mtime_ns, existing.size) == metadata:
            if existing.content[1] == media_type and store.has_document(configuration, existing.content):
                return "unchanged", None

    data = path.read_bytes()
    if _file_version(path.stat(follow_symlinks=False)) != _file_version(before):
        raise OSError("File changed while it was being read; scan again")
    content = (hashlib.sha256(data).hexdigest(), media_type)
    with store.transaction():
        cached = store.has_document(configuration, content)
    vectors = None
    embedding_seconds = None
    if not cached:
        started = perf_counter()
        vectors = _document_vectors(embedder, data, media_type)
        if vectors:
            embedding_seconds = perf_counter() - started

    status = "reused"
    with store.transaction(write=True):
        if _file_version(path.stat(follow_symlinks=False)) != _file_version(before):
            raise OSError("File changed before indexing finished; scan again")
        if vectors is not None and not store.has_document(configuration, content):
            store.put_document(configuration, content, vectors)
            status = "embedded"
        store.put_file(IndexedFile(str(path), *metadata, content))
    return status, embedding_seconds


def _file_version(stat: stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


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


def search(
    store: IndexStore, embedder: Embedder, query: str, limit: int = 10,
    *, filename_filter: str = "", timings: SearchTimings | None = None,
) -> list[Match]:
    if not query.strip() or limit < 1:
        raise ValueError("Search requires non-empty text and a positive result limit")
    with store.transaction():
        if next(iter(store.live_vectors(embedder.configuration)), None) is None:
            return []
    started = perf_counter()
    query_vector = embedder.query(query.strip())
    if timings is not None:
        timings.embedding_seconds = perf_counter() - started
    with store.transaction():
        return _rank(store, embedder.configuration, query_vector, limit, filename_filter, timings=timings)


def find_similar_images(
    store: IndexStore, source: VectorReference, limit: int = 10,
    *, filename_filter: str = "", timings: SearchTimings | None = None,
) -> list[Match]:
    if limit < 1:
        raise ValueError("Search requires a positive result limit")
    with store.transaction():
        file = store.get_file(source.path)
        if file is None or file.content != source.content:
            raise SourceNotIndexed("The source result is no longer indexed. Run a new search to continue.")
        vector = store.get_vector(source.configuration, source.content, source.chunk)
        if vector is None:
            raise SourceNotIndexed("The source vector is no longer indexed. Run a new search to continue.")
        norm = math.hypot(*vector)
        if not norm or not math.isfinite(norm):
            raise StorageError("Invalid source vector in the index")
        return _rank(
            store, source.configuration, tuple(value / norm for value in vector),
            limit, filename_filter, similar_to=source.path, timings=timings,
        )


def _rank(
    store: IndexStore, configuration: str, query_vector: Vector, limit: int,
    filename_filter: str, *, similar_to: str | None = None, timings: SearchTimings | None = None,
) -> list[Match]:
    started = perf_counter()
    vectors_scored = 0
    filename_filter = filename_filter.strip().casefold()
    images_only = similar_to is not None
    best: dict[ContentKey, tuple[float, int]] = {}
    for content, chunk, vector in store.live_chunks(configuration):
        if images_only and content[1] not in IMAGE_TYPES.values():
            continue
        if len(vector) != len(query_vector):
            raise EmbeddingError("Vector dimensions differ; check the model and rebuild the index")
        vectors_scored += 1
        score = max(-1.0, min(sum(a * b for a, b in zip(query_vector, vector)), 1.0))
        previous = best.get(content)
        if previous is None or (score, -chunk) > (previous[0], -previous[1]):
            best[content] = (score, chunk)

    matches = []
    for file in store.files():
        if file.path == similar_to or file.content not in best:
            continue
        if filename_filter and filename_filter not in file.path.casefold():
            continue
        score, chunk = best[file.content]
        reference = VectorReference(configuration, file.path, file.content, chunk)
        matches.append(Match(file.path, score, reference))
    results = sorted(matches, key=lambda match: (-match.score, match.path))[:limit]
    if timings is not None:
        timings.ranking_seconds = perf_counter() - started
        timings.vectors_scored = vectors_scored
    return results
