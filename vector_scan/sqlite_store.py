import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from .storage import ContentKey, IndexedFile, StorageError, Vector

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    hash TEXT NOT NULL,
    media_type TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    configuration TEXT NOT NULL,
    hash TEXT NOT NULL,
    media_type TEXT NOT NULL,
    PRIMARY KEY (configuration, hash, media_type)
);
CREATE TABLE IF NOT EXISTS embeddings (
    configuration TEXT NOT NULL,
    hash TEXT NOT NULL,
    media_type TEXT NOT NULL,
    chunk INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (configuration, hash, media_type, chunk)
);
CREATE INDEX IF NOT EXISTS files_content ON files (hash, media_type);
"""


class SQLiteStore:
    def __init__(self, path: Path, *, read_only: bool = False):
        try:
            if read_only:
                self._db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, timeout=30)
            try:
                self._db.executescript(SCHEMA)
            except sqlite3.Error:
                self._db.close()
                raise
        except sqlite3.Error as error:
            raise StorageError(str(error)) from error

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[None]:
        try:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield
        except sqlite3.Error as error:
            raise StorageError(str(error)) from error

    def get_file(self, path: str) -> IndexedFile | None:
        row = self._db.execute(
            "SELECT mtime_ns, size, hash, media_type FROM files WHERE path = ?", (path,)
        ).fetchone()
        if row is None:
            return None
        mtime_ns, size, digest, media_type = row
        return IndexedFile(path, mtime_ns, size, (digest, media_type))

    def put_file(self, file: IndexedFile) -> None:
        self._db.execute(
            "INSERT INTO files VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET mtime_ns=excluded.mtime_ns, size=excluded.size, "
            "hash=excluded.hash, media_type=excluded.media_type",
            (file.path, file.mtime_ns, file.size, *file.content),
        )

    def remove_missing_files(self, root: Path, seen: set[str]) -> int:
        rows = self._db.execute("SELECT path FROM files").fetchall()
        missing = []
        for (path,) in rows:
            candidate = Path(path)
            if path in seen or not candidate.is_relative_to(root):
                continue
            try:
                # Another scan may have indexed a file created after this walk.
                if candidate.resolve(strict=True) == candidate and candidate.is_file():
                    continue
            except (FileNotFoundError, NotADirectoryError, RuntimeError):
                pass
            except OSError:
                continue
            missing.append((path,))
        self._db.executemany("DELETE FROM files WHERE path = ?", missing)
        return len(missing)

    def has_document(self, configuration: str, content: ContentKey) -> bool:
        return self._db.execute(
            "SELECT 1 FROM documents WHERE configuration = ? AND hash = ? AND media_type = ?",
            (configuration, *content),
        ).fetchone() is not None

    def put_document(
        self, configuration: str, content: ContentKey, vectors: Sequence[Vector]
    ) -> None:
        key = (configuration, *content)
        self._db.executemany(
            "INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)",
            ((*key, index, struct.pack(f"<{len(vector)}f", *vector))
             for index, vector in enumerate(vectors)),
        )
        self._db.execute("INSERT INTO documents VALUES (?, ?, ?)", key)

    def live_vectors(self, configuration: str) -> Iterator[tuple[ContentKey, Vector]]:
        for content, _, vector in self.live_chunks(configuration):
            yield content, vector

    def live_chunks(self, configuration: str) -> Iterator[tuple[ContentKey, int, Vector]]:
        rows = self._db.execute(
            "SELECT e.hash, e.media_type, e.chunk, e.vector FROM embeddings e WHERE e.configuration = ? "
            "AND EXISTS (SELECT 1 FROM files f WHERE f.hash = e.hash AND f.media_type = e.media_type)",
            (configuration,),
        )
        for digest, media_type, chunk, blob in rows:
            yield (digest, media_type), chunk, self._decode_vector(blob)

    def get_vector(self, configuration: str, content: ContentKey, chunk: int) -> Vector | None:
        row = self._db.execute(
            "SELECT vector FROM embeddings WHERE configuration = ? AND hash = ? AND media_type = ? AND chunk = ?",
            (configuration, *content, chunk),
        ).fetchone()
        return self._decode_vector(row[0]) if row else None

    @staticmethod
    def _decode_vector(blob: bytes) -> Vector:
        if len(blob) % 4:
            raise StorageError("Invalid vector data in the index")
        return struct.unpack(f"<{len(blob) // 4}f", blob)

    def files(self) -> Iterator[IndexedFile]:
        rows = self._db.execute("SELECT path, mtime_ns, size, hash, media_type FROM files")
        for path, mtime_ns, size, digest, media_type in rows:
            yield IndexedFile(path, mtime_ns, size, (digest, media_type))
