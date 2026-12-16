from dataclasses import dataclass
from pathlib import Path
from typing import ContextManager, Iterable, Protocol, Sequence

ContentKey = tuple[str, str]  # SHA-256 digest and media type
Vector = tuple[float, ...]


@dataclass(frozen=True)
class IndexedFile:
    path: str
    mtime_ns: int
    size: int
    content: ContentKey


@dataclass(frozen=True)
class RankedFile:
    file_id: int
    path: str
    content: ContentKey
    chunk: int
    score: float


class StorageError(Exception):
    """The index storage operation failed."""


class IndexStore(Protocol):
    def transaction(self, *, write: bool = False) -> ContextManager[None]: ...

    def get_file(self, path: str) -> IndexedFile | None: ...

    def put_file(self, file: IndexedFile) -> None: ...

    def remove_missing_files(self, root: Path, seen: set[str]) -> int: ...

    def has_document(self, configuration: str, content: ContentKey) -> bool: ...

    def put_document(
        self, configuration: str, content: ContentKey, vectors: Sequence[Vector]
    ) -> None: ...

    def live_vectors(self, configuration: str) -> Iterable[tuple[ContentKey, Vector]]: ...

    def live_chunks(self, configuration: str) -> Iterable[tuple[ContentKey, int, Vector]]: ...

    def get_vector(self, configuration: str, content: ContentKey, chunk: int) -> Vector | None: ...

    def rank_vectors(
        self, configuration: str, query: Vector, limit: int, *,
        filename_filter: str = "", exclude_path: str | None = None,
        media_types: Sequence[str] = (),
    ) -> tuple[list[RankedFile], int]: ...

    def files(self) -> Iterable[IndexedFile]: ...
