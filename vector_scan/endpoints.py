import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from .embedding import Embedder, EmbeddingError
from .sqlite_store import SQLiteStore
from .storage import StorageError

SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_endpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL UNIQUE,
    active INTEGER NOT NULL DEFAULT 0 CHECK (active IN (0, 1))
);
CREATE UNIQUE INDEX IF NOT EXISTS embedding_endpoints_active
    ON embedding_endpoints (active) WHERE active = 1;
"""


class NoEndpointError(EmbeddingError):
    pass


class EndpointSettings:
    def __init__(self, database: Path, default: Embedder):
        self.database = database.resolve()
        self.default = default
        with closing(SQLiteStore(self.database)), self._connection(write=True) as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connection(self, *, write: bool = False):
        try:
            location = self.database.as_uri() + ("?mode=rw" if write else "?mode=ro")
            with closing(sqlite3.connect(location, uri=True, timeout=30)) as db, db:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error as error:
            raise StorageError(str(error)) from error

    def saved(self) -> list[sqlite3.Row]:
        with self._connection() as db:
            return db.execute("SELECT id, url, active FROM embedding_endpoints ORDER BY id").fetchall()

    def add(self, raw_url: str) -> None:
        url = raw_url.strip().rstrip("/")
        message = "Enter an HTTP or HTTPS server base URL without credentials, a query, or a fragment."
        if not url or any(char.isspace() or ord(char) < 32 or char == "\\" for char in url):
            raise ValueError(message)
        try:
            parts = urlsplit(url)
            port = parts.port
            hostname = parts.hostname
        except ValueError as error:
            raise ValueError(message) from error
        if (
            parts.scheme not in ("http", "https") or not hostname or parts.username is not None
            or "?" in url or "#" in url or port == 0
        ):
            raise ValueError(message)
        with self._connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO embedding_endpoints (url) VALUES (?)", (url,))

    def select(self, endpoint_id: int) -> None:
        with self._connection(write=True) as db:
            db.execute("UPDATE embedding_endpoints SET active = 0 WHERE active = 1")
            if endpoint_id and not db.execute(
                "UPDATE embedding_endpoints SET active = 1 WHERE id = ?", (endpoint_id,),
            ).rowcount:
                raise ValueError("That saved endpoint no longer exists.")

    def delete(self, endpoint_id: int) -> None:
        with self._connection(write=True) as db:
            if not db.execute("DELETE FROM embedding_endpoints WHERE id = ?", (endpoint_id,)).rowcount:
                raise ValueError("That saved endpoint no longer exists.")

    def embedder(self) -> Embedder:
        with self._connection() as db:
            active = db.execute("SELECT url FROM embedding_endpoints WHERE active = 1").fetchone()
        if active is not None and active["url"] != self.default.url:
            # Deployment credentials belong to the deployment URL only.
            return Embedder(active["url"], self.default.model, timeout=self.default.timeout)
        if self.default.url:
            return self.default
        raise NoEndpointError("Select an active llama.cpp endpoint on the Endpoints page.")
