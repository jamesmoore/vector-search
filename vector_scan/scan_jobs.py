import json
import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event, Thread

from .embedding import Embedder
from .index import ScanResult, scan
from .sqlite_store import SQLiteStore
from .storage import StorageError

SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_directories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS scan_jobs (
    id INTEGER PRIMARY KEY,
    directory TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    queued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    started_at TEXT,
    finished_at TEXT,
    current_file TEXT,
    latest_seconds REAL,
    embedded INTEGER NOT NULL DEFAULT 0,
    reused INTEGER NOT NULL DEFAULT 0,
    unchanged INTEGER NOT NULL DEFAULT 0,
    removed INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    errors TEXT NOT NULL DEFAULT '[]'
);
CREATE UNIQUE INDEX IF NOT EXISTS scan_jobs_active_directory
    ON scan_jobs (directory) WHERE status IN ('queued', 'running');
"""

RECENT_ERRORS = 10


class ScanInterrupted(Exception):
    pass


class ScanJobs:
    def __init__(
        self, database: Path, embedder: Embedder, roots: list[Path],
        *, get_embedder: Callable[[], Embedder] | None = None,
    ):
        self.database = database.resolve()
        self.get_embedder = get_embedder if get_embedder is not None else lambda: embedder
        self.roots = tuple(root.resolve(strict=True) for root in roots)
        for root in self.roots:
            if not root.is_dir():
                raise ValueError(f"Scan root is not a directory: {root}")
        self.stop = Event()
        self.wake = Event()

    @contextmanager
    def _connection(self, *, write: bool = False):
        try:
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error as error:
            raise StorageError(str(error)) from error

    @contextmanager
    def running(self):
        try:
            import fcntl
        except ImportError as error:
            raise ValueError("Web scan workers currently require a POSIX host or Docker") from error
        self.database.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.database.with_name(self.database.name + ".scan-worker.lock")
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise StorageError("A web scan worker is already using this index") from error
            with closing(SQLiteStore(self.database)), self._connection() as db:
                db.executescript(SCHEMA)
                db.execute(
                    "UPDATE scan_jobs SET status = 'interrupted', finished_at = CURRENT_TIMESTAMP "
                    "WHERE status = 'running'"
                )
            # Keep the worker lock while an in-flight embedding is winding down.
            fd = os.dup(lock.fileno())
            worker = Thread(target=self._work, args=(fd,), name="vector-scan-worker", daemon=True)
            try:
                worker.start()
            except RuntimeError:
                os.close(fd)
                raise
            try:
                yield
            finally:
                self.stop.set()
                self.wake.set()
                worker.join(timeout=1)

    def _directory(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            raise ValueError("Enter an absolute directory path.")
        try:
            path = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError("The directory is unavailable.") from error
        if not any(path.is_relative_to(root) for root in self.roots) or not path.is_dir():
            raise ValueError("Choose an existing directory within an allowed scan root.")
        return path

    def add(self, raw_path: str) -> None:
        path = self._directory(raw_path)
        with self._connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO scan_directories (path) VALUES (?)", (str(path),))

    def remove(self, directory_id: int) -> None:
        with self._connection(write=True) as db:
            directory = self._saved_directory(db, directory_id)
            if self._active(db, directory):
                raise ValueError("Wait for the queued or running scan to finish.")
            db.execute("DELETE FROM scan_directories WHERE id = ?", (directory_id,))

    def enqueue(self, directory_id: int) -> None:
        with self._connection(write=True) as db:
            directory = self._saved_directory(db, directory_id)
            self._directory(directory)
            if self._active(db, directory):
                raise ValueError("This directory already has a queued or running scan.")
            db.execute("INSERT INTO scan_jobs (directory) VALUES (?)", (directory,))
        self.wake.set()

    @staticmethod
    def _saved_directory(db: sqlite3.Connection, directory_id: int) -> str:
        row = db.execute("SELECT path FROM scan_directories WHERE id = ?", (directory_id,)).fetchone()
        if row is None:
            raise ValueError("That saved directory no longer exists.")
        return row["path"]

    @staticmethod
    def _active(db: sqlite3.Connection, directory: str) -> bool:
        return db.execute(
            "SELECT 1 FROM scan_jobs WHERE directory = ? AND status IN ('queued', 'running')",
            (directory,),
        ).fetchone() is not None

    def directories(self) -> list[sqlite3.Row]:
        with self._connection() as db:
            return db.execute("SELECT id, path FROM scan_directories ORDER BY path").fetchall()

    def recent(self) -> list[sqlite3.Row]:
        with self._connection() as db:
            return db.execute(
                "SELECT * FROM scan_jobs ORDER BY status IN ('queued', 'running') DESC, id DESC LIMIT 20"
            ).fetchall()

    def _claim(self) -> sqlite3.Row | None:
        with self._connection(write=True) as db:
            return db.execute(
                "UPDATE scan_jobs SET status = 'running', started_at = CURRENT_TIMESTAMP "
                "WHERE id = (SELECT id FROM scan_jobs WHERE status = 'queued' ORDER BY id LIMIT 1) "
                "RETURNING id, directory"
            ).fetchone()

    def _work(self, lock_fd: int) -> None:
        try:
            while not self.stop.is_set():
                self.wake.clear()
                try:
                    job = self._claim()
                    if job is not None:
                        self._run(job["id"], job["directory"])
                        continue
                except StorageError:
                    logging.exception("Could not update scan jobs")
                self.wake.wait(timeout=2)
        finally:
            os.close(lock_fd)

    def _run(self, job_id: int, directory: str) -> None:
        def started(path: Path) -> None:
            if self.stop.is_set():
                raise ScanInterrupted
            with self._connection(write=True) as db:
                db.execute("UPDATE scan_jobs SET current_file = ? WHERE id = ?", (str(path), job_id))

        def progress(result: ScanResult, seconds: float | None) -> None:
            self._save(job_id, result, seconds)
            if self.stop.is_set():
                raise ScanInterrupted

        result = ScanResult()
        try:
            path = self._directory(directory)
            with closing(SQLiteStore(self.database)) as store:
                result = scan(store, self.get_embedder(), path, on_started=started, on_progress=progress)
        except ScanInterrupted:
            self._finish(job_id, "interrupted")
        except Exception as error:
            logging.exception("Web scan failed for %s", directory)
            self._finish(job_id, "failed", str(error))
        else:
            self._save(job_id, result, None)
            self._finish(job_id, "completed with errors" if result.errors else "completed")

    def _save(self, job_id: int, result: ScanResult, seconds: float | None) -> None:
        with self._connection(write=True) as db:
            db.execute(
                "UPDATE scan_jobs SET embedded = ?, reused = ?, unchanged = ?, removed = ?, "
                "error_count = ?, errors = ?, latest_seconds = COALESCE(?, latest_seconds), "
                "current_file = NULL WHERE id = ?",
                (result.embedded, result.reused, result.unchanged, result.removed,
                 len(result.errors), json.dumps(result.errors[-RECENT_ERRORS:]), seconds, job_id),
            )

    def _finish(self, job_id: int, status: str, error: str = "") -> None:
        with self._connection(write=True) as db:
            row = db.execute("SELECT errors FROM scan_jobs WHERE id = ?", (job_id,)).fetchone()
            errors = json.loads(row["errors"])
            if error:
                errors.append(error)
            db.execute(
                "UPDATE scan_jobs SET status = ?, current_file = NULL, "
                "finished_at = CURRENT_TIMESTAMP, error_count = error_count + ?, errors = ? WHERE id = ?",
                (status, int(bool(error)), json.dumps(errors[-RECENT_ERRORS:]), job_id),
            )
