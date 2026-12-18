import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol


class DocumentStore(Protocol):
    def save_policy(self, policy: str) -> str: ...
    def get_policy(self, policy_id: str) -> str | None: ...
    def save_claim(self, claim: str) -> str: ...
    def get_claim(self, claim_id: str) -> str | None: ...


class SQLiteDocumentStore:
    def __init__(self, db_path: Path):
        self._db_path = db_path
        self._initialized = False

    def save_policy(self, policy: str) -> str:
        policy_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO policies (id, content) VALUES (?, ?)",
                (policy_id, policy),
            )
        return policy_id

    def get_policy(self, policy_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content FROM policies WHERE id = ?",
                (policy_id,),
            ).fetchone()
        return row["content"] if row else None

    def save_claim(self, claim: str) -> str:
        claim_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO claims (id, content) VALUES (?, ?)",
                (claim_id, claim),
            )
        return claim_id

    def get_claim(self, claim_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content FROM claims WHERE id = ?",
                (claim_id,),
            ).fetchone()
        return row["content"] if row else None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            if not self._initialized:
                self._initialize(conn)
                self._initialized = True
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS policies (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL
            );
            """
        )
