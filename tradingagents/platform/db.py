"""SQLite connection factory, versioned migrations, online backup, and offline restore."""
from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_RE = re.compile(r"^(\d+)_(.+)\.sql$")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class MigrationFile:
    version: int
    name: str
    path: Path
    sql: str


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect_db(db_path: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL, FK enforcement, and explicit transactions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=timeout, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run statements inside a short BEGIN IMMEDIATE transaction."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    else:
        if conn.in_transaction:
            conn.execute("COMMIT")


def discover_migrations(migrations_dir: Path | None = None) -> list[MigrationFile]:
    root = migrations_dir or MIGRATIONS_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"Migrations directory not found: {root}")
    found: list[MigrationFile] = []
    seen_versions: set[int] = set()
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        match = _MIGRATION_RE.fullmatch(path.name)
        if not match:
            continue
        version = int(match.group(1))
        name = match.group(2)
        if version in seen_versions:
            raise ValueError(f"Duplicate migration version {version}: {path.name}")
        seen_versions.add(version)
        found.append(
            MigrationFile(
                version=version,
                name=name,
                path=path,
                sql=path.read_text(encoding="utf-8"),
            )
        )
    found.sort(key=lambda item: item.version)
    return found


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL text into executable statements without using executescript implicit commits."""
    statements: list[str] = []
    buf: list[str] = []
    for line in sql.splitlines(keepends=True):
        if not buf and (not line.strip() or line.lstrip().startswith("--")):
            continue
        buf.append(line)
        candidate = "".join(buf)
        if sqlite3.complete_statement(candidate):
            cleaned = candidate.strip()
            if cleaned and not cleaned.upper().startswith("PRAGMA "):
                statements.append(cleaned)
            buf = []
    trailing = "".join(buf).strip()
    if trailing:
        raise ValueError(f"Incomplete SQL statement in migration: {trailing[:80]!r}")
    return statements


def _verify_sqlite_integrity(db_file: Path, *, require_nonempty: bool = True) -> None:
    if not db_file.is_file():
        raise FileNotFoundError(f"SQLite file not found: {db_file}")
    if require_nonempty and db_file.stat().st_size == 0:
        raise ValueError(f"SQLite file is empty (0 bytes): {db_file}")
    with closing(sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        results = [row[0] for row in rows]
        if results != ["ok"]:
            raise ValueError(f"SQLite integrity check failed for {db_file}: {results}")
        # Force schema parse so corrupted headers or non-SQLite blobs fail immediately
        conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()


def _unique_backup_path(backups_dir: Path, *, tag: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = ""
    if tag:
        clean_tag = _SAFE_TAG_RE.sub("-", tag.strip()).strip("-")
        if clean_tag:
            suffix = f"-{clean_tag}"
    candidate = backups_dir / f"trader-{stamp}{suffix}.db"
    counter = 1
    while candidate.exists():
        candidate = backups_dir / f"trader-{stamp}{suffix}-{counter}.db"
        counter += 1
    return candidate


def backup_db(
    db_path: Path,
    backups_dir: Path | None = None,
    *,
    tag: str | None = None,
) -> Path:
    """Perform an online SQLite backup, run PRAGMA integrity_check, and return backup path."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found for backup: {db_path}")
    target_dir = backups_dir or (db_path.parent.parent / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = _unique_backup_path(target_dir, tag=tag)
    tmp_path = target_dir / f".tmp-{dest_path.name}"
    tmp_path.unlink(missing_ok=True)

    try:
        with (
            closing(sqlite3.connect(str(db_path), timeout=5.0)) as src_conn,
            closing(sqlite3.connect(str(tmp_path))) as dst_conn,
        ):
            src_conn.execute("PRAGMA busy_timeout = 5000")
            src_conn.backup(dst_conn)
        _verify_sqlite_integrity(tmp_path, require_nonempty=True)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def migrate_db(
    db_path: Path,
    *,
    backups_dir: Path | None = None,
    migrations_dir: Path | None = None,
) -> list[int]:
    """Apply pending SQL migrations in BEGIN IMMEDIATE transactions, backing up existing DBs first."""
    migrations = discover_migrations(migrations_dir)
    if not migrations:
        return []

    had_existing_file = db_path.is_file() and db_path.stat().st_size > 0
    with closing(connect_db(db_path)) as conn:
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        applied = {
            int(row[0])
            for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        }
        pending = [item for item in migrations if item.version not in applied]
        if not pending:
            return []

        should_backup = bool(applied) or (had_existing_file and bool(existing_tables - {"schema_migrations"}))
        applied_now: list[int] = []
        for idx, item in enumerate(pending):
            if should_backup or idx > 0:
                backup_db(db_path, backups_dir, tag=f"pre-migrate-v{item.version}")
            statements = _split_sql_statements(item.sql)
            with transaction(conn):
                for stmt in statements:
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                    (item.version, item.name, _utc_now_iso()),
                )
            applied_now.append(item.version)
            should_backup = True
        return applied_now


def _cleanup_sqlite_sidecars(db_path: Path) -> None:
    for ext in ("-wal", "-shm", "-journal"):
        Path(f"{db_path}{ext}").unlink(missing_ok=True)


def restore_db(backup_file: Path, db_path: Path) -> Path:
    """Verify backup integrity, save .pre-restore.bak, atomically replace main DB, and clean WAL/SHM."""
    _verify_sqlite_integrity(backup_file, require_nonempty=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    staging_path = db_path.parent / f".restore-staging-{os.getpid()}.db"
    pre_restore_path = Path(f"{db_path}.pre-restore.bak")
    pre_restore_tmp = db_path.parent / f".pre-restore-tmp-{os.getpid()}.db"
    staging_path.unlink(missing_ok=True)
    pre_restore_tmp.unlink(missing_ok=True)

    try:
        # Stage verified backup into a clean standalone SQLite file on the same filesystem
        with (
            closing(sqlite3.connect(f"{backup_file.resolve().as_uri()}?mode=ro", uri=True)) as src_bak,
            closing(sqlite3.connect(str(staging_path))) as dst_stage,
        ):
            src_bak.backup(dst_stage)
        _verify_sqlite_integrity(staging_path, require_nonempty=True)

        if db_path.exists():
            # Ensure no active writer/lock holds the DB, then back up current DB before replacing
            with closing(sqlite3.connect(str(db_path), timeout=0.5, isolation_level=None)) as live_conn:
                live_conn.execute("PRAGMA busy_timeout = 500")
                live_conn.execute("BEGIN EXCLUSIVE")
                live_conn.execute("ROLLBACK")
                with closing(sqlite3.connect(str(pre_restore_tmp))) as bak_dst:
                    live_conn.backup(bak_dst)
            _verify_sqlite_integrity(pre_restore_tmp, require_nonempty=False)
            os.replace(pre_restore_tmp, pre_restore_path)

        _cleanup_sqlite_sidecars(db_path)
        os.replace(staging_path, db_path)
        _cleanup_sqlite_sidecars(db_path)
    except Exception:
        staging_path.unlink(missing_ok=True)
        pre_restore_tmp.unlink(missing_ok=True)
        raise

    return db_path
