"""Tests for Ticket 1: Fail-Fast TRADER_DATA_DIR, SQLite migrations, backup, and restore."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

import cli.main as cli_main
from tradingagents.platform.db import (
    MIGRATIONS_DIR,
    backup_db,
    connect_db,
    migrate_db,
    restore_db,
)
from tradingagents.platform.paths import (
    ConfigurationError,
    resolve_data_dir,
    resolve_platform_paths,
)

EXPECTED_DOMAIN_TABLES = {
    "accounts",
    "cash_flows",
    "watchlist_items",
    "scan_runs",
    "signals",
    "trade_plans",
    "executions",
    "corporate_actions",
    "positions",
    "equity_snapshots",
    "announcement_cache",
    "event_llm_cache",
}

EXPECTED_INDEXES = {
    "uq_trade_plans_active_ticker",
    "idx_cash_flows_replay",
    "idx_executions_replay",
    "idx_executions_ticker",
    "idx_corp_actions_replay",
    "idx_signals_ticker_date",
    "idx_signals_scan_run",
    "idx_trade_plans_status_date",
    "idx_scan_runs_date",
    "idx_ann_cache_ticker_pub",
}


@pytest.mark.unit
def test_conftest_isolates_trader_data_dir_from_host():
    """Tests must never inherit a developer's real TRADER_DATA_DIR."""
    assert os.environ.get("TRADER_DATA_DIR", "") == ""


@pytest.mark.unit
def test_resolve_data_dir_fails_fast_when_unset_or_blank(monkeypatch):
    monkeypatch.delenv("TRADER_DATA_DIR", raising=False)
    with pytest.raises(ConfigurationError, match="TRADER_DATA_DIR"):
        resolve_data_dir()

    monkeypatch.setenv("TRADER_DATA_DIR", "   ")
    with pytest.raises(ConfigurationError, match="TRADER_DATA_DIR"):
        resolve_data_dir()


@pytest.mark.unit
def test_resolve_data_dir_rejects_relative_repo_internal_and_legacy_home_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADER_DATA_DIR", "./relative_data")
    with pytest.raises(ConfigurationError, match="absolute"):
        resolve_data_dir()

    repo_root = Path(__file__).resolve().parents[1]
    inside_repo = repo_root / "data_inside_repo_should_fail"
    monkeypatch.setenv("TRADER_DATA_DIR", str(inside_repo))
    with pytest.raises(ConfigurationError, match="repository"):
        resolve_data_dir()
    assert not inside_repo.exists()

    legacy_home = Path.home() / ".tradingagents"
    monkeypatch.setenv("TRADER_DATA_DIR", str(legacy_home))
    with pytest.raises(ConfigurationError):
        resolve_data_dir()

    file_target = tmp_path / "not_a_dir.txt"
    file_target.write_text("x", encoding="utf-8")
    monkeypatch.setenv("TRADER_DATA_DIR", str(file_target))
    with pytest.raises(ConfigurationError):
        resolve_data_dir()


@pytest.mark.unit
def test_resolve_platform_paths_creates_expected_subdirs(tmp_path, monkeypatch):
    target = tmp_path / "trader_data"
    monkeypatch.setenv("TRADER_DATA_DIR", str(target))

    paths = resolve_platform_paths()
    assert paths.root == target.resolve()
    assert paths.db_path == target.resolve() / "db" / "trader.db"
    for folder in (
        paths.db_dir,
        paths.market_cache_dir,
        paths.announcements_dir,
        paths.reports_dir,
        paths.logs_dir,
        paths.backups_dir,
    ):
        assert folder.is_dir()


@pytest.mark.unit
def test_connect_db_pragmas_and_initial_migration_schema_constraints(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "data")
    applied = migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    assert applied == [1]

    # Idempotent second run applies nothing
    assert migrate_db(paths.db_path, backups_dir=paths.backups_dir) == []

    with closing(connect_db(paths.db_path)) as conn:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(journal).lower() == "wal"
        assert fk == 1
        assert busy == 5000

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert EXPECTED_DOMAIN_TABLES.issubset(tables)
        assert "schema_migrations" in tables

        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert EXPECTED_INDEXES.issubset(indexes)

        # CHECK constraint on accounts(id = 1)
        conn.execute(
            "INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at) "
            "VALUES (1, '主账户', 'CNY', '{}', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at) "
                "VALUES (2, '副账户', 'CNY', '{}', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')"
            )

        # FK enforcement on cash_flows
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
                "VALUES (99, 'DEPOSIT', '100.00', '2026-12-07', '2026-12-07T00:00:00Z')"
            )

        # CHECK constraints on cash_flows amounts
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
                "VALUES (1, 'DEPOSIT', '-100.00', '2026-12-07', '2026-12-07T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
                "VALUES (1, 'ADJUSTMENT', '0.00', '2026-12-07', '2026-12-07T00:00:00Z')"
            )
        conn.execute(
            "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
            "VALUES (1, 'ADJUSTMENT', '-50.00', '2026-12-07', '2026-12-07T00:00:00Z')"
        )

        # Partial unique index uq_trade_plans_active_ticker
        conn.execute(
            "INSERT INTO signals (ticker, trade_date, engine_kind, action, event_risk_level, payload_json, created_at) "
            "VALUES ('600519.SH', '2026-12-07', 'ENTRY', 'BUY', 'NONE', '{}', '2026-12-07T00:00:00Z')"
        )
        sig_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, direction, status, created_at, updated_at) "
            "VALUES (1, ?, '600519.SH', '2026-12-07', '2026-12-08', 'BUY', 'ACTIVE', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')",
            (sig_id,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, direction, status, created_at, updated_at) "
                "VALUES (1, ?, '600519.SH', '2026-12-07', '2026-12-08', 'BUY', 'BUDGET_BLOCKED', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')",
                (sig_id,),
            )
        # Multiple SUPERSEDED plans for the same ticker are allowed
        conn.execute(
            "INSERT INTO trade_plans (account_id, signal_id, ticker, trade_date, valid_for_date, direction, status, created_at, updated_at) "
            "VALUES (1, ?, '600519.SH', '2026-12-06', '2026-12-07', 'BUY', 'SUPERSEDED', '2026-12-06T00:00:00Z', '2026-12-06T00:00:00Z')",
            (sig_id,),
        )


@pytest.mark.unit
def test_second_migration_creates_pre_migrate_backup_and_rolls_back_on_failure(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "data")
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    (mig_dir / "001_initial_platform.sql").write_text(
        (MIGRATIONS_DIR / "001_initial_platform.sql").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    assert migrate_db(paths.db_path, backups_dir=paths.backups_dir, migrations_dir=mig_dir) == [1]

    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at) "
            "VALUES (1, '测试账户', 'CNY', '{}', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')"
        )
        conn.execute("COMMIT")

    (mig_dir / "002_add_account_note.sql").write_text(
        "ALTER TABLE accounts ADD COLUMN note TEXT NOT NULL DEFAULT '';",
        encoding="utf-8",
    )
    assert migrate_db(paths.db_path, backups_dir=paths.backups_dir, migrations_dir=mig_dir) == [2]

    pre_v2_backups = list(paths.backups_dir.glob("*pre-migrate-v2*.db"))
    assert len(pre_v2_backups) == 1
    with closing(sqlite3.connect(pre_v2_backups[0])) as bconn:
        assert bconn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    # Broken migration v3 should back up pre-migrate-v3, roll back DDL, and leave version 2 intact
    (mig_dir / "003_broken.sql").write_text(
        "ALTER TABLE accounts ADD COLUMN extra_col TEXT;\nTHIS IS INVALID SQL;",
        encoding="utf-8",
    )
    with pytest.raises(sqlite3.Error):
        migrate_db(paths.db_path, backups_dir=paths.backups_dir, migrations_dir=mig_dir)

    assert len(list(paths.backups_dir.glob("*pre-migrate-v3*.db"))) == 1
    with closing(connect_db(paths.db_path)) as conn:
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert versions == [1, 2]
        cols = {r[1] for r in conn.execute("PRAGMA table_info(accounts)").fetchall()}
        assert "extra_col" not in cols


@pytest.mark.unit
def test_backup_and_restore_roundtrip_and_rejects_corrupted_backup(tmp_path):
    paths = resolve_platform_paths(explicit_dir=tmp_path / "data")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at) "
            "VALUES (1, '实盘主账户', 'CNY', '{}', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
            "VALUES (1, 'INITIAL_DEPOSIT', '100000.00', '2026-12-07', '2026-12-07T00:00:00Z')"
        )
        conn.execute("COMMIT")

    bak_path = backup_db(paths.db_path, paths.backups_dir)
    assert bak_path.is_file()
    with closing(sqlite3.connect(bak_path)) as bconn:
        assert bconn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    # Mutate live DB after backup
    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO cash_flows (account_id, flow_type, amount, trade_date, created_at) "
            "VALUES (1, 'DEPOSIT', '50000.00', '2026-12-08', '2026-12-08T00:00:00Z')"
        )
        conn.execute("COMMIT")

    # Restore over mutated live DB
    restore_db(bak_path, paths.db_path)
    pre_restore = Path(str(paths.db_path) + ".pre-restore.bak")
    assert pre_restore.is_file()
    assert not Path(str(paths.db_path) + "-wal").exists()
    assert not Path(str(paths.db_path) + "-shm").exists()

    with closing(connect_db(paths.db_path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = conn.execute("SELECT amount FROM cash_flows").fetchall()
        assert [r[0] for r in rows] == ["100000.00"]

    # Simulate deleted DB and restore from backup
    paths.db_path.unlink()
    restore_db(bak_path, paths.db_path)
    with closing(connect_db(paths.db_path)) as conn:
        assert [r[0] for r in conn.execute("SELECT amount FROM cash_flows").fetchall()] == ["100000.00"]

    # Bad backup files must fail fast without clobbering live DB
    corrupt_bak = tmp_path / "corrupt.db"
    corrupt_bak.write_bytes(b"not a valid sqlite database")
    with pytest.raises((ValueError, sqlite3.Error)):
        restore_db(corrupt_bak, paths.db_path)

    empty_bak = tmp_path / "empty.db"
    empty_bak.write_bytes(b"")
    with pytest.raises((ValueError, sqlite3.Error)):
        restore_db(empty_bak, paths.db_path)

    with closing(connect_db(paths.db_path)) as conn:
        assert [r[0] for r in conn.execute("SELECT amount FROM cash_flows").fetchall()] == ["100000.00"]

    # Active writer lock (simulating live Web server) must reject restore
    with closing(connect_db(paths.db_path)) as active_conn:
        active_conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            restore_db(bak_path, paths.db_path)
        active_conn.execute("ROLLBACK")


@pytest.mark.unit
def test_cli_db_backup_and_restore_fail_fast_without_env_and_work_with_env(tmp_path, monkeypatch):
    runner = CliRunner()
    monkeypatch.delenv("TRADER_DATA_DIR", raising=False)

    res_missing = runner.invoke(cli_main.app, ["db", "backup"])
    assert res_missing.exit_code != 0
    assert "TRADER_DATA_DIR" in res_missing.output

    data_root = tmp_path / "platform_cli"
    monkeypatch.setenv("TRADER_DATA_DIR", str(data_root))
    paths = resolve_platform_paths()
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO accounts (id, name, currency, config_json, created_at, updated_at) "
            "VALUES (1, 'CLI账户', 'CNY', '{}', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')"
        )
        conn.execute("COMMIT")

    res_bak = runner.invoke(cli_main.app, ["db", "backup"])
    assert res_bak.exit_code == 0, res_bak.output
    backups = list(paths.backups_dir.glob("trader-*.db"))
    assert len(backups) == 1

    paths.db_path.unlink()
    res_res = runner.invoke(cli_main.app, ["db", "restore", str(backups[0])])
    assert res_res.exit_code == 0, res_res.output

    with closing(connect_db(paths.db_path)) as conn:
        assert conn.execute("SELECT name FROM accounts WHERE id = 1").fetchone()[0] == "CLI账户"
