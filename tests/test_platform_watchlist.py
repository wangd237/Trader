"""Tests for Ticket 4: WatchlistService CRUD, optional industry fallback, and CLI."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

import cli.main as cli_main
from tradingagents.platform.db import migrate_db
from tradingagents.platform.paths import resolve_platform_paths
from tradingagents.platform.watchlist_service import WatchlistService


def _setup_watchlist(tmp_path, *, profile_loader=None) -> WatchlistService:
    paths = resolve_platform_paths(explicit_dir=tmp_path / "platform")
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)
    return WatchlistService(paths.db_path, profile_loader=profile_loader)


@pytest.mark.unit
def test_watchlist_crud_groups_and_reactivation(tmp_path):
    svc = _setup_watchlist(tmp_path)

    added = svc.add_item("600519.SH", name="贵州茅台", group_name="核心池", industry="白酒", notes="龙头")
    assert added.ticker == "600519.SH"
    assert added.board == "MAIN"
    assert added.group_name == "核心池"
    assert added.industry == "白酒"
    assert added.is_active is True

    # Duplicate active ticker rejected
    with pytest.raises(ValueError, match="already"):
        svc.add_item("600519.SH")

    svc.add_item("300750.SZ", name="宁德时代", group_name="成长池", industry="电池")
    assert len(svc.list_items()) == 2
    assert [i.ticker for i in svc.list_items(group_name="成长池")] == ["300750.SZ"]

    updated = svc.update_item("300750.SZ", group_name="核心池", notes="锂电龙头")
    assert updated.group_name == "核心池"
    assert updated.notes == "锂电龙头"

    # Soft delete & re-add reactivation
    svc.remove_item("300750.SZ")
    assert [i.ticker for i in svc.list_items(active_only=True)] == ["600519.SH"]
    assert len(svc.list_items(active_only=False)) == 2

    reactivated = svc.add_item("300750.SZ", group_name="观察池")
    assert reactivated.is_active is True
    assert reactivated.group_name == "观察池"


@pytest.mark.unit
def test_watchlist_profile_loader_enriches_or_falls_back_to_unknown(tmp_path):
    def good_loader(ticker: str):
        return {"company_name": "贵州茅台", "industry": "白酒"}

    svc_ok = _setup_watchlist(tmp_path / "ok", profile_loader=good_loader)
    item = svc_ok.add_item("600519.SH", fetch_profile=True)
    assert item.name == "贵州茅台"
    assert item.industry == "白酒"

    def broken_loader(ticker: str):
        raise ConnectionError("offline")

    svc_fail = _setup_watchlist(tmp_path / "fail", profile_loader=broken_loader)
    item_fallback = svc_fail.add_item("000001.SZ", fetch_profile=True)
    assert item_fallback.industry == "UNKNOWN"
    assert item_fallback.is_active is True


@pytest.mark.unit
def test_watchlist_accepts_unambiguous_bare_ashare_codes(tmp_path):
    svc = _setup_watchlist(tmp_path)
    for raw, canonical in (
        ("603259", "603259.SH"),
        ("000001", "000001.SZ"),
        ("300750", "300750.SZ"),
        ("688981", "688981.SH"),
        ("830799", "830799.BJ"),
    ):
        assert svc.add_item(raw).ticker == canonical

    with pytest.raises(ValueError, match="already"):
        svc.add_item("603259.SH")
    for invalid in ("123456", "60325", "603259.SZ", "603259x"):
        with pytest.raises(ValueError):
            svc.add_item(invalid)


@pytest.mark.unit
def test_watchlist_can_fill_missing_name_on_resubmit(tmp_path):
    svc = _setup_watchlist(
        tmp_path,
        profile_loader=lambda ticker: {"company_name": "药明康德", "industry": "医药"},
    )
    assert svc.add_item("603259").name == ""
    filled = svc.add_item("603259.SH", fetch_profile=True)
    assert filled.name == "药明康德"
    assert filled.industry == "医药"
    assert len(svc.list_items()) == 1


@pytest.mark.unit
def test_cli_watchlist_add_list_remove_and_fail_fast(tmp_path, monkeypatch):
    runner = CliRunner()
    monkeypatch.delenv("TRADER_DATA_DIR", raising=False)
    res_fail = runner.invoke(cli_main.app, ["watchlist", "list"])
    assert res_fail.exit_code != 0
    assert "TRADER_DATA_DIR" in res_fail.output

    monkeypatch.setenv("TRADER_DATA_DIR", str(tmp_path / "cli_wl"))
    r_add = runner.invoke(
        cli_main.app,
        ["watchlist", "add", "600519.SH", "--name", "贵州茅台", "--group", "核心池", "--industry", "白酒"],
    )
    assert r_add.exit_code == 0, r_add.output

    r_list = runner.invoke(cli_main.app, ["watchlist", "list"])
    assert r_list.exit_code == 0, r_list.output
    assert "600519.SH" in r_list.output
    assert "白酒" in r_list.output

    r_rm = runner.invoke(cli_main.app, ["watchlist", "remove", "600519.SH"])
    assert r_rm.exit_code == 0, r_rm.output

    r_list2 = runner.invoke(cli_main.app, ["watchlist", "list"])
    assert r_list2.exit_code == 0
    assert "600519.SH" not in r_list2.output
