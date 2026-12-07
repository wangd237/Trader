"""Integration tests for Ticket 6A: FastAPI app, lifespan, static fallback, and core /api/v1 routers."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tradingagents.platform.db import connect_db, migrate_db
from tradingagents.platform.paths import ConfigurationError, resolve_platform_paths
from tradingagents.platform.web.app import create_app


@pytest.mark.unit
def test_watchlist_api_looks_up_missing_name_and_normalizes_code(tmp_path, monkeypatch):
    requested = []

    def profile_loader(ticker):
        requested.append(ticker)
        return {"company_name": "药明康德", "industry": "医药"}

    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.ashare.load_security_profile", profile_loader
    )
    app = create_app(
        data_dir=tmp_path / "platform_profile",
        static_dir=tmp_path / "no_dist",
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/watchlist", json={"ticker": "603259"})
        assert response.status_code == 201, response.text
        assert response.json()["ticker"] == "603259.SH"
        assert response.json()["name"] == "药明康德"
        assert response.json()["industry"] == "医药"
        assert requested == ["603259.SH"]
        assert client.patch("/api/v1/watchlist/603259", json={"notes": "关注"}).status_code == 200
        assert client.delete("/api/v1/watchlist/603259").json()["removed"] == "603259.SH"


@pytest.mark.unit
def test_lifespan_fails_fast_without_trader_data_dir(monkeypatch):
    monkeypatch.delenv("TRADER_DATA_DIR", raising=False)
    app = create_app()
    with pytest.raises(ConfigurationError), TestClient(app):
        pass


@pytest.mark.unit
def test_lifespan_cleans_stale_scans_and_handles_missing_vs_present_web_dist(tmp_path):
    data_root = tmp_path / "platform_data"
    paths = resolve_platform_paths(explicit_dir=data_root)
    migrate_db(paths.db_path, backups_dir=paths.backups_dir)

    with closing(connect_db(paths.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO scan_runs (trade_date, trigger_source, use_llm, status, started_at) "
            "VALUES ('2026-12-07', 'WEB', 0, 'RUNNING', '2026-12-07T08:00:00Z')"
        )
        conn.execute("COMMIT")

    missing_dist = tmp_path / "no_such_dist"
    app = create_app(data_dir=data_root, static_dir=missing_dist)
    with TestClient(app) as client:
        health = client.get("/api/v1/system/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["web_dist_ready"] is False

        root = client.get("/")
        assert root.status_code == 200
        assert "web/dist" in root.text

    with closing(connect_db(paths.db_path)) as conn:
        status = conn.execute("SELECT status FROM scan_runs").fetchone()[0]
        assert status == "FAILED"

    # When web/dist exists, root & SPA routes serve index.html
    dist_dir = tmp_path / "dist_ok"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Trader SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app_spa = create_app(data_dir=data_root, static_dir=dist_dir)
    with TestClient(app_spa) as client:
        assert "Trader SPA" in client.get("/").text
        assert "Trader SPA" in client.get("/positions").text
        assert "console.log('ok')" in client.get("/assets/app.js").text
        assert client.get("/api/v1/nonexistent").status_code == 404


@pytest.mark.unit
def test_core_api_account_positions_executions_corp_actions_watchlist_and_backup(tmp_path):
    data_root = tmp_path / "platform_api"
    app = create_app(data_dir=data_root, static_dir=tmp_path / "no_dist")

    with TestClient(app) as client:
        # Uninitialized account
        r0 = client.get("/api/v1/account")
        assert r0.status_code == 200
        assert r0.json()["initialized"] is False

        # Init account
        r_init = client.post(
            "/api/v1/account/init",
            json={"initial_cash": "100000.00", "name": "实盘Web账户", "trade_date": "2026-12-01"},
        )
        assert r_init.status_code == 201, r_init.text
        assert r_init.json()["cash"] == "100000.00"

        # Update config
        r_cfg = client.patch(
            "/api/v1/account/config",
            json={"name": "量化主账户", "portfolio_risk": {"max_total_position_pct": 0.75}},
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["name"] == "量化主账户"
        assert r_cfg.json()["portfolio_risk_config"]["max_total_position_pct"] == 0.75

        # Cash flow + void
        r_cf = client.post(
            "/api/v1/account/cash-flows",
            json={"flow_type": "DEPOSIT", "amount": "20000.00", "trade_date": "2026-12-02", "note": "转入"},
        )
        assert r_cf.status_code == 201
        cf_id = r_cf.json()["id"]
        assert len(client.get("/api/v1/account/cash-flows").json()) == 2
        r_cf_void = client.post(f"/api/v1/account/cash-flows/{cf_id}/void", json={"reason": "测试作废"})
        assert r_cf_void.status_code == 200
        assert r_cf_void.json()["is_voided"] is True

        # Watchlist CRUD
        r_wl_add = client.post(
            "/api/v1/watchlist",
            json={"ticker": "600519.SH", "name": "贵州茅台", "group_name": "核心池", "industry": "白酒"},
        )
        assert r_wl_add.status_code == 201
        assert client.get("/api/v1/watchlist").json()[0]["ticker"] == "600519.SH"
        r_wl_upd = client.patch("/api/v1/watchlist/600519.SH", json={"notes": "消费龙头"})
        assert r_wl_upd.status_code == 200
        assert r_wl_upd.json()["notes"] == "消费龙头"

        # Execution BUY + position risk update + corp action + void
        r_buy = client.post(
            "/api/v1/executions",
            json={
                "ticker": "600519",
                "direction": "BUY",
                "shares": 200,
                "price": "20.00",
                "trade_date": "2026-12-02",
                "commission": "5.00",
                "init_stop_loss": "18.50",
                "init_tp1": "23.00",
                "init_tp2": "25.00",
            },
        )
        assert r_buy.status_code == 201, r_buy.text
        pos_list = client.get("/api/v1/positions", params={"as_of": "2026-12-03"}).json()
        assert len(pos_list) == 1
        assert pos_list[0]["available_shares"] == 200

        # Invalid as_of date must return 422 (Fail-Fast, never swallowed as 200 [])
        r_bad_date = client.get("/api/v1/positions", params={"as_of": "not-a-date"})
        assert r_bad_date.status_code == 422

        r_risk = client.patch(
            "/api/v1/positions/600519.SH/risk-levels",
            json={"current_stop_loss": "19.20"},
        )
        assert r_risk.status_code == 200
        assert r_risk.json()["current_stop_loss"] == "19.20"

        r_ca = client.post(
            "/api/v1/corporate-actions",
            json={
                "ticker": "600519.SH",
                "ex_date": "2026-12-04",
                "action_type": "CASH_DIVIDEND",
                "cash_amount": "100.00",
            },
        )
        assert r_ca.status_code == 201
        ca_id = r_ca.json()["id"]
        assert len(client.get("/api/v1/corporate-actions").json()) == 1
        assert client.post(f"/api/v1/corporate-actions/{ca_id}/void", json={"reason": "撤销"}).status_code == 200

        # Online backup via API
        r_bak = client.post("/api/v1/system/backup")
        assert r_bak.status_code == 200
        assert Path(r_bak.json()["backup_path"]).is_file()

        # Equity curve endpoint
        assert client.get("/api/v1/account/equity-curve").status_code == 200

        # Watchlist delete
        assert client.delete("/api/v1/watchlist/600519.SH").status_code == 200
        assert client.get("/api/v1/watchlist").json() == []
