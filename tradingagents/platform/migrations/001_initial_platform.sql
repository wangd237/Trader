PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE accounts (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT NOT NULL DEFAULT '默认实盘账户',
    currency TEXT NOT NULL DEFAULT 'CNY',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE cash_flows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    flow_type TEXT NOT NULL CHECK (flow_type IN ('INITIAL_DEPOSIT','DEPOSIT','WITHDRAW','ADJUSTMENT')),
    amount TEXT NOT NULL CHECK (
        (flow_type IN ('INITIAL_DEPOSIT','DEPOSIT','WITHDRAW') AND CAST(amount AS REAL) > 0)
        OR (flow_type = 'ADJUSTMENT' AND CAST(amount AS REAL) != 0)
    ),
    trade_date TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    is_voided INTEGER NOT NULL DEFAULT 0 CHECK (is_voided IN (0, 1)),
    voided_at TEXT,
    void_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE watchlist_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL DEFAULT '',
    board TEXT NOT NULL DEFAULT '',
    group_name TEXT NOT NULL DEFAULT '默认分组',
    industry TEXT NOT NULL DEFAULT 'UNKNOWN',
    notes TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE scan_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    trigger_source TEXT NOT NULL CHECK (trigger_source IN ('CLI','WEB')),
    use_llm INTEGER NOT NULL DEFAULT 0 CHECK (use_llm IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('RUNNING','COMPLETED','PARTIAL','FAILED')),
    total_symbols INTEGER NOT NULL DEFAULT 0,
    succeeded_symbols INTEGER NOT NULL DEFAULT 0,
    failed_symbols INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_run_id INTEGER REFERENCES scan_runs(id),
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    engine_kind TEXT NOT NULL CHECK (engine_kind IN ('ENTRY','POSITION')),
    action TEXT NOT NULL CHECK (action IN ('BUY','HOLD','SELL','REDUCE','NO_TRADE')),
    setup_type TEXT NOT NULL DEFAULT 'NONE',
    score REAL NOT NULL DEFAULT 0.0,
    rr_ratio REAL,
    entry_ref TEXT,
    entry_upper TEXT,
    stop_loss TEXT,
    tp1 TEXT,
    tp2 TEXT,
    event_risk_level TEXT NOT NULL CHECK (
        event_risk_level IN ('NONE','LOW','MEDIUM','HIGH','VETO','UNAVAILABLE','NOT_CHECKED_NO_SETUP')
    ),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE trade_plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    scan_run_id INTEGER REFERENCES scan_runs(id),
    signal_id INTEGER NOT NULL REFERENCES signals(id),
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    valid_for_date TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('BUY','SELL_PARTIAL','SELL_ALL')),
    status TEXT NOT NULL CHECK (
        status IN ('ACTIVE','BUDGET_BLOCKED','EXECUTED','PARTIALLY_EXECUTED','SUPERSEDED','EXPIRED','CANCELLED')
    ),
    priority_rank INTEGER,
    entry_ref TEXT,
    entry_upper TEXT,
    stop_loss TEXT,
    tp1 TEXT,
    tp2 TEXT,
    suggested_shares INTEGER NOT NULL DEFAULT 0 CHECK (suggested_shares >= 0),
    executed_shares INTEGER NOT NULL DEFAULT 0 CHECK (executed_shares >= 0),
    suggested_notional TEXT NOT NULL DEFAULT '0.00',
    reserved_cash TEXT NOT NULL DEFAULT '0.00',
    risk_amount TEXT NOT NULL DEFAULT '0.00',
    block_reason TEXT NOT NULL DEFAULT '',
    superseded_by_id INTEGER REFERENCES trade_plans(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    ticker TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('BUY','SELL')),
    trade_date TEXT NOT NULL,
    executed_at TEXT NOT NULL,
    shares INTEGER NOT NULL CHECK (shares > 0),
    price TEXT NOT NULL CHECK (CAST(price AS REAL) > 0),
    commission TEXT NOT NULL DEFAULT '0.00' CHECK (CAST(commission AS REAL) >= 0),
    stamp_duty TEXT NOT NULL DEFAULT '0.00' CHECK (CAST(stamp_duty AS REAL) >= 0),
    transfer_fee TEXT NOT NULL DEFAULT '0.00' CHECK (CAST(transfer_fee AS REAL) >= 0),
    other_fee TEXT NOT NULL DEFAULT '0.00' CHECK (CAST(other_fee AS REAL) >= 0),
    total_fee TEXT NOT NULL CHECK (CAST(total_fee AS REAL) >= 0),
    plan_id INTEGER REFERENCES trade_plans(id),
    init_stop_loss TEXT,
    init_tp1 TEXT,
    init_tp2 TEXT,
    note TEXT NOT NULL DEFAULT '',
    is_voided INTEGER NOT NULL DEFAULT 0 CHECK (is_voided IN (0, 1)),
    voided_at TEXT,
    void_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE corporate_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    ticker TEXT NOT NULL,
    ex_date TEXT NOT NULL,
    action_type TEXT NOT NULL CHECK (action_type IN ('CASH_DIVIDEND','BONUS_SHARES','SHARE_SPLIT','MANUAL_ADJUST')),
    cash_amount TEXT NOT NULL DEFAULT '0.00',
    share_delta INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    is_voided INTEGER NOT NULL DEFAULT 0 CHECK (is_voided IN (0, 1)),
    voided_at TEXT,
    void_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE positions (
    ticker TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    shares INTEGER NOT NULL CHECK (shares > 0),
    avg_cost TEXT NOT NULL CHECK (CAST(avg_cost AS REAL) >= 0),
    total_cost TEXT NOT NULL CHECK (CAST(total_cost AS REAL) >= 0),
    entry_date TEXT NOT NULL,
    last_trade_date TEXT NOT NULL,
    current_stop_loss TEXT,
    tp1 TEXT,
    tp2 TEXT,
    highest_since_entry TEXT,
    last_adj_factor TEXT,
    holding_days INTEGER NOT NULL DEFAULT 0 CHECK (holding_days >= 0),
    tp1_hit INTEGER NOT NULL DEFAULT 0 CHECK (tp1_hit IN (0, 1)),
    pending_forced_exit INTEGER NOT NULL DEFAULT 0 CHECK (pending_forced_exit IN (0, 1)),
    stagnation_warning INTEGER NOT NULL DEFAULT 0 CHECK (stagnation_warning IN (0, 1)),
    industry TEXT NOT NULL DEFAULT 'UNKNOWN',
    updated_at TEXT NOT NULL
);

CREATE TABLE equity_snapshots (
    trade_date TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL DEFAULT 1 REFERENCES accounts(id),
    cash TEXT NOT NULL,
    market_value TEXT NOT NULL,
    total_equity TEXT NOT NULL,
    net_inflow TEXT NOT NULL DEFAULT '0.00',
    unit_nav TEXT NOT NULL DEFAULT '1.000000',
    realized_pnl_cum TEXT NOT NULL DEFAULT '0.00',
    unrealized_pnl TEXT NOT NULL DEFAULT '0.00',
    position_pct REAL NOT NULL DEFAULT 0.0,
    portfolio_risk_pct REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE announcement_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    announcement_id TEXT NOT NULL,
    published_at TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    rule_risk_level TEXT NOT NULL CHECK (rule_risk_level IN ('NONE','LOW','MEDIUM','HIGH','VETO')),
    rule_keywords_json TEXT NOT NULL DEFAULT '[]',
    fetched_at TEXT NOT NULL,
    UNIQUE(ticker, announcement_id)
);

CREATE TABLE event_llm_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    event_risk_level TEXT NOT NULL CHECK (event_risk_level IN ('NONE','LOW','MEDIUM','HIGH','VETO')),
    catalyst_score INTEGER NOT NULL CHECK (catalyst_score BETWEEN -2 AND 2),
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(ticker, content_hash, llm_model)
);

CREATE UNIQUE INDEX uq_trade_plans_active_ticker
    ON trade_plans(account_id, ticker)
    WHERE status IN ('ACTIVE', 'BUDGET_BLOCKED');

CREATE INDEX idx_cash_flows_replay ON cash_flows(account_id, is_voided, trade_date, id);
CREATE INDEX idx_executions_replay ON executions(account_id, is_voided, trade_date, executed_at, id);
CREATE INDEX idx_executions_ticker ON executions(ticker, is_voided, trade_date);
CREATE INDEX idx_corp_actions_replay ON corporate_actions(account_id, is_voided, ex_date, id);
CREATE INDEX idx_signals_ticker_date ON signals(ticker, trade_date DESC);
CREATE INDEX idx_signals_scan_run ON signals(scan_run_id);
CREATE INDEX idx_trade_plans_status_date ON trade_plans(status, trade_date DESC);
CREATE INDEX idx_scan_runs_date ON scan_runs(trade_date DESC, id DESC);
CREATE INDEX idx_ann_cache_ticker_pub ON announcement_cache(ticker, published_at DESC);
