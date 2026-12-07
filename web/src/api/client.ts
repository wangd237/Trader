export interface ApiError {
  status: number;
  message: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) {
        message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      const text = await res.text().catch(() => "");
      if (text) message = text;
    }
    const err: ApiError = { status: res.status, message };
    throw err;
  }
  return (await res.json()) as T;
}

export interface PortfolioRiskConfig {
  max_total_position_pct: number;
  max_single_position_pct: number;
  max_industry_pct: number;
  max_portfolio_risk_pct: number;
}

export interface AccountSummary {
  initialized: boolean;
  id?: number;
  name?: string;
  currency?: string;
  cash?: string;
  total_cost?: string;
  realized_pnl_cum?: string;
  net_cash_inflow_cum?: string;
  positions_count?: number;
  portfolio_risk_config?: PortfolioRiskConfig;
}

export interface EquitySnapshot {
  trade_date: string;
  cash: string;
  market_value: string;
  total_equity: string;
  net_inflow: string;
  unit_nav: string;
  realized_pnl_cum: string;
  unrealized_pnl: string;
  position_pct: number;
  portfolio_risk_pct: number;
}

export interface CashFlowRecord {
  id: number;
  flow_type: string;
  amount: string;
  trade_date: string;
  note: string;
  is_voided: boolean;
  void_reason?: string | null;
}

export interface PositionView {
  ticker: string;
  shares: number;
  available_shares: number;
  avg_cost: string;
  total_cost: string;
  entry_date: string;
  last_trade_date: string;
  current_stop_loss: string | null;
  tp1: string | null;
  tp2: string | null;
  highest_since_entry: string | null;
  last_adj_factor: string | null;
  holding_days: number;
  tp1_hit: boolean;
  stagnation_warning: boolean;
  industry: string;
}

export interface ExecutionRecord {
  id: number;
  ticker: string;
  direction: "BUY" | "SELL";
  trade_date: string;
  executed_at: string;
  shares: number;
  price: string;
  total_fee: string;
  plan_id: number | null;
  note: string;
  is_voided: boolean;
  void_reason?: string | null;
}

export interface CorporateActionRecord {
  id: number;
  ticker: string;
  ex_date: string;
  action_type: string;
  cash_amount: string;
  share_delta: number;
  note: string;
  is_voided: boolean;
}

export interface WatchlistItem {
  id: number;
  ticker: string;
  name: string;
  board: string;
  group_name: string;
  industry: string;
  notes: string;
  is_active: boolean;
}

export interface ScanRunView {
  id: number;
  trade_date: string;
  trigger_source: string;
  use_llm: boolean;
  status: string;
  total_symbols: number;
  succeeded_symbols: number;
  failed_symbols: number;
  summary: Record<string, unknown>;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface TradePlanView {
  id: number;
  scan_run_id: number | null;
  signal_id: number;
  ticker: string;
  trade_date: string;
  valid_for_date: string;
  direction: "BUY" | "SELL_PARTIAL" | "SELL_ALL";
  status: string;
  priority_rank: number | null;
  entry_ref: string | null;
  entry_upper: string | null;
  stop_loss: string | null;
  tp1: string | null;
  tp2: string | null;
  suggested_shares: number;
  executed_shares: number;
  suggested_notional: string;
  reserved_cash: string;
  risk_amount: string;
  block_reason: string;
  superseded_by_id: number | null;
}

export interface CandlePoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  ma10: number | null;
  ma20: number | null;
  ma60: number | null;
}

export interface RiskCheckItem {
  rule: string;
  passed: boolean;
  severity: string;
  detail: string;
}

export interface StockAnalysisResponse {
  ticker: string;
  company_name: string;
  industry: string;
  trade_date: string;
  bar_date: string;
  capital_assumption: number;
  max_position_pct: number;
  one_lot_reference_cost: number;
  candles: CandlePoint[];
  latest_signal: {
    action: string;
    setup_type: string;
    stock_regime: string;
    market_regime: string;
    entry_ref: number | null;
    entry_upper: number | null;
    stop_loss: number | null;
    tp1: number | null;
    tp2: number | null;
    rr_ratio: number | null;
    event_assessment: {
      event_risk_level: string;
      catalyst_score: number;
      summary: string;
      used_llm: boolean;
      fail_closed_reason: string;
    };
    blocking_reasons: string[];
    warnings: string[];
  };
  risk_checks: RiskCheckItem[];
  announcements: {
    id: number;
    announcement_id: string;
    published_at: string;
    title: string;
    url: string;
    rule_risk_level: string;
    rule_keywords: string[];
  }[];
}

export interface BacktestReportResponse {
  ticker: string;
  index_symbol: string;
  start_date: string;
  end_date: string;
  initial_capital: number;
  final_equity: number;
  total_return: number;
  annualized_return: number | null;
  benchmark_return: number | null;
  max_drawdown: number;
  sharpe_ratio: number | null;
  total_trades: number;
  win_rate: number | null;
  profit_factor: number | null;
  total_fees: number;
  warnings: string[];
  equity_curve: { date: string; equity: number; benchmark_equity?: number | null }[];
  trades: {
    entry_date: string;
    exit_date: string;
    shares_entered: number;
    entry_price: number;
    exit_price: number;
    net_pnl: number;
    return_pct: number;
    holding_days: number;
    exit_reason: string;
  }[];
}

export const api = {
  getHealth: () => request<{ status: string; data_dir: string; db_path: string; web_dist_ready: boolean }>("/api/v1/system/health"),
  triggerBackup: () => request<{ backup_path: string; filename: string }>("/api/v1/system/backup", { method: "POST" }),

  getAccount: () => request<AccountSummary>("/api/v1/account"),
  initAccount: (body: { initial_cash: string; name?: string; trade_date?: string }) =>
    request<AccountSummary>("/api/v1/account/init", { method: "POST", body: JSON.stringify(body) }),
  getEquityCurve: () => request<EquitySnapshot[]>("/api/v1/account/equity-curve"),
  listCashFlows: () => request<CashFlowRecord[]>("/api/v1/account/cash-flows"),
  createCashFlow: (body: { flow_type: string; amount: string; trade_date: string; note?: string }) =>
    request<CashFlowRecord>("/api/v1/account/cash-flows", { method: "POST", body: JSON.stringify(body) }),
  voidCashFlow: (id: number, reason: string) =>
    request<CashFlowRecord>(`/api/v1/account/cash-flows/${id}/void`, { method: "POST", body: JSON.stringify({ reason }) }),

  listPositions: (asOf?: string) =>
    request<PositionView[]>(asOf ? `/api/v1/positions?as_of=${encodeURIComponent(asOf)}` : "/api/v1/positions"),
  patchRiskLevels: (ticker: string, body: { current_stop_loss?: string; tp1?: string; tp2?: string }) =>
    request<PositionView>(`/api/v1/positions/${encodeURIComponent(ticker)}/risk-levels`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  listExecutions: () => request<ExecutionRecord[]>("/api/v1/executions"),
  createExecution: (body: Record<string, unknown>) =>
    request<ExecutionRecord>("/api/v1/executions", { method: "POST", body: JSON.stringify(body) }),
  voidExecution: (id: number, reason: string) =>
    request<ExecutionRecord>(`/api/v1/executions/${id}/void`, { method: "POST", body: JSON.stringify({ reason }) }),
  estimateStops: (body: { ticker: string; trade_date: string; entry_price: number }) =>
    request<{ atr14_raw: number; stop_loss: number; tp1: number; tp2: number }>("/api/v1/executions/estimate-stops", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  listCorporateActions: () => request<CorporateActionRecord[]>("/api/v1/corporate-actions"),
  createCorporateAction: (body: Record<string, unknown>) =>
    request<CorporateActionRecord>("/api/v1/corporate-actions", { method: "POST", body: JSON.stringify(body) }),
  voidCorporateAction: (id: number, reason: string) =>
    request<CorporateActionRecord>(`/api/v1/corporate-actions/${id}/void`, {
      method: "POST",
      body: JSON.stringify({ reason }),
    }),

  listWatchlist: (groupName?: string) =>
    request<WatchlistItem[]>(
      groupName ? `/api/v1/watchlist?group_name=${encodeURIComponent(groupName)}` : "/api/v1/watchlist"
    ),
  addWatchlist: (body: { ticker: string; name?: string; group_name?: string; industry?: string; notes?: string }) =>
    request<WatchlistItem>("/api/v1/watchlist", { method: "POST", body: JSON.stringify(body) }),
  updateWatchlist: (ticker: string, body: { name?: string; group_name?: string; industry?: string; notes?: string }) =>
    request<WatchlistItem>(`/api/v1/watchlist/${encodeURIComponent(ticker)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteWatchlist: (ticker: string) =>
    request<{ removed: string }>(`/api/v1/watchlist/${encodeURIComponent(ticker)}`, { method: "DELETE" }),

  runScan: (body: { trade_date?: string; use_llm?: boolean }) =>
    request<ScanRunView>("/api/v1/scans/run", { method: "POST", body: JSON.stringify(body) }),
  listScans: () => request<ScanRunView[]>("/api/v1/scans"),

  listPlans: (status?: string) =>
    request<TradePlanView[]>(status ? `/api/v1/plans?status=${encodeURIComponent(status)}` : "/api/v1/plans"),
  cancelPlan: (id: number, reason: string) =>
    request<TradePlanView>(`/api/v1/plans/${id}/cancel`, { method: "POST", body: JSON.stringify({ reason }) }),
  swapPlans: (body: { target_plan_id: number; source_plan_id: number }) =>
    request<{ activated: TradePlanView; cancelled: TradePlanView }>("/api/v1/plans/swap", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getAnalysis: (ticker: string, tradeDate?: string, capital?: number) =>
    request<StockAnalysisResponse>(
      `/api/v1/analysis/${encodeURIComponent(ticker)}?${new URLSearchParams({
        ...(tradeDate ? { trade_date: tradeDate } : {}),
        ...(capital !== undefined ? { capital: String(capital) } : {}),
      })}`
    ),
  triggerLlmEvent: (ticker: string, tradeDate?: string) =>
    request<{
      event_risk_level: string;
      catalyst_score: number;
      summary: string;
      used_llm: boolean;
      fail_closed_reason: string;
    }>(`/api/v1/analysis/${encodeURIComponent(ticker)}/llm-event`, {
      method: "POST",
      body: JSON.stringify({ trade_date: tradeDate ?? null }),
    }),

  runBacktest: (body: { ticker: string; start_date: string; end_date: string; initial_capital: number }) =>
    request<BacktestReportResponse>("/api/v1/backtest/run", { method: "POST", body: JSON.stringify(body) }),
};
