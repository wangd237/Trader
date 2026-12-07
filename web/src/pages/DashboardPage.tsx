import { useEffect, useState } from "react";
import { api, AccountSummary, EquitySnapshot } from "../api/client";
import { EquityChart } from "../components/EquityChart";

export function DashboardPage() {
  const [account, setAccount] = useState<AccountSummary | null>(null);
  const [snapshots, setSnapshots] = useState<EquitySnapshot[]>([]);
  const [error, setError] = useState<string>("");
  const [message, setMessage] = useState<string>("");
  const [initCash, setInitCash] = useState<string>("100000.00");
  const [initName, setInitName] = useState<string>("默认实盘账户");
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setError("");
    try {
      const [acct, curve] = await Promise.all([api.getAccount(), api.getEquityCurve()]);
      setAccount(acct);
      setSnapshots(curve);
    } catch (e) {
      setError((e as { message?: string }).message ?? "加载账户总览失败");
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const handleInit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api.initAccount({ initial_cash: initCash, name: initName });
      setMessage("账户初始化成功");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "初始化失败");
    } finally {
      setBusy(false);
    }
  };

  const handleBackup = async () => {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const res = await api.triggerBackup();
      setMessage(`在线备份成功并通过完整性校验：${res.filename}`);
    } catch (err) {
      setError((err as { message?: string }).message ?? "备份失败");
    } finally {
      setBusy(false);
    }
  };

  const latest = snapshots.length > 0 ? snapshots[snapshots.length - 1] : null;
  const estTotalEquity =
    latest?.total_equity ??
    (account?.cash !== undefined && account?.total_cost !== undefined
      ? (Number(account.cash) + Number(account.total_cost)).toFixed(2)
      : account?.cash ?? "-");
  const estPosPct =
    latest !== null
      ? `${(latest.position_pct * 100).toFixed(1)}%`
      : account?.cash !== undefined && account?.total_cost !== undefined
        ? (() => {
            const total = Number(account.cash) + Number(account.total_cost);
            return total > 0 ? `${((Number(account.total_cost) / total) * 100).toFixed(1)}%` : "0.0%";
          })()
        : "0.0%";
  const navPoints = snapshots.map((s) => ({
    time: s.trade_date,
    value: Number(s.unit_nav),
  }));

  if (account && !account.initialized) {
    return (
      <div className="mx-auto max-w-lg fin-card p-8">
        <div className="mb-1 text-[11px] font-medium uppercase tracking-[0.14em] text-white/45">
          Account Bootstrap
        </div>
        <h2 className="text-xl font-semibold tracking-tight text-white">初始化真实交易账户</h2>
        <p className="mt-2 text-xs leading-relaxed text-white/65">
          首次使用需设定初始资金（作为只追加账本的首条 INITIAL_DEPOSIT 流水）。
        </p>
        {error && <div className="mt-4 fin-alert-error">{error}</div>}
        <form onSubmit={handleInit} className="mt-6 space-y-4">
          <div>
            <label className="block text-[11px] font-medium text-white/60">账户名称</label>
            <input
              value={initName}
              onChange={(e) => setInitName(e.target.value)}
              className="fin-input mt-1.5 w-full"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-white/60">初始资金 (CNY)</label>
            <input
              value={initCash}
              onChange={(e) => setInitCash(e.target.value)}
              className="fin-input mt-1.5 w-full font-mono"
              required
            />
          </div>
          <button
            type="submit"
            disabled={busy}
            className="fin-btn-primary mt-2 w-full py-3"
          >
            {busy ? "创建中..." : "创建账户"}
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/10 pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
            Portfolio Overview
          </div>
          <h2 className="mt-1 fin-section-title">{account?.name ?? "账户总览"}</h2>
          <p className="mt-1 fin-section-subtitle">
            单账户 Decimal 账本 · TWR 时间加权净值 · 在线安全备份
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => void load()}
            className="fin-btn-secondary"
          >
            刷新数据
          </button>
          <button
            type="button"
            onClick={() => void handleBackup()}
            disabled={busy}
            className="fin-btn-primary"
          >
            立即在线备份
          </button>
        </div>
      </div>

      {error && <div className="fin-alert-error">{error}</div>}
      {message && <div className="fin-alert-success">{message}</div>}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-6">
        <MetricCard
          label={latest ? "总资产 (CNY)" : "估算总资产 (按成本)"}
          value={estTotalEquity}
        />
        <MetricCard label="可用现金" value={account?.cash ?? "-"} />
        <MetricCard label={latest ? "当前仓位" : "估算仓位 (按成本)"} value={estPosPct} />
        <MetricCard label="累计已实现盈亏" value={account?.realized_pnl_cum ?? "0.00"} />
        <MetricCard label="浮动盈亏" value={latest?.unrealized_pnl ?? "0.00"} />
        <MetricCard
          label="组合风险敞口"
          value={latest ? `${(latest.portfolio_risk_pct * 100).toFixed(2)}%` : "0.00%"}
        />
      </div>

      <EquityChart points={navPoints} title="TWR 份额净值曲线 (Unit NAV)" color="#ffffff" />

      {account?.portfolio_risk_config && (
        <div className="fin-card p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-medium tracking-tight text-white">账户级 5 维风控阈值</h3>
            <span className="font-mono text-[11px] uppercase tracking-wider text-white/40">
              HARD LIMITS
            </span>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
            <RiskPill
              label="总仓位上限"
              value={`${(account.portfolio_risk_config.max_total_position_pct * 100).toFixed(0)}%`}
            />
            <RiskPill
              label="单票上限"
              value={`${(account.portfolio_risk_config.max_single_position_pct * 100).toFixed(0)}%`}
            />
            <RiskPill
              label="单行业上限"
              value={`${(account.portfolio_risk_config.max_industry_pct * 100).toFixed(0)}%`}
            />
            <RiskPill
              label="组合风险敞口上限"
              value={`${(account.portfolio_risk_config.max_portfolio_risk_pct * 100).toFixed(1)}%`}
            />
          </div>
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="fin-card-hover p-4">
      <div className="text-[11px] text-white/50">{label}</div>
      <div className="mt-2 font-mono text-lg font-semibold tabular-nums tracking-tight text-white">
        {value}
      </div>
    </div>
  );
}

function RiskPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.08] bg-black/60 px-3.5 py-2.5">
      <div className="text-[11px] text-white/50">{label}</div>
      <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-white">{value}</div>
    </div>
  );
}
