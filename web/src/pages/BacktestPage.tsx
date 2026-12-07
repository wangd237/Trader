import { useState } from "react";
import { api, BacktestReportResponse } from "../api/client";
import { EquityChart } from "../components/EquityChart";
import { normalizeTickerInput } from "../utils/ticker";

export function BacktestPage() {
  const [ticker, setTicker] = useState("600519.SH");
  const [startDate, setStartDate] = useState("2026-06-01");
  const [endDate, setEndDate] = useState(new Date().toISOString().slice(0, 10));
  const [capital, setCapital] = useState("100000");
  const [report, setReport] = useState<BacktestReportResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    setRunning(true);
    setError("");
    try {
      const res = await api.runBacktest({
        ticker: normalizeTickerInput(ticker),
        start_date: startDate,
        end_date: endDate,
        initial_capital: Number(capital),
      });
      setReport(res);
      setTicker(res.ticker);
    } catch (err) {
      setError((err as { message?: string }).message ?? "回测执行失败");
      setReport(null);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-white/10 pb-5">
        <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
          Historical Simulation
        </div>
        <h2 className="mt-1 fin-section-title">单股日线回测（与实盘同源规则）</h2>
        <p className="mt-1 fin-section-subtitle">
          T+1 制度 · 涨跌停校验 · 跳空与盘中止损 · 分批止盈与真实费率模型
        </p>
      </div>

      <form onSubmit={handleRun} className="fin-card grid grid-cols-2 gap-3 p-5 text-xs md:grid-cols-5">
        <input
          value={ticker}
          onChange={(e) => setTicker(e.target.value)}
          placeholder="600519.SH"
          className="fin-input font-mono"
          required
        />
        <input
          type="date"
          value={startDate}
          onChange={(e) => setStartDate(e.target.value)}
          className="fin-input"
          required
        />
        <input
          type="date"
          value={endDate}
          onChange={(e) => setEndDate(e.target.value)}
          className="fin-input"
          required
        />
        <input
          type="number"
          value={capital}
          onChange={(e) => setCapital(e.target.value)}
          placeholder="初始资金"
          className="fin-input font-mono"
          required
        />
        <button type="submit" disabled={running} className="fin-btn-primary">
          {running ? "回测中..." : "运行回测"}
        </button>
      </form>

      {error && <div className="fin-alert-error">{error}</div>}

      {report && (
        <>
          <div className="grid grid-cols-2 gap-3 text-xs md:grid-cols-6">
            <Stat label="期末权益" value={report.final_equity.toFixed(2)} />
            <Stat label="总收益率" value={`${(report.total_return * 100).toFixed(2)}%`} />
            <Stat label="最大回撤" value={`${(report.max_drawdown * 100).toFixed(2)}%`} />
            <Stat label="夏普比率" value={report.sharpe_ratio?.toFixed(2) ?? "-"} />
            <Stat
              label="交易次数 / 胜率"
              value={`${report.total_trades} / ${report.win_rate !== null ? `${(report.win_rate * 100).toFixed(1)}%` : "-"}`}
            />
            <Stat label="总手续费" value={report.total_fees.toFixed(2)} />
          </div>

          <EquityChart
            title={`${report.ticker} 回测权益曲线`}
            points={report.equity_curve.map((p) => ({ time: p.date, value: p.equity }))}
            color="#ffffff"
          />

          <div className="fin-card p-5">
            <h3 className="mb-3 text-sm font-medium tracking-tight text-white">
              交易明细 ({report.trades.length})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10">
                  <tr>
                    <th className="fin-th">入场日</th>
                    <th className="fin-th">出场日</th>
                    <th className="fin-th">股数</th>
                    <th className="fin-th">入场 / 出场价</th>
                    <th className="fin-th">净盈亏</th>
                    <th className="fin-th">收益率</th>
                    <th className="fin-th">持仓天数</th>
                    <th className="fin-th">退出原因</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] text-white/80">
                  {report.trades.map((t, idx) => (
                    <tr key={`${t.entry_date}-${idx}`} className="transition hover:bg-white/[0.025]">
                      <td className="py-2.5 font-mono tabular-nums">{t.entry_date}</td>
                      <td className="font-mono tabular-nums">{t.exit_date}</td>
                      <td className="font-mono tabular-nums">{t.shares_entered}</td>
                      <td className="font-mono tabular-nums">
                        {t.entry_price.toFixed(2)} / {t.exit_price.toFixed(2)}
                      </td>
                      <td
                        className={`font-mono font-medium tabular-nums ${
                          t.net_pnl >= 0 ? "text-emerald-400" : "text-red-400"
                        }`}
                      >
                        {t.net_pnl.toFixed(2)}
                      </td>
                      <td className="font-mono tabular-nums">{(t.return_pct * 100).toFixed(2)}%</td>
                      <td className="text-white/60">{t.holding_days}d</td>
                      <td className="text-white/70">{t.exit_reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="fin-card-hover p-4">
      <div className="text-[11px] text-white/50">{label}</div>
      <div className="mt-1.5 font-mono text-sm font-semibold tabular-nums text-white">{value}</div>
    </div>
  );
}
