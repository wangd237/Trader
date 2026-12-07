import { useState } from "react";
import { api, BacktestReportResponse } from "../api/client";
import { EquityChart } from "../components/EquityChart";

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
        ticker,
        start_date: startDate,
        end_date: endDate,
        initial_capital: Number(capital),
      });
      setReport(res);
    } catch (err) {
      setError((err as { message?: string }).message ?? "回测执行失败");
      setReport(null);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <h2 className="text-xl font-semibold text-white">单股日线回测（与实盘同源规则）</h2>

      <form onSubmit={handleRun} className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-900 p-4 text-xs md:grid-cols-5">
        <input value={ticker} onChange={(e) => setTicker(e.target.value)} placeholder="600519.SH" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white" required />
        <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
        <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
        <input type="number" value={capital} onChange={(e) => setCapital(e.target.value)} placeholder="初始资金" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white" required />
        <button type="submit" disabled={running} className="rounded bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50">
          {running ? "回测中..." : "运行回测"}
        </button>
      </form>

      {error && <div className="rounded bg-red-950/60 p-3 text-sm text-red-300">{error}</div>}

      {report && (
        <>
          <div className="grid grid-cols-2 gap-3 text-xs md:grid-cols-6">
            <Stat label="期末权益" value={report.final_equity.toFixed(2)} />
            <Stat label="总收益率" value={`${(report.total_return * 100).toFixed(2)}%`} />
            <Stat label="最大回撤" value={`${(report.max_drawdown * 100).toFixed(2)}%`} />
            <Stat label="夏普比率" value={report.sharpe_ratio?.toFixed(2) ?? "-"} />
            <Stat label="交易次数 / 胜率" value={`${report.total_trades} / ${report.win_rate !== null ? `${(report.win_rate * 100).toFixed(1)}%` : "-"}`} />
            <Stat label="总手续费" value={report.total_fees.toFixed(2)} />
          </div>

          <EquityChart
            title={`${report.ticker} 回测权益曲线`}
            points={report.equity_curve.map((p) => ({ time: p.date, value: p.equity }))}
            color="#38bdf8"
          />

          <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
            <h3 className="mb-2 text-sm font-semibold text-slate-200">交易明细 ({report.trades.length})</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2">入场日</th>
                    <th>出场日</th>
                    <th>股数</th>
                    <th>入场 / 出场价</th>
                    <th>净盈亏</th>
                    <th>收益率</th>
                    <th>持仓天数</th>
                    <th>退出原因</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {report.trades.map((t, idx) => (
                    <tr key={`${t.entry_date}-${idx}`}>
                      <td className="py-1.5 font-mono">{t.entry_date}</td>
                      <td className="font-mono">{t.exit_date}</td>
                      <td className="font-mono">{t.shares_entered}</td>
                      <td className="font-mono">
                        {t.entry_price.toFixed(2)} / {t.exit_price.toFixed(2)}
                      </td>
                      <td className={`font-mono ${t.net_pnl >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                        {t.net_pnl.toFixed(2)}
                      </td>
                      <td className="font-mono">{(t.return_pct * 100).toFixed(2)}%</td>
                      <td>{t.holding_days}d</td>
                      <td>{t.exit_reason}</td>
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
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className="mt-1 font-mono text-sm font-semibold text-white">{value}</div>
    </div>
  );
}
