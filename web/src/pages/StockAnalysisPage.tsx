import { useEffect, useState } from "react";
import { api, StockAnalysisResponse } from "../api/client";
import { KlineChart } from "../components/KlineChart";

interface StockAnalysisPageProps {
  initialTicker?: string;
}

export function StockAnalysisPage({ initialTicker = "600519.SH" }: StockAnalysisPageProps) {
  const [ticker, setTicker] = useState(initialTicker);
  const [tradeDate, setTradeDate] = useState(new Date().toISOString().slice(0, 10));
  const [data, setData] = useState<StockAnalysisResponse | null>(null);
  const [llmResult, setLlmResult] = useState<{
    event_risk_level: string;
    catalyst_score: number;
    summary: string;
    used_llm: boolean;
    fail_closed_reason: string;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [llmLoading, setLlmLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setTicker(initialTicker);
  }, [initialTicker]);

  const handleLoad = async (sym = ticker, day = tradeDate) => {
    setLoading(true);
    setError("");
    setLlmResult(null);
    try {
      const res = await api.getAnalysis(sym, day);
      setData(res);
    } catch (e) {
      setError((e as { message?: string }).message ?? "加载个股分析失败");
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  const handleTriggerLlm = async () => {
    setLlmLoading(true);
    setError("");
    try {
      const res = await api.triggerLlmEvent(ticker, tradeDate);
      setLlmResult(res);
    } catch (e) {
      setError((e as { message?: string }).message ?? "手动触发 LLM 排雷失败");
    } finally {
      setLlmLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xl font-semibold text-white">个股量化分析与公告排雷</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            value={ticker}
            onChange={(e) => setTicker(e.target.value)}
            placeholder="600519.SH"
            className="w-32 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
          />
          <input
            type="date"
            value={tradeDate}
            onChange={(e) => setTradeDate(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
          />
          <button
            onClick={() => void handleLoad()}
            disabled={loading}
            className="rounded bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {loading ? "加载中..." : "查询分析"}
          </button>
          <button
            onClick={() => void handleTriggerLlm()}
            disabled={llmLoading}
            className="rounded bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {llmLoading ? "排雷中..." : "手动触发 LLM 排雷"}
          </button>
        </div>
      </div>

      {error && <div className="rounded bg-red-950/60 p-3 text-sm text-red-300">{error}</div>}

      {llmResult && (
        <div
          className={`rounded-lg border p-4 text-xs ${
            llmResult.event_risk_level === "UNAVAILABLE" || llmResult.event_risk_level === "VETO"
              ? "border-red-700 bg-red-950/40 text-red-200"
              : "border-emerald-800 bg-emerald-950/30 text-emerald-200"
          }`}
        >
          <div className="font-semibold">
            LLM 公告排雷结果：{llmResult.event_risk_level}（催化分 {llmResult.catalyst_score}，使用 LLM：
            {llmResult.used_llm ? "是" : "否"}）
          </div>
          <div className="mt-1">{llmResult.summary}</div>
          {llmResult.fail_closed_reason && (
            <div className="mt-1 font-mono text-red-300">Fail-Closed：{llmResult.fail_closed_reason}</div>
          )}
        </div>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-3 text-xs md:grid-cols-6">
            <InfoBox label="标的" value={`${data.ticker} ${data.company_name}`} />
            <InfoBox label="动作 / 形态" value={`${data.latest_signal.action} (${data.latest_signal.setup_type})`} />
            <InfoBox label="趋势状态" value={`${data.latest_signal.stock_regime} / ${data.latest_signal.market_regime}`} />
            <InfoBox label="入场参考" value={data.latest_signal.entry_ref?.toFixed(2) ?? "-"} />
            <InfoBox label="止损 / R:R" value={`${data.latest_signal.stop_loss?.toFixed(2) ?? "-"} / ${data.latest_signal.rr_ratio?.toFixed(2) ?? "-"}`} />
            <InfoBox label="TP1 / TP2" value={`${data.latest_signal.tp1?.toFixed(2) ?? "-"} / ${data.latest_signal.tp2?.toFixed(2) ?? "-"}`} />
          </div>

          <KlineChart
            candles={data.candles}
            entryRef={data.latest_signal.entry_ref}
            stopLoss={data.latest_signal.stop_loss}
            tp1={data.latest_signal.tp1}
            tp2={data.latest_signal.tp2}
          />

          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
              <h3 className="mb-2 text-sm font-semibold text-slate-200">8 道硬风控明细</h3>
              <div className="space-y-1.5 text-xs">
                {data.risk_checks.map((chk) => (
                  <div key={chk.rule} className="flex items-start justify-between gap-2 border-b border-slate-800/60 pb-1">
                    <span className="font-mono text-slate-300">{chk.rule}</span>
                    <span className={chk.passed ? "text-emerald-400" : "text-red-400"}>
                      [{chk.severity}] {chk.detail}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
              <h3 className="mb-2 text-sm font-semibold text-slate-200">近期缓存公告 ({data.announcements.length})</h3>
              <div className="max-h-72 space-y-2 overflow-y-auto text-xs">
                {data.announcements.length === 0 ? (
                  <div className="text-slate-500">暂无公告记录</div>
                ) : (
                  data.announcements.map((a) => (
                    <div key={a.announcement_id} className="border-b border-slate-800/60 pb-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-slate-400">{a.published_at}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] ${
                            a.rule_risk_level === "VETO"
                              ? "bg-red-900 text-red-200"
                              : a.rule_risk_level === "HIGH"
                                ? "bg-amber-900 text-amber-200"
                                : "bg-slate-800 text-slate-300"
                          }`}
                        >
                          {a.rule_risk_level}
                        </span>
                      </div>
                      <div className="mt-0.5 text-slate-200">{a.title}</div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function InfoBox({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className="mt-1 font-mono text-xs font-semibold text-white">{value}</div>
    </div>
  );
}
