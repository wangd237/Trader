import { useEffect, useState } from "react";
import { api, StockAnalysisResponse } from "../api/client";
import { KlineChart } from "../components/KlineChart";
import { normalizeTickerInput } from "../utils/ticker";
import {
  buildExecutableSummary,
  getBlockReasonLabel,
  getActionMeta,
  getEventRiskMeta,
  getRegimeLabel,
  getRiskRuleLabel,
  getSetupLabel,
  getSeverityLabel,
} from "../utils/quantLabels";

interface StockAnalysisPageProps {
  initialTicker?: string;
}

const ANALYSIS_STAGES = [
  "正在拉取双轨日线行情（不复权成交价 + 后复权指标序列）...",
  "正在计算均线、波动率与大盘/个股趋势状态...",
  "正在执行 8 道硬风控门禁并检索近期公告缓存...",
];

const LLM_STAGES = [
  "正在抓取 CNINFO 近期公告原文与标题...",
  "正在调用 LLM 进行利空排雷与催化评分（Fail-Closed 模式）...",
];

export function StockAnalysisPage({ initialTicker = "600519.SH" }: StockAnalysisPageProps) {
  const [ticker, setTicker] = useState(initialTicker);
  const [tradeDate, setTradeDate] = useState(new Date().toISOString().slice(0, 10));
  const [capital, setCapital] = useState("100000");
  const [data, setData] = useState<StockAnalysisResponse | null>(null);
  const [completedAt, setCompletedAt] = useState<string>("");
  const [llmCompletedAt, setLlmCompletedAt] = useState<string>("");
  const [llmResult, setLlmResult] = useState<{
    event_risk_level: string;
    catalyst_score: number;
    summary: string;
    used_llm: boolean;
    fail_closed_reason: string;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [llmLoading, setLlmLoading] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [showTechDetails, setShowTechDetails] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setTicker(initialTicker);
  }, [initialTicker]);

  useEffect(() => {
    if (!loading && !llmLoading) {
      setElapsedSec(0);
      return;
    }
    setElapsedSec(0);
    const timer = window.setInterval(() => {
      setElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [loading, llmLoading]);

  const nowTimeLabel = () =>
    new Date().toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });

  const handleLoad = async (sym = ticker, day = tradeDate) => {
    const analysisCapital = Number(capital);
    if (!Number.isFinite(analysisCapital) || analysisCapital <= 0) {
      setError("请输入大于 0 的测算资金（人民币）");
      return;
    }
    setLoading(true);
    setError("");
    setLlmResult(null);
    setLlmCompletedAt("");
    try {
      const res = await api.getAnalysis(normalizeTickerInput(sym), day, analysisCapital);
      setData(res);
      setTicker(res.ticker);
      setCompletedAt(nowTimeLabel());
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
      setLlmCompletedAt(nowTimeLabel());
    } catch (e) {
      setError((e as { message?: string }).message ?? "手动触发 LLM 排雷失败");
    } finally {
      setLlmLoading(false);
    }
  };

  const latestCandleDate =
    data && data.candles.length > 0 ? data.candles[data.candles.length - 1].time : null;
  const effectiveEvent = llmResult ?? data?.latest_signal.event_assessment ?? null;
  const isBlocked =
    data !== null &&
    (data.latest_signal.action === "NO_TRADE" || data.latest_signal.blocking_reasons.length > 0);
  const failedChecks = data ? data.risk_checks.filter((c) => !c.passed) : [];
  const passedChecks = data ? data.risk_checks.filter((c) => c.passed) : [];
  const orderedChecks = [...failedChecks, ...passedChecks];

  const activeStageText = loading
    ? ANALYSIS_STAGES[Math.min(Math.floor(elapsedSec / 3), ANALYSIS_STAGES.length - 1)]
    : llmLoading
      ? LLM_STAGES[Math.min(Math.floor(elapsedSec / 4), LLM_STAGES.length - 1)]
      : "";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/10 pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
            Single-Stock Intelligence
          </div>
          <h2 className="mt-1 fin-section-title">个股量化分析与公告排雷</h2>
          <p className="mt-1 fin-section-subtitle">
            先给出可执行中文结论与阻断原因，再查看参考价位、K 线结构与 8 道硬风控明细
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <input
            value={ticker}
            onChange={(e) => setTicker(e.target.value)}
            placeholder="600519.SH"
            className="fin-input w-32 font-mono"
          />
          <input
            type="date"
            value={tradeDate}
            onChange={(e) => setTradeDate(e.target.value)}
            className="fin-input"
          />
          <label className="flex items-center gap-2 text-white/65">
            测算资金（元）
            <input
              type="number"
              min="1"
              step="1000"
              value={capital}
              onChange={(e) => setCapital(e.target.value)}
              className="fin-input w-32 font-mono"
            />
          </label>
          <button
            type="button"
            onClick={() => void handleLoad()}
            disabled={loading || llmLoading}
            className="fin-btn-primary"
          >
            {loading ? `分析中 (${elapsedSec}s)` : "查询分析"}
          </button>
          <button
            type="button"
            onClick={() => void handleTriggerLlm()}
            disabled={llmLoading || loading}
            className="fin-btn-secondary"
          >
            {llmLoading ? `LLM 排雷中 (${elapsedSec}s)` : "手动触发 LLM 排雷"}
          </button>
        </div>
      </div>

      {/* Explicit Staged Loading Progress */}
      {(loading || llmLoading) && (
        <div className="fin-card flex flex-wrap items-center justify-between gap-3 border-white/20 p-4 text-xs">
          <div className="flex items-center gap-3">
            <span className="inline-block h-2.5 w-2.5 animate-pulse rounded-full bg-white" />
            <div>
              <div className="font-medium text-white">{activeStageText}</div>
              <div className="mt-0.5 text-white/55">
                {loading
                  ? "首次拉取或刷新行情与公告通常需要 3–15 秒，请稍候..."
                  : "正在抓取公告并调用 LLM 复核，通常需要 5–20 秒..."}
              </div>
            </div>
          </div>
          <span className="rounded-full border border-white/15 bg-white/[0.05] px-3 py-1 font-mono text-[11px] tabular-nums text-white/80">
            已等待 {elapsedSec}s
          </span>
        </div>
      )}

      {error && <div className="fin-alert-error">{error}</div>}

      {data && (
        <>
          {/* 1. Top Executable Chinese Decision Summary + Freshness Metadata */}
          <div
            className={`rounded-2xl border p-5 backdrop-blur-xl ${
              isBlocked
                ? "border-red-500/30 bg-red-500/[0.06]"
                : data.latest_signal.action === "BUY"
                  ? "border-emerald-400/30 bg-emerald-400/[0.06]"
                  : "border-white/15 bg-white/[0.03]"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold ${
                    isBlocked
                      ? "bg-red-500/20 text-red-200 border border-red-500/30"
                      : data.latest_signal.action === "BUY"
                        ? "bg-white text-black"
                        : "bg-white/10 text-white"
                  }`}
                >
                  {getActionMeta(data.latest_signal.action).label}
                </span>
                <span className="font-mono text-sm font-semibold text-white">
                  {data.ticker} {data.company_name}
                </span>
                <span className="text-xs text-white/50">
                  {getSetupLabel(data.latest_signal.setup_type)} · 个股
                  {getRegimeLabel(data.latest_signal.stock_regime)} / 大盘
                  {getRegimeLabel(data.latest_signal.market_regime)}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setShowTechDetails((prev) => !prev)}
                className="text-[11px] text-white/55 underline-offset-4 hover:text-white hover:underline"
              >
                {showTechDetails ? "收起内部字段" : "查看内部字段"}
              </button>
            </div>

            {/* Plain-Chinese Executable Summary */}
            <p className="mt-3 text-sm leading-relaxed text-white">
              {buildExecutableSummary(data)}
            </p>
            <div className="mt-3 text-xs leading-relaxed text-white/70">
              按 {data.capital_assumption.toLocaleString("zh-CN")} 元资金、单票仓位上限
              {Math.round(data.max_position_pct * 100)}% 测算；100 股参考成本约
              {data.one_lot_reference_cost.toLocaleString("zh-CN")} 元（另计交易费用）。
              {data.bar_date !== data.trade_date &&
                ` 请求日无该股日线，实际按 ${data.bar_date} 的收盘数据分析。`}
              {data.latest_signal.setup_type === "NONE" &&
                " 本策略只在趋势回踩或放量突破满足条件时开仓；上涨趋势本身不等于买入信号。"}
              趋势与形态依据多日行情判断；下方止损和止盈价按实际行情日的收盘数据测算，不是次日成交价。
            </div>

            {/* Blocking Reasons placed BEFORE price suggestions */}
            {(data.latest_signal.blocking_reasons.length > 0 || failedChecks.length > 0) && (
              <div className="mt-4 rounded-xl border border-red-500/25 bg-black/50 p-4">
                <div className="text-xs font-semibold text-red-200">
                  核心阻断原因（优先于下方参考价位）
                </div>
                <ul className="mt-2 space-y-1.5 text-xs text-white/85">
                  {data.latest_signal.blocking_reasons.map((reason, idx) => (
                    <li key={`br-${idx}`} className="flex items-start gap-2">
                      <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-red-400" />
                      <span>{getBlockReasonLabel(reason)}</span>
                    </li>
                  ))}
                  {data.latest_signal.blocking_reasons.length === 0 &&
                    failedChecks.map((chk) => (
                      <li key={chk.rule} className="flex items-start gap-2">
                        <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-red-400" />
                        <span>
                          <strong className="text-white">{getRiskRuleLabel(chk.rule)}：</strong>
                          {chk.detail}
                        </span>
                      </li>
                    ))}
                </ul>
              </div>
            )}

            {/* Data Freshness & LLM Audit Bar */}
            <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-white/10 pt-3 text-[11px] text-white/60">
              <span>
                行情截至：<strong className="font-mono text-white/90">{latestCandleDate ?? data.trade_date}</strong>
              </span>
              <span>
                分析请求日：<strong className="font-mono text-white/90">{data.trade_date}</strong>
              </span>
              {completedAt && (
                <span>
                  本次查询完成：<strong className="font-mono text-white/90">{completedAt}</strong>
                </span>
              )}
              <span>
                公告风险复核：
                {effectiveEvent?.used_llm ? (
                  <strong className="text-emerald-300">
                    已通过 LLM 深度排雷（{getEventRiskMeta(effectiveEvent.event_risk_level).label}
                    {llmCompletedAt ? ` · ${llmCompletedAt}` : ""}）
                  </strong>
                ) : (
                  <strong className="text-amber-300">
                    仅规则关键词初筛（尚未经 LLM 深度检查，当前评级：
                    {getEventRiskMeta(effectiveEvent?.event_risk_level ?? "NONE").label}）
                  </strong>
                )}
              </span>
            </div>

            {showTechDetails && (
              <div className="mt-3 rounded-lg border border-white/10 bg-black/70 px-3 py-2 font-mono text-[11px] text-white/55">
                action={data.latest_signal.action} · setup_type={data.latest_signal.setup_type} ·
                stock_regime={data.latest_signal.stock_regime} · market_regime=
                {data.latest_signal.market_regime} · event_risk_level=
                {effectiveEvent?.event_risk_level ?? "NONE"}
              </div>
            )}
          </div>

          {/* LLM Screening Result Card (when manually triggered) */}
          {llmResult && (
            <div
              className={`rounded-2xl border p-4 text-xs backdrop-blur-xl ${
                llmResult.event_risk_level === "UNAVAILABLE" || llmResult.event_risk_level === "VETO"
                  ? "border-red-500/30 bg-red-500/[0.08] text-red-200"
                  : "border-emerald-400/25 bg-emerald-400/[0.07] text-emerald-200"
              }`}
            >
              <div className="font-semibold text-white">
                LLM 公告深度排雷结果：{getEventRiskMeta(llmResult.event_risk_level).label}（催化分{" "}
                {llmResult.catalyst_score}，使用 LLM：{llmResult.used_llm ? "是" : "否"}）
              </div>
              <div className="mt-1.5 leading-relaxed text-white/80">{llmResult.summary}</div>
              {llmResult.fail_closed_reason && (
                <div className="mt-2 font-mono text-red-300">
                  安全闭环拦截原因：{llmResult.fail_closed_reason}
                </div>
              )}
            </div>
          )}

          {/* 2. Risk geometry reference (clearly labeled if blocked) */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-white/75">
                {isBlocked ? "风控结构参考价位（当前已被阻断，仅供观察）" : "风控参考价位"}
              </span>
              {isBlocked && (
                <span className="rounded-full border border-white/15 bg-white/[0.04] px-2.5 py-0.5 text-[10px] text-white/60">
                  非买入指令
                </span>
              )}
            </div>
            <div className={`grid grid-cols-2 gap-3 text-xs md:grid-cols-5 ${isBlocked ? "opacity-75" : ""}`}>
              <InfoBox label="执行结论" value={getActionMeta(data.latest_signal.action).shortLabel} />
              <InfoBox label="技术形态" value={getSetupLabel(data.latest_signal.setup_type)} />
              <InfoBox
                label="个股 / 大盘趋势"
                value={`${getRegimeLabel(data.latest_signal.stock_regime)} / ${getRegimeLabel(
                  data.latest_signal.market_regime
                )}`}
              />
              <InfoBox
                label="止损价 / 盈亏比"
                value={`${data.latest_signal.stop_loss?.toFixed(2) ?? "-"} / ${
                  data.latest_signal.rr_ratio?.toFixed(2) ?? "-"
                }`}
              />
              <InfoBox
                label="止盈 TP1 / TP2"
                value={`${data.latest_signal.tp1?.toFixed(2) ?? "-"} / ${
                  data.latest_signal.tp2?.toFixed(2) ?? "-"
                }`}
              />
            </div>
          </div>

          <KlineChart
            candles={data.candles}
            stopLoss={data.latest_signal.stop_loss}
            tp1={data.latest_signal.tp1}
            tp2={data.latest_signal.tp2}
          />

          <div className="grid gap-4 lg:grid-cols-2">
            {/* 8 Hard Risk Gates in Plain Chinese */}
            <div className="fin-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-medium tracking-tight text-white">
                  8 道硬风控明细（通过 {passedChecks.length}/{data.risk_checks.length}）
                </h3>
                {failedChecks.length > 0 && (
                  <span className="rounded-full border border-red-500/30 bg-red-500/15 px-2.5 py-0.5 text-[10px] font-medium text-red-200">
                    {failedChecks.length} 项未通过
                  </span>
                )}
              </div>
              <div className="divide-y divide-white/[0.06] text-xs">
                {orderedChecks.map((chk) => (
                  <div key={chk.rule} className="flex items-start justify-between gap-3 py-2.5">
                    <div>
                      <div className="font-medium text-white">{getRiskRuleLabel(chk.rule)}</div>
                      {showTechDetails && (
                        <div className="mt-0.5 font-mono text-[10px] text-white/40">{chk.rule}</div>
                      )}
                    </div>
                    <div className="text-right">
                      <span
                        className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          chk.passed
                            ? "border border-emerald-400/25 bg-emerald-400/10 text-emerald-300"
                            : "border border-red-500/30 bg-red-500/15 text-red-200"
                        }`}
                      >
                        {chk.passed ? "通过" : getSeverityLabel(chk.severity)}
                      </span>
                      <div className="mt-1 max-w-xs text-[11px] text-white/70">{chk.detail}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Recent Cached Announcements */}
            <div className="fin-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-medium tracking-tight text-white">
                  近期缓存公告 ({data.announcements.length})
                </h3>
                <span className="text-[11px] text-white/45">CNINFO 公告源</span>
              </div>
              <div className="max-h-80 divide-y divide-white/[0.06] overflow-y-auto text-xs">
                {data.announcements.length === 0 ? (
                  <div className="py-8 text-center text-white/45">暂无公告记录</div>
                ) : (
                  data.announcements.map((a) => {
                    const riskMeta = getEventRiskMeta(a.rule_risk_level);
                    return (
                      <div key={a.announcement_id} className="py-2.5">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[11px] text-white/45">{a.published_at}</span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                              riskMeta.tone === "negative"
                                ? "border border-red-500/30 bg-red-500/15 text-red-200"
                                : riskMeta.tone === "warning"
                                  ? "border border-amber-500/30 bg-amber-500/15 text-amber-200"
                                  : "border border-white/10 bg-white/[0.05] text-white/70"
                            }`}
                          >
                            {riskMeta.label}
                          </span>
                        </div>
                        <div className="mt-1 text-white/85">{a.title}</div>
                      </div>
                    );
                  })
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
    <div className="fin-card-hover p-4">
      <div className="text-[11px] text-white/50">{label}</div>
      <div className="mt-1.5 font-mono text-xs font-semibold tabular-nums text-white">{value}</div>
    </div>
  );
}
