import { useEffect, useState } from "react";
import {
  api,
  CashFlowRecord,
  CorporateActionRecord,
  ExecutionRecord,
  PositionView,
  TradePlanView,
} from "../api/client";
import { normalizeTickerInput } from "../utils/ticker";

const todayIso = () => new Date().toISOString().slice(0, 10);

interface PendingExecutionPreview {
  ticker: string;
  direction: "BUY" | "SELL";
  shares: number;
  price: string;
  trade_date: string;
  commission: string;
  stamp_duty: string;
  plan_id: number | null;
  init_stop_loss: string | null;
  init_tp1: string | null;
  init_tp2: string | null;
  note: string;
  notional: number;
  totalFee: number;
  netCashDelta: number;
}

export function PositionsPage() {
  const [positions, setPositions] = useState<PositionView[]>([]);
  const [executions, setExecutions] = useState<ExecutionRecord[]>([]);
  const [cashFlows, setCashFlows] = useState<CashFlowRecord[]>([]);
  const [corpActions, setCorpActions] = useState<CorporateActionRecord[]>([]);
  const [activePlans, setActivePlans] = useState<TradePlanView[]>([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Risk-level inline edit
  const [editRiskTicker, setEditRiskTicker] = useState<string | null>(null);
  const [editStop, setEditStop] = useState("");
  const [editTp1, setEditTp1] = useState("");
  const [editTp2, setEditTp2] = useState("");

  // Execution form state — intentionally blank to prevent accidental fake live entries
  const [planId, setPlanId] = useState<string>("");
  const [ticker, setTicker] = useState("");
  const [direction, setDirection] = useState<"BUY" | "SELL">("BUY");
  const [shares, setShares] = useState("");
  const [price, setPrice] = useState("");
  const [tradeDate, setTradeDate] = useState(todayIso());
  const [commission, setCommission] = useState("");
  const [stampDuty, setStampDuty] = useState("");
  const [stopLoss, setStopLoss] = useState("");
  const [tp1, setTp1] = useState("");
  const [tp2, setTp2] = useState("");
  const [note, setNote] = useState("");
  const [preview, setPreview] = useState<PendingExecutionPreview | null>(null);
  const [submittingExec, setSubmittingExec] = useState(false);

  // Cash flow form — blank amount by default
  const [cfType, setCfType] = useState("DEPOSIT");
  const [cfAmount, setCfAmount] = useState("");
  const [cfDate, setCfDate] = useState(todayIso());
  const [cfNote, setCfNote] = useState("");

  // Corp action form — blank ticker by default
  const [caTicker, setCaTicker] = useState("");
  const [caType, setCaType] = useState("CASH_DIVIDEND");
  const [caDate, setCaDate] = useState(todayIso());
  const [caCash, setCaCash] = useState("0.00");
  const [caShares, setCaShares] = useState("0");

  const load = async () => {
    setError("");
    try {
      const [pos, ex, cf, ca, plans] = await Promise.all([
        api.listPositions(),
        api.listExecutions(),
        api.listCashFlows(),
        api.listCorporateActions(),
        api.listPlans("ACTIVE"),
      ]);
      setPositions(pos);
      setExecutions(ex);
      setCashFlows(cf);
      setCorpActions(ca);
      setActivePlans(plans);
    } catch (e) {
      setError((e as { message?: string }).message ?? "加载持仓与流水失败");
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const handleEstimateStops = async () => {
    setError("");
    setNotice("");
    const cleanedTicker = normalizeTickerInput(ticker);
    const numericPrice = Number(price);
    if (!cleanedTicker || !Number.isFinite(numericPrice) || numericPrice <= 0) {
      setError("请先填写有效的标的代码和成交价格，再按 ATR 估算止损/止盈");
      return;
    }
    try {
      const est = await api.estimateStops({
        ticker: cleanedTicker,
        trade_date: tradeDate,
        entry_price: numericPrice,
      });
      setStopLoss(est.stop_loss.toFixed(2));
      setTp1(est.tp1.toFixed(2));
      setTp2(est.tp2.toFixed(2));
      setNotice(`已按 ATR14(${est.atr14_raw}) 预填建议止损/止盈，可手工微调`);
    } catch (e) {
      setError((e as { message?: string }).message ?? "ATR 估算失败（不影响手工录入成交）");
    }
  };

  const handleSelectPlan = (selectedId: string) => {
    setPlanId(selectedId);
    setPreview(null);
    const matched = activePlans.find((p) => String(p.id) === selectedId);
    if (!matched) return;
    setTicker(matched.ticker);
    setDirection(matched.direction === "BUY" ? "BUY" : "SELL");
    if (matched.suggested_shares > 0) setShares(String(matched.suggested_shares));
    if (matched.entry_ref) setPrice(matched.entry_ref);
    if (matched.stop_loss) setStopLoss(matched.stop_loss);
    if (matched.tp1) setTp1(matched.tp1);
    if (matched.tp2) setTp2(matched.tp2);
  };

  const handleSaveRisk = async (sym: string) => {
    setError("");
    try {
      await api.patchRiskLevels(sym, {
        current_stop_loss: editStop || undefined,
        tp1: editTp1 || undefined,
        tp2: editTp2 || undefined,
      });
      setEditRiskTicker(null);
      setNotice(`已更新 ${sym} 的风控价位`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "更新风控价位失败");
    }
  };

  const handleVoidCashFlow = async (id: number) => {
    setError("");
    try {
      await api.voidCashFlow(id, "用户手工撤销");
      setNotice(`已作废资金流水 #${id}`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "作废资金流水失败");
    }
  };

  const handleVoidCorpAction = async (id: number) => {
    setError("");
    try {
      await api.voidCorporateAction(id, "用户手工撤销");
      setNotice(`已作废公司行为 #${id}`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "作废公司行为失败");
    }
  };

  const handlePreparePreview = (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setNotice("");

    const cleanedTicker = normalizeTickerInput(ticker);
    const numericShares = Number(shares);
    const numericPrice = Number(price);
    const numericComm = commission.trim() === "" ? 0 : Number(commission);
    const numericStamp = stampDuty.trim() === "" ? 0 : Number(stampDuty);

    if (!cleanedTicker) {
      setError("请填写标的代码（如 600519.SH）");
      return;
    }
    if (!Number.isInteger(numericShares) || numericShares <= 0) {
      setError("成交股数必须为正整数");
      return;
    }
    if (!Number.isFinite(numericPrice) || numericPrice <= 0) {
      setError("成交价格必须大于 0");
      return;
    }
    if (!Number.isFinite(numericComm) || numericComm < 0 || !Number.isFinite(numericStamp) || numericStamp < 0) {
      setError("佣金与印花税不能为负数");
      return;
    }

    const notional = numericShares * numericPrice;
    const totalFee = numericComm + numericStamp;
    const netCashDelta = direction === "BUY" ? -(notional + totalFee) : notional - totalFee;

    setPreview({
      ticker: cleanedTicker,
      direction,
      shares: numericShares,
      price: numericPrice.toFixed(2),
      trade_date: tradeDate,
      commission: numericComm.toFixed(2),
      stamp_duty: numericStamp.toFixed(2),
      plan_id: planId ? Number(planId) : null,
      init_stop_loss: stopLoss.trim() || null,
      init_tp1: tp1.trim() || null,
      init_tp2: tp2.trim() || null,
      note: note.trim(),
      notional,
      totalFee,
      netCashDelta,
    });
  };

  const handleConfirmExec = async () => {
    if (!preview) return;
    setSubmittingExec(true);
    setError("");
    setNotice("");
    try {
      await api.createExecution({
        ticker: preview.ticker,
        direction: preview.direction,
        shares: preview.shares,
        price: preview.price,
        trade_date: preview.trade_date,
        commission: preview.commission,
        stamp_duty: preview.stamp_duty,
        plan_id: preview.plan_id,
        init_stop_loss: preview.init_stop_loss,
        init_tp1: preview.init_tp1,
        init_tp2: preview.init_tp2,
        note: preview.note,
      });
      setPreview(null);
      setPlanId("");
      setTicker("");
      setShares("");
      setPrice("");
      setCommission("");
      setStampDuty("");
      setStopLoss("");
      setTp1("");
      setTp2("");
      setNote("");
      setNotice("成交已写入实盘账本并完成重放");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "录入成交失败");
    } finally {
      setSubmittingExec(false);
    }
  };

  const handleVoidExec = async (id: number) => {
    setError("");
    try {
      await api.voidExecution(id, "用户手工撤销");
      setNotice(`已作废成交 #${id}`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "作废失败");
    }
  };

  const handleRecordCashFlow = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (!cfAmount.trim() || Number(cfAmount) <= 0) {
      setError("请填写大于 0 的出入金金额");
      return;
    }
    try {
      await api.createCashFlow({ flow_type: cfType, amount: cfAmount, trade_date: cfDate, note: cfNote });
      setCfAmount("");
      setCfNote("");
      setNotice("资金流水已录入");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "资金流水录入失败");
    }
  };

  const handleRecordCorpAction = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (!caTicker.trim()) {
      setError("请填写公司行为对应的标的代码");
      return;
    }
    try {
      await api.createCorporateAction({
        ticker: normalizeTickerInput(caTicker),
        ex_date: caDate,
        action_type: caType,
        cash_amount: caCash,
        share_delta: Number(caShares),
      });
      setCaTicker("");
      setNotice("分红送转记录已录入");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "公司行为录入失败");
    }
  };

  const activeExecutions = executions.filter((e) => !e.is_voided);
  const sellExecutions = activeExecutions.filter((e) => e.direction === "SELL");
  const matchedHolding = positions.find((p) => p.ticker === normalizeTickerInput(ticker));

  return (
    <div className="space-y-6">
      <div className="border-b border-white/10 pb-5">
        <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
          Positions &amp; Immutable Ledger
        </div>
        <h2 className="mt-1 fin-section-title">持仓与成交账本</h2>
        <p className="mt-1 fin-section-subtitle">
          所有成交录入均需先预览确认，再写入实盘只追加账本（支持随时作废并自动重放）
        </p>
      </div>

      {/* Closed-loop Trade Lifecycle Strip */}
      <div className="fin-card p-4">
        <div className="mb-2.5 text-[11px] font-medium uppercase tracking-[0.14em] text-white/45">
          交易动作闭环
        </div>
        <div className="grid grid-cols-2 gap-2.5 text-xs md:grid-cols-5">
          <LifecycleStep
            step="01"
            title="交易计划"
            detail={`有效计划 ${activePlans.length} 条`}
            active={activePlans.length > 0}
          />
          <LifecycleStep
            step="02"
            title="我的决定"
            detail={planId ? `已选计划 #${planId}` : "待选计划或手工录单"}
            active={Boolean(planId || preview)}
          />
          <LifecycleStep
            step="03"
            title="实际成交"
            detail={`有效流水 ${activeExecutions.length} 笔`}
            active={activeExecutions.length > 0}
          />
          <LifecycleStep
            step="04"
            title="持仓监控"
            detail={`当前持仓 ${positions.length} 只`}
            active={positions.length > 0}
          />
          <LifecycleStep
            step="05"
            title="卖出复盘"
            detail={`已卖出 ${sellExecutions.length} 笔`}
            active={sellExecutions.length > 0}
          />
        </div>
      </div>

      {error && <div className="fin-alert-error">{error}</div>}
      {notice && <div className="fin-alert-success">{notice}</div>}

      {/* Active Positions */}
      <div className="fin-card p-5">
        <h3 className="mb-3 text-sm font-medium tracking-tight text-white">
          当前活跃持仓 ({positions.length})
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-white/10">
              <tr>
                <th className="fin-th">标的</th>
                <th className="fin-th">持仓 / T+1可卖</th>
                <th className="fin-th">成本价</th>
                <th className="fin-th">移动止损</th>
                <th className="fin-th">TP1 / TP2</th>
                <th className="fin-th">持仓天数</th>
                <th className="fin-th">状态</th>
                <th className="fin-th">风控操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] text-white/80">
              {positions.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-white/45">
                    当前无持仓
                  </td>
                </tr>
              ) : (
                positions.map((p) => {
                  const editing = editRiskTicker === p.ticker;
                  return (
                    <tr key={p.ticker} className="transition hover:bg-white/[0.025]">
                      <td className="py-3 font-mono font-semibold text-white">{p.ticker}</td>
                      <td className="font-mono tabular-nums">
                        {p.shares} / <span className="text-emerald-400">{p.available_shares}</span>
                      </td>
                      <td className="font-mono tabular-nums">{p.avg_cost}</td>
                      <td className="font-mono tabular-nums text-amber-300">
                        {editing ? (
                          <input
                            value={editStop}
                            onChange={(e) => setEditStop(e.target.value)}
                            className="fin-input w-20 py-1"
                          />
                        ) : (
                          p.current_stop_loss ?? "-"
                        )}
                      </td>
                      <td className="font-mono tabular-nums">
                        {editing ? (
                          <span className="flex gap-1">
                            <input
                              value={editTp1}
                              onChange={(e) => setEditTp1(e.target.value)}
                              placeholder="TP1"
                              className="fin-input w-16 py-1"
                            />
                            <input
                              value={editTp2}
                              onChange={(e) => setEditTp2(e.target.value)}
                              placeholder="TP2"
                              className="fin-input w-16 py-1"
                            />
                          </span>
                        ) : (
                          `${p.tp1 ?? "-"} / ${p.tp2 ?? "-"}`
                        )}
                      </td>
                      <td className="text-white/60">{p.holding_days}d</td>
                      <td className="space-x-1">
                        {p.tp1_hit && (
                          <span className="rounded-full border border-emerald-400/30 bg-emerald-400/15 px-2 py-0.5 text-[10px] text-emerald-200">
                            TP1已减半
                          </span>
                        )}
                        {p.stagnation_warning && (
                          <span className="rounded-full border border-amber-400/30 bg-amber-400/15 px-2 py-0.5 text-[10px] text-amber-200">
                            低效持仓重估
                          </span>
                        )}
                      </td>
                      <td className="space-x-3">
                        {editing ? (
                          <>
                            <button
                              type="button"
                              onClick={() => void handleSaveRisk(p.ticker)}
                              className="font-medium text-white hover:underline"
                            >
                              保存
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditRiskTicker(null)}
                              className="text-white/50 hover:text-white"
                            >
                              取消
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              setEditRiskTicker(p.ticker);
                              setEditStop(p.current_stop_loss ?? "");
                              setEditTp1(p.tp1 ?? "");
                              setEditTp2(p.tp2 ?? "");
                            }}
                            className="text-white/75 hover:text-white hover:underline"
                          >
                            调止损/止盈
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Record Execution Form with Safe Blank Defaults + Pre-Submit Preview */}
      <div className="fin-card p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-medium tracking-tight text-white">手工录入成交</h3>
            <p className="mt-0.5 text-[11px] text-white/50">
              默认留空，避免误将示例数据写入实盘账户；可先关联有效计划自动填充，提交前将展示资金影响预览
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleEstimateStops()}
            className="fin-btn-secondary py-1.5 text-[11px]"
          >
            按 ATR 估算止损/止盈
          </button>
        </div>

        <form onSubmit={handlePreparePreview} className="grid grid-cols-2 gap-3 text-xs md:grid-cols-4">
          <select
            value={planId}
            onChange={(e) => handleSelectPlan(e.target.value)}
            className="fin-select col-span-2 md:col-span-4"
          >
            <option value="">不关联交易计划（纯手工录单）</option>
            {activePlans.map((pl) => (
              <option key={pl.id} value={pl.id}>
                关联计划 #{pl.id} · {pl.ticker} · {pl.direction} · 建议 {pl.suggested_shares} 股 (止损{" "}
                {pl.stop_loss ?? "-"})
              </option>
            ))}
          </select>
          <input
            value={ticker}
            onChange={(e) => {
              setTicker(e.target.value);
              setPreview(null);
            }}
            placeholder="标的代码 如 600519.SH"
            className="fin-input font-mono"
            required
          />
          <select
            value={direction}
            onChange={(e) => {
              setDirection(e.target.value as "BUY" | "SELL");
              setPreview(null);
            }}
            className="fin-select"
          >
            <option value="BUY">BUY 买入</option>
            <option value="SELL">SELL 卖出</option>
          </select>
          <input
            value={shares}
            onChange={(e) => {
              setShares(e.target.value);
              setPreview(null);
            }}
            placeholder={
              direction === "SELL" && matchedHolding
                ? `股数（T+1可卖 ${matchedHolding.available_shares}）`
                : "成交股数（如 100）"
            }
            type="number"
            min="1"
            step="1"
            className="fin-input font-mono"
            required
          />
          <input
            value={price}
            onChange={(e) => {
              setPrice(e.target.value);
              setPreview(null);
            }}
            placeholder="实际成交价（CNY）"
            className="fin-input font-mono"
            required
          />
          <input
            value={tradeDate}
            onChange={(e) => {
              setTradeDate(e.target.value);
              setPreview(null);
            }}
            type="date"
            className="fin-input"
            required
          />
          <input
            value={commission}
            onChange={(e) => {
              setCommission(e.target.value);
              setPreview(null);
            }}
            placeholder="佣金（默认 0.00）"
            className="fin-input font-mono"
          />
          <input
            value={stampDuty}
            onChange={(e) => {
              setStampDuty(e.target.value);
              setPreview(null);
            }}
            placeholder="印花税（默认 0.00）"
            className="fin-input font-mono"
          />
          <input
            value={stopLoss}
            onChange={(e) => {
              setStopLoss(e.target.value);
              setPreview(null);
            }}
            placeholder="初始止损价（可选）"
            className="fin-input font-mono"
          />
          <input
            value={tp1}
            onChange={(e) => {
              setTp1(e.target.value);
              setPreview(null);
            }}
            placeholder="TP1 止盈价（可选）"
            className="fin-input font-mono"
          />
          <input
            value={tp2}
            onChange={(e) => {
              setTp2(e.target.value);
              setPreview(null);
            }}
            placeholder="TP2 止盈价（可选）"
            className="fin-input font-mono"
          />
          <input
            value={note}
            onChange={(e) => {
              setNote(e.target.value);
              setPreview(null);
            }}
            placeholder="交易理由 / 复盘备注（可选）"
            className="fin-input"
          />
          <button type="submit" className="fin-btn-primary">
            预览并确认录入
          </button>
        </form>

        {/* Pre-Submit Confirmation Panel */}
        {preview && (
          <div className="mt-5 rounded-2xl border border-white/25 bg-black/80 p-5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
                    preview.direction === "BUY"
                      ? "border border-emerald-400/30 bg-emerald-400/15 text-emerald-200"
                      : "border border-amber-400/30 bg-amber-400/15 text-amber-200"
                  }`}
                >
                  {preview.direction === "BUY" ? "买入确认" : "卖出确认"}
                </span>
                <span className="font-semibold text-white">提交前账本影响预览</span>
              </div>
              <span className="text-[11px] text-white/50">尚未写入数据库</span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
              <PreviewCell label="标的 / 日期" value={`${preview.ticker} · ${preview.trade_date}`} />
              <PreviewCell label="股数 × 价格" value={`${preview.shares} 股 × ¥${preview.price}`} />
              <PreviewCell
                label="成交额 / 总费用"
                value={`¥${preview.notional.toFixed(2)} / ¥${preview.totalFee.toFixed(2)}`}
              />
              <PreviewCell
                label="现金净变动"
                value={`${preview.netCashDelta >= 0 ? "+" : ""}¥${preview.netCashDelta.toFixed(2)}`}
                tone={preview.netCashDelta >= 0 ? "positive" : "negative"}
              />
            </div>

            <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[11px] text-white/60">
              <span>关联计划：{preview.plan_id ? `#${preview.plan_id}` : "无（纯手工录单）"}</span>
              <span>
                初始风控：止损 {preview.init_stop_loss ?? "-"} / TP1 {preview.init_tp1 ?? "-"} / TP2{" "}
                {preview.init_tp2 ?? "-"}
              </span>
              {preview.direction === "SELL" && matchedHolding && (
                <span>当前持仓 T+1 可卖：{matchedHolding.available_shares} 股</span>
              )}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
              <span className="text-[11px] text-white/55">
                确认后将写入实盘只追加账本并触发持仓与净值重放（误录可在下方成交流水中作废）。
              </span>
              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => setPreview(null)}
                  disabled={submittingExec}
                  className="fin-btn-secondary"
                >
                  返回修改
                </button>
                <button
                  type="button"
                  onClick={() => void handleConfirmExec()}
                  disabled={submittingExec}
                  className="fin-btn-primary"
                >
                  {submittingExec ? "写入中..." : "确认写入实盘账本"}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Executions History */}
      <div className="fin-card p-5">
        <h3 className="mb-3 text-sm font-medium tracking-tight text-white">
          成交流水 ({executions.length})
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-white/10">
              <tr>
                <th className="fin-th">#</th>
                <th className="fin-th">日期</th>
                <th className="fin-th">标的</th>
                <th className="fin-th">方向</th>
                <th className="fin-th">股数</th>
                <th className="fin-th">价格</th>
                <th className="fin-th">总费用</th>
                <th className="fin-th">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] text-white/80">
              {executions.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-white/45">
                    暂无成交流水
                  </td>
                </tr>
              ) : (
                executions.map((ex) => (
                  <tr
                    key={ex.id}
                    className={ex.is_voided ? "text-white/30 line-through" : "transition hover:bg-white/[0.025]"}
                  >
                    <td className="py-2.5 font-mono">{ex.id}</td>
                    <td className="font-mono">{ex.trade_date}</td>
                    <td className="font-mono font-medium text-white">{ex.ticker}</td>
                    <td>{ex.direction === "BUY" ? "买入" : "卖出"}</td>
                    <td className="font-mono tabular-nums">{ex.shares}</td>
                    <td className="font-mono tabular-nums">{ex.price}</td>
                    <td className="font-mono tabular-nums">{ex.total_fee}</td>
                    <td>
                      {!ex.is_voided && (
                        <button
                          type="button"
                          onClick={() => void handleVoidExec(ex.id)}
                          className="text-red-400/90 hover:text-red-300 hover:underline"
                        >
                          作废
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Cash Flows & Corporate Actions */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="fin-card p-5">
          <h3 className="mb-3 text-sm font-medium tracking-tight text-white">
            出入金与调账 ({cashFlows.length})
          </h3>
          <form onSubmit={handleRecordCashFlow} className="mb-4 grid grid-cols-2 gap-2.5 text-xs">
            <select value={cfType} onChange={(e) => setCfType(e.target.value)} className="fin-select">
              <option value="DEPOSIT">DEPOSIT 入金</option>
              <option value="WITHDRAW">WITHDRAW 出金</option>
              <option value="ADJUSTMENT">ADJUSTMENT 调账</option>
            </select>
            <input
              value={cfAmount}
              onChange={(e) => setCfAmount(e.target.value)}
              placeholder="金额（CNY）"
              className="fin-input font-mono"
            />
            <input
              value={cfDate}
              onChange={(e) => setCfDate(e.target.value)}
              type="date"
              className="fin-input"
            />
            <input
              value={cfNote}
              onChange={(e) => setCfNote(e.target.value)}
              placeholder="备注"
              className="fin-input"
            />
            <button type="submit" className="fin-btn-secondary col-span-2">
              录入资金流水
            </button>
          </form>
          <div className="max-h-44 divide-y divide-white/[0.06] overflow-y-auto text-xs">
            {cashFlows.map((cf) => (
              <div
                key={cf.id}
                className={`flex items-center justify-between py-2 ${
                  cf.is_voided ? "text-white/30 line-through" : "text-white/75"
                }`}
              >
                <span className="font-mono">
                  {cf.trade_date} {cf.flow_type}
                </span>
                <span className="flex items-center gap-3 font-mono tabular-nums">
                  {cf.amount}
                  {!cf.is_voided && cf.flow_type !== "INITIAL_DEPOSIT" && (
                    <button
                      type="button"
                      onClick={() => void handleVoidCashFlow(cf.id)}
                      className="text-red-400/90 hover:text-red-300 hover:underline"
                    >
                      作废
                    </button>
                  )}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="fin-card p-5">
          <h3 className="mb-3 text-sm font-medium tracking-tight text-white">
            分红送转 / 公司行为 ({corpActions.length})
          </h3>
          <form onSubmit={handleRecordCorpAction} className="mb-4 grid grid-cols-2 gap-2.5 text-xs">
            <input
              value={caTicker}
              onChange={(e) => setCaTicker(e.target.value)}
              placeholder="标的代码 如 600519.SH"
              className="fin-input font-mono"
            />
            <select value={caType} onChange={(e) => setCaType(e.target.value)} className="fin-select">
              <option value="CASH_DIVIDEND">CASH_DIVIDEND 分红</option>
              <option value="BONUS_SHARES">BONUS_SHARES 送股</option>
              <option value="SHARE_SPLIT">SHARE_SPLIT 拆股</option>
              <option value="MANUAL_ADJUST">MANUAL_ADJUST 调账</option>
            </select>
            <input
              value={caDate}
              onChange={(e) => setCaDate(e.target.value)}
              type="date"
              className="fin-input"
            />
            <input
              value={caCash}
              onChange={(e) => setCaCash(e.target.value)}
              placeholder="现金分红"
              className="fin-input font-mono"
            />
            <input
              value={caShares}
              onChange={(e) => setCaShares(e.target.value)}
              placeholder="股数变动"
              type="number"
              className="fin-input font-mono"
            />
            <button type="submit" className="fin-btn-secondary">
              录入公司行为
            </button>
          </form>
          <div className="max-h-44 divide-y divide-white/[0.06] overflow-y-auto text-xs">
            {corpActions.map((ca) => (
              <div
                key={ca.id}
                className={`flex items-center justify-between py-2 ${
                  ca.is_voided ? "text-white/30 line-through" : "text-white/75"
                }`}
              >
                <span className="font-mono">
                  {ca.ex_date} {ca.ticker} {ca.action_type}
                </span>
                <span className="flex items-center gap-3 font-mono tabular-nums">
                  现金 {ca.cash_amount} / 股数 {ca.share_delta}
                  {!ca.is_voided && (
                    <button
                      type="button"
                      onClick={() => void handleVoidCorpAction(ca.id)}
                      className="text-red-400/90 hover:text-red-300 hover:underline"
                    >
                      作废
                    </button>
                  )}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function LifecycleStep({
  step,
  title,
  detail,
  active,
}: {
  step: string;
  title: string;
  detail: string;
  active: boolean;
}) {
  return (
    <div
      className={`rounded-xl border px-3 py-2.5 ${
        active
          ? "border-white/25 bg-white/[0.06]"
          : "border-white/[0.07] bg-black/50"
      }`}
    >
      <div className="flex items-center gap-1.5">
        <span className="font-mono text-[10px] text-white/45">{step}</span>
        <span className="font-medium text-white">{title}</span>
      </div>
      <div className="mt-1 text-[11px] text-white/55">{detail}</div>
    </div>
  );
}

function PreviewCell({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: string;
  tone?: "positive" | "negative" | "neutral";
}) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5">
      <div className="text-[10px] text-white/45">{label}</div>
      <div
        className={`mt-1 font-mono text-xs font-semibold tabular-nums ${
          tone === "positive"
            ? "text-emerald-300"
            : tone === "negative"
              ? "text-red-300"
              : "text-white"
        }`}
      >
        {value}
      </div>
    </div>
  );
}
