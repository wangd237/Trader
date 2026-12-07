import { useEffect, useState } from "react";
import {
  api,
  CashFlowRecord,
  CorporateActionRecord,
  ExecutionRecord,
  PositionView,
} from "../api/client";

const todayIso = () => new Date().toISOString().slice(0, 10);

export function PositionsPage() {
  const [positions, setPositions] = useState<PositionView[]>([]);
  const [executions, setExecutions] = useState<ExecutionRecord[]>([]);
  const [cashFlows, setCashFlows] = useState<CashFlowRecord[]>([]);
  const [corpActions, setCorpActions] = useState<CorporateActionRecord[]>([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Execution form state
  const [ticker, setTicker] = useState("600519.SH");
  const [direction, setDirection] = useState<"BUY" | "SELL">("BUY");
  const [shares, setShares] = useState("100");
  const [price, setPrice] = useState("20.00");
  const [tradeDate, setTradeDate] = useState(todayIso());
  const [commission, setCommission] = useState("5.00");
  const [stampDuty, setStampDuty] = useState("0.00");
  const [stopLoss, setStopLoss] = useState("");
  const [tp1, setTp1] = useState("");
  const [tp2, setTp2] = useState("");
  const [note, setNote] = useState("");

  // Cash flow form
  const [cfType, setCfType] = useState("DEPOSIT");
  const [cfAmount, setCfAmount] = useState("10000.00");
  const [cfDate, setCfDate] = useState(todayIso());
  const [cfNote, setCfNote] = useState("");

  // Corp action form
  const [caTicker, setCaTicker] = useState("600519.SH");
  const [caType, setCaType] = useState("CASH_DIVIDEND");
  const [caDate, setCaDate] = useState(todayIso());
  const [caCash, setCaCash] = useState("0.00");
  const [caShares, setCaShares] = useState("0");

  const load = async () => {
    setError("");
    try {
      const [pos, ex, cf, ca] = await Promise.all([
        api.listPositions(),
        api.listExecutions(),
        api.listCashFlows(),
        api.listCorporateActions(),
      ]);
      setPositions(pos);
      setExecutions(ex);
      setCashFlows(cf);
      setCorpActions(ca);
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
    try {
      const est = await api.estimateStops({
        ticker,
        trade_date: tradeDate,
        entry_price: Number(price),
      });
      setStopLoss(est.stop_loss.toFixed(2));
      setTp1(est.tp1.toFixed(2));
      setTp2(est.tp2.toFixed(2));
      setNotice(`已按 ATR14(${est.atr14_raw}) 预填建议止损/止盈，可手工微调`);
    } catch (e) {
      setError((e as { message?: string }).message ?? "ATR 估算失败（不影响手工录入成交）");
    }
  };

  const handleRecordExec = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setNotice("");
    try {
      await api.createExecution({
        ticker,
        direction,
        shares: Number(shares),
        price,
        trade_date: tradeDate,
        commission,
        stamp_duty: stampDuty,
        init_stop_loss: stopLoss || null,
        init_tp1: tp1 || null,
        init_tp2: tp2 || null,
        note,
      });
      setNotice("成交已录入并完成账本重放");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "录入成交失败");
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
    try {
      await api.createCashFlow({ flow_type: cfType, amount: cfAmount, trade_date: cfDate, note: cfNote });
      setNotice("资金流水已录入");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "资金流水录入失败");
    }
  };

  const handleRecordCorpAction = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    try {
      await api.createCorporateAction({
        ticker: caTicker,
        ex_date: caDate,
        action_type: caType,
        cash_amount: caCash,
        share_delta: Number(caShares),
      });
      setNotice("分红送转记录已录入");
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "公司行为录入失败");
    }
  };

  return (
    <div className="space-y-6">
      <h2 className="text-xl font-semibold text-white">持仓与成交账本</h2>
      {error && <div className="rounded bg-red-950/60 p-3 text-sm text-red-300">{error}</div>}
      {notice && <div className="rounded bg-emerald-950/60 p-3 text-sm text-emerald-300">{notice}</div>}

      {/* Active Positions */}
      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">当前活跃持仓 ({positions.length})</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">标的</th>
                <th>持仓 / T+1可卖</th>
                <th>成本价</th>
                <th>移动止损</th>
                <th>TP1 / TP2</th>
                <th>持仓天数</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {positions.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-4 text-center text-slate-500">
                    当前无持仓
                  </td>
                </tr>
              ) : (
                positions.map((p) => (
                  <tr key={p.ticker}>
                    <td className="py-2 font-mono font-semibold text-white">{p.ticker}</td>
                    <td className="font-mono">
                      {p.shares} / <span className="text-emerald-400">{p.available_shares}</span>
                    </td>
                    <td className="font-mono">{p.avg_cost}</td>
                    <td className="font-mono text-amber-300">{p.current_stop_loss ?? "-"}</td>
                    <td className="font-mono">
                      {p.tp1 ?? "-"} / {p.tp2 ?? "-"}
                    </td>
                    <td>{p.holding_days}d</td>
                    <td className="space-x-1">
                      {p.tp1_hit && (
                        <span className="rounded bg-emerald-900 px-1.5 py-0.5 text-[10px] text-emerald-300">
                          TP1已减半
                        </span>
                      )}
                      {p.stagnation_warning && (
                        <span className="rounded bg-amber-900 px-1.5 py-0.5 text-[10px] text-amber-200">
                          低效持仓重估
                        </span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Record Execution Form */}
      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-200">手工录入成交</h3>
          <button
            type="button"
            onClick={() => void handleEstimateStops()}
            className="rounded border border-indigo-600 px-2.5 py-1 text-xs text-indigo-300 hover:bg-indigo-950"
          >
            按 ATR 估算止损/止盈
          </button>
        </div>
        <form onSubmit={handleRecordExec} className="grid grid-cols-2 gap-3 text-xs md:grid-cols-4">
          <input value={ticker} onChange={(e) => setTicker(e.target.value)} placeholder="标的代码" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
          <select value={direction} onChange={(e) => setDirection(e.target.value as "BUY" | "SELL")} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white">
            <option value="BUY">BUY 买入</option>
            <option value="SELL">SELL 卖出</option>
          </select>
          <input value={shares} onChange={(e) => setShares(e.target.value)} placeholder="股数" type="number" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
          <input value={price} onChange={(e) => setPrice(e.target.value)} placeholder="成交价" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
          <input value={tradeDate} onChange={(e) => setTradeDate(e.target.value)} type="date" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
          <input value={commission} onChange={(e) => setCommission(e.target.value)} placeholder="佣金" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <input value={stampDuty} onChange={(e) => setStampDuty(e.target.value)} placeholder="印花税" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <input value={stopLoss} onChange={(e) => setStopLoss(e.target.value)} placeholder="初始止损 (可选)" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <input value={tp1} onChange={(e) => setTp1(e.target.value)} placeholder="TP1 (可选)" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <input value={tp2} onChange={(e) => setTp2(e.target.value)} placeholder="TP2 (可选)" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="备注" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
          <button type="submit" className="rounded bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500">
            录入成交
          </button>
        </form>
      </div>

      {/* Executions History */}
      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <h3 className="mb-2 text-sm font-semibold text-slate-200">成交流水 ({executions.length})</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">#</th>
                <th>日期</th>
                <th>标的</th>
                <th>方向</th>
                <th>股数</th>
                <th>价格</th>
                <th>总费用</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {executions.map((ex) => (
                <tr key={ex.id} className={ex.is_voided ? "text-slate-500 line-through" : ""}>
                  <td className="py-1.5 font-mono">{ex.id}</td>
                  <td>{ex.trade_date}</td>
                  <td className="font-mono">{ex.ticker}</td>
                  <td>{ex.direction}</td>
                  <td className="font-mono">{ex.shares}</td>
                  <td className="font-mono">{ex.price}</td>
                  <td className="font-mono">{ex.total_fee}</td>
                  <td>
                    {!ex.is_voided && (
                      <button
                        onClick={() => void handleVoidExec(ex.id)}
                        className="text-red-400 hover:underline"
                      >
                        作废
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Cash Flows & Corporate Actions */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-200">出入金与调账 ({cashFlows.length})</h3>
          <form onSubmit={handleRecordCashFlow} className="mb-3 grid grid-cols-2 gap-2 text-xs">
            <select value={cfType} onChange={(e) => setCfType(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white">
              <option value="DEPOSIT">DEPOSIT 入金</option>
              <option value="WITHDRAW">WITHDRAW 出金</option>
              <option value="ADJUSTMENT">ADJUSTMENT 调账</option>
            </select>
            <input value={cfAmount} onChange={(e) => setCfAmount(e.target.value)} placeholder="金额" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <input value={cfDate} onChange={(e) => setCfDate(e.target.value)} type="date" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <input value={cfNote} onChange={(e) => setCfNote(e.target.value)} placeholder="备注" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <button type="submit" className="col-span-2 rounded bg-slate-700 py-1.5 text-white hover:bg-slate-600">
              录入资金流水
            </button>
          </form>
          <div className="max-h-40 space-y-1 overflow-y-auto text-xs">
            {cashFlows.map((cf) => (
              <div key={cf.id} className={`flex justify-between ${cf.is_voided ? "text-slate-500 line-through" : "text-slate-300"}`}>
                <span>{cf.trade_date} {cf.flow_type}</span>
                <span className="font-mono">{cf.amount}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-200">分红送转 / 公司行为 ({corpActions.length})</h3>
          <form onSubmit={handleRecordCorpAction} className="mb-3 grid grid-cols-2 gap-2 text-xs">
            <input value={caTicker} onChange={(e) => setCaTicker(e.target.value)} placeholder="标的" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <select value={caType} onChange={(e) => setCaType(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white">
              <option value="CASH_DIVIDEND">CASH_DIVIDEND 分红</option>
              <option value="BONUS_SHARES">BONUS_SHARES 送股</option>
              <option value="SHARE_SPLIT">SHARE_SPLIT 拆股</option>
              <option value="MANUAL_ADJUST">MANUAL_ADJUST 调账</option>
            </select>
            <input value={caDate} onChange={(e) => setCaDate(e.target.value)} type="date" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <input value={caCash} onChange={(e) => setCaCash(e.target.value)} placeholder="现金分红" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <input value={caShares} onChange={(e) => setCaShares(e.target.value)} placeholder="股数变动" type="number" className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white" />
            <button type="submit" className="rounded bg-slate-700 py-1.5 text-white hover:bg-slate-600">
              录入公司行为
            </button>
          </form>
          <div className="max-h-40 space-y-1 overflow-y-auto text-xs">
            {corpActions.map((ca) => (
              <div key={ca.id} className={`flex justify-between ${ca.is_voided ? "text-slate-500 line-through" : "text-slate-300"}`}>
                <span>{ca.ex_date} {ca.ticker} {ca.action_type}</span>
                <span className="font-mono">现金 {ca.cash_amount} / 股数 {ca.share_delta}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
