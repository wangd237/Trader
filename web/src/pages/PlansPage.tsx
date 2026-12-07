import { useEffect, useState } from "react";
import { api, TradePlanView } from "../api/client";

export function PlansPage() {
  const [plans, setPlans] = useState<TradePlanView[]>([]);
  const [activeBuys, setActiveBuys] = useState<TradePlanView[]>([]);
  const [statusFilter, setStatusFilter] = useState("");
  const [swapSourceId, setSwapSourceId] = useState<string>("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const load = async () => {
    setError("");
    try {
      const [list, activeList] = await Promise.all([
        api.listPlans(statusFilter || undefined),
        api.listPlans("ACTIVE"),
      ]);
      setPlans(list);
      setActiveBuys(activeList.filter((p) => p.direction === "BUY"));
    } catch (e) {
      setError((e as { message?: string }).message ?? "加载交易计划失败");
    }
  };

  useEffect(() => {
    void load();
  }, [statusFilter]);

  const handleCancel = async (id: number) => {
    setError("");
    setNotice("");
    try {
      await api.cancelPlan(id, "用户手工取消");
      setNotice(`已取消计划 #${id}`);
      await load();
    } catch (e) {
      setError((e as { message?: string }).message ?? "取消失败");
    }
  };

  const handleSwap = async (targetId: number) => {
    const srcId = Number(swapSourceId || activeBuys[0]?.id || 0);
    if (!srcId) {
      setError("请先选择要被置换的 ACTIVE 买入计划");
      return;
    }
    setError("");
    setNotice("");
    try {
      const res = await api.swapPlans({ target_plan_id: targetId, source_plan_id: srcId });
      setNotice(`置换成功：计划 #${res.activated.id} (${res.activated.ticker}) 已激活，#${res.cancelled.id} 已取消`);
      await load();
    } catch (e) {
      setError((e as { message?: string }).message ?? "人工置换被风控拒绝");
    }
  };

  const statuses = ["", "ACTIVE", "BUDGET_BLOCKED", "EXECUTED", "PARTIALLY_EXECUTED", "SUPERSEDED", "CANCELLED", "EXPIRED"];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xl font-semibold text-white">账户级交易计划与人工置换</h2>
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400">状态筛选：</span>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
          >
            {statuses.map((s) => (
              <option key={s || "ALL"} value={s}>
                {s || "全部状态"}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="rounded bg-red-950/60 p-3 text-sm text-red-300">{error}</div>}
      {notice && <div className="rounded bg-emerald-950/60 p-3 text-sm text-emerald-300">{notice}</div>}

      {activeBuys.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-900 p-3 text-xs">
          <span className="text-slate-400">人工置换源计划（被取消的 ACTIVE 买入）：</span>
          <select
            value={swapSourceId || String(activeBuys[0].id)}
            onChange={(e) => setSwapSourceId(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
          >
            {activeBuys.map((p) => (
              <option key={p.id} value={p.id}>
                #{p.id} {p.ticker} ({p.suggested_shares} 股 / 预占 {p.reserved_cash})
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">#</th>
                <th>日期 / 有效期</th>
                <th>标的</th>
                <th>方向</th>
                <th>状态</th>
                <th>建议 / 已执行</th>
                <th>入场 / 止损 / TP1</th>
                <th>预占资金 / 阻断原因</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {plans.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-4 text-center text-slate-500">
                    暂无交易计划
                  </td>
                </tr>
              ) : (
                plans.map((p) => (
                  <tr key={p.id}>
                    <td className="py-2 font-mono">{p.id}</td>
                    <td className="font-mono text-slate-400">
                      {p.trade_date} → {p.valid_for_date}
                    </td>
                    <td className="font-mono font-semibold text-white">{p.ticker}</td>
                    <td>{p.direction}</td>
                    <td>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          p.status === "ACTIVE"
                            ? "bg-emerald-900 text-emerald-200"
                            : p.status === "BUDGET_BLOCKED"
                              ? "bg-amber-900 text-amber-200"
                              : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {p.status}
                      </span>
                    </td>
                    <td className="font-mono">
                      {p.suggested_shares} / {p.executed_shares}
                    </td>
                    <td className="font-mono">
                      {p.entry_ref ?? "-"} / {p.stop_loss ?? "-"} / {p.tp1 ?? "-"}
                    </td>
                    <td className="max-w-xs truncate text-slate-300">
                      {p.status === "BUDGET_BLOCKED" ? p.block_reason : p.reserved_cash}
                      {p.superseded_by_id ? ` (由 #${p.superseded_by_id} 取代)` : ""}
                    </td>
                    <td className="space-x-2">
                      {p.status === "ACTIVE" && (
                        <button
                          onClick={() => void handleCancel(p.id)}
                          className="text-red-400 hover:underline"
                        >
                          取消
                        </button>
                      )}
                      {p.status === "BUDGET_BLOCKED" && p.direction === "BUY" && activeBuys.length > 0 && (
                        <button
                          onClick={() => void handleSwap(p.id)}
                          className="text-indigo-400 hover:underline"
                        >
                          置换激活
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
    </div>
  );
}
