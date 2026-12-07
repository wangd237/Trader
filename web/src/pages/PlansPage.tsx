import { useEffect, useState } from "react";
import { api, TradePlanView } from "../api/client";

const PLAN_STATUS_LABEL: Record<string, string> = {
  ACTIVE: "有效待执行",
  BUDGET_BLOCKED: "额度受限拦截",
  EXECUTED: "已全部执行",
  PARTIALLY_EXECUTED: "部分执行",
  SUPERSEDED: "已被新计划取代",
  CANCELLED: "已取消",
  EXPIRED: "已过期",
};

const DIRECTION_LABEL: Record<string, string> = {
  BUY: "买入",
  SELL_PARTIAL: "减仓卖出",
  SELL_ALL: "清仓卖出",
};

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

  const statuses = [
    "",
    "ACTIVE",
    "BUDGET_BLOCKED",
    "EXECUTED",
    "PARTIALLY_EXECUTED",
    "SUPERSEDED",
    "CANCELLED",
    "EXPIRED",
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/10 pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
            Execution Queue &amp; Risk Swap
          </div>
          <h2 className="mt-1 fin-section-title">账户级交易计划与人工置换</h2>
          <p className="mt-1 fin-section-subtitle">
            盘后扫描通过 8 道硬风控门禁后自动生成计划；人工决定执行后，前往「持仓与成交」关联计划录单形成闭环
          </p>
        </div>
        <div className="flex items-center gap-2.5 text-xs">
          <span className="text-white/50">状态筛选：</span>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="fin-select"
          >
            {statuses.map((s) => (
              <option key={s || "ALL"} value={s}>
                {s ? `${PLAN_STATUS_LABEL[s] ?? s} (${s})` : "全部状态"}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="fin-alert-error">{error}</div>}
      {notice && <div className="fin-alert-success">{notice}</div>}

      {activeBuys.length > 0 && (
        <div className="fin-card flex flex-wrap items-center gap-3 p-4 text-xs">
          <span className="text-white/60">人工置换源计划（被取消的有效买入计划）：</span>
          <select
            value={swapSourceId || String(activeBuys[0].id)}
            onChange={(e) => setSwapSourceId(e.target.value)}
            className="fin-select"
          >
            {activeBuys.map((p) => (
              <option key={p.id} value={p.id}>
                #{p.id} {p.ticker} ({p.suggested_shares} 股 / 预占 {p.reserved_cash})
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="fin-card p-5">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-white/10">
              <tr>
                <th className="fin-th">#</th>
                <th className="fin-th">日期 / 有效期</th>
                <th className="fin-th">标的</th>
                <th className="fin-th">方向</th>
                <th className="fin-th">状态</th>
                <th className="fin-th">建议 / 已执行</th>
                <th className="fin-th">入场 / 止损 / TP1</th>
                <th className="fin-th">预占资金 / 阻断原因</th>
                <th className="fin-th">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] text-white/80">
              {plans.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-white/45">
                    暂无交易计划（自选池标的在盘后扫描中全部被风控拦截或尚未触发买卖信号时，此处为空）
                  </td>
                </tr>
              ) : (
                plans.map((p) => (
                  <tr key={p.id} className="transition hover:bg-white/[0.025]">
                    <td className="py-3 font-mono">{p.id}</td>
                    <td className="font-mono text-white/55">
                      {p.trade_date} → {p.valid_for_date}
                    </td>
                    <td className="font-mono font-semibold text-white">{p.ticker}</td>
                    <td>{DIRECTION_LABEL[p.direction] ?? p.direction}</td>
                    <td>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium ${
                          p.status === "ACTIVE"
                            ? "border border-emerald-400/30 bg-emerald-400/15 text-emerald-200"
                            : p.status === "BUDGET_BLOCKED"
                              ? "border border-amber-400/30 bg-amber-400/15 text-amber-200"
                              : "border border-white/10 bg-white/[0.05] text-white/55"
                        }`}
                      >
                        {PLAN_STATUS_LABEL[p.status] ?? p.status}
                      </span>
                    </td>
                    <td className="font-mono tabular-nums">
                      {p.suggested_shares} / {p.executed_shares}
                    </td>
                    <td className="font-mono tabular-nums">
                      {p.entry_ref ?? "-"} / {p.stop_loss ?? "-"} / {p.tp1 ?? "-"}
                    </td>
                    <td className="max-w-xs truncate text-white/70">
                      {p.status === "BUDGET_BLOCKED" ? p.block_reason : p.reserved_cash}
                      {p.superseded_by_id ? ` (由 #${p.superseded_by_id} 取代)` : ""}
                    </td>
                    <td className="space-x-3">
                      {p.status === "ACTIVE" && (
                        <button
                          type="button"
                          onClick={() => void handleCancel(p.id)}
                          className="text-red-400/90 hover:text-red-300 hover:underline"
                        >
                          取消
                        </button>
                      )}
                      {p.status === "BUDGET_BLOCKED" && p.direction === "BUY" && activeBuys.length > 0 && (
                        <button
                          type="button"
                          onClick={() => void handleSwap(p.id)}
                          className="font-medium text-white hover:underline"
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
