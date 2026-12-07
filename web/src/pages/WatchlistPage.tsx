import { useEffect, useState } from "react";
import { api, ScanRunView, WatchlistItem } from "../api/client";
import { normalizeTickerInput } from "../utils/ticker";

const todayIso = () => new Date().toISOString().slice(0, 10);

interface WatchlistPageProps {
  onSelectTicker?: (ticker: string) => void;
}

export function WatchlistPage({ onSelectTicker }: WatchlistPageProps) {
  const [items, setItems] = useState<WatchlistItem[]>([]);
  const [scans, setScans] = useState<ScanRunView[]>([]);
  const [groupFilter, setGroupFilter] = useState("");
  const [ticker, setTicker] = useState("");
  const [name, setName] = useState("");
  const [groupName, setGroupName] = useState("核心池");
  const [industry, setIndustry] = useState("");
  const [quickLookupTicker, setQuickLookupTicker] = useState("");
  const [scanDate, setScanDate] = useState(todayIso());
  const [useLlm, setUseLlm] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [editingTicker, setEditingTicker] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editGroup, setEditGroup] = useState("");
  const [editIndustry, setEditIndustry] = useState("");
  const [editNotes, setEditNotes] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const load = async () => {
    setError("");
    try {
      const [wl, sr] = await Promise.all([
        api.listWatchlist(groupFilter || undefined),
        api.listScans(),
      ]);
      setItems(wl);
      setScans(sr);
    } catch (e) {
      setError((e as { message?: string }).message ?? "加载自选池失败");
    }
  };

  useEffect(() => {
    void load();
  }, [groupFilter]);

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    try {
      const added = await api.addWatchlist({
        ticker,
        name,
        group_name: groupName,
        industry: industry || undefined,
      });
      setTicker("");
      setName("");
      setIndustry("");
      setNotice(added.name ? `已加入自选池：${added.ticker} ${added.name}` : `已加入自选池：${added.ticker}。名称查询未成功，可手动填写。`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "添加失败");
    }
  };

  const handleRemove = async (sym: string) => {
    setError("");
    try {
      await api.deleteWatchlist(sym);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "移除失败");
    }
  };

  const startEdit = (item: WatchlistItem) => {
    setEditingTicker(item.ticker);
    setEditName(item.name);
    setEditGroup(item.group_name);
    setEditIndustry(item.industry);
    setEditNotes(item.notes);
  };

  const handleSaveEdit = async (sym: string) => {
    setError("");
    try {
      await api.updateWatchlist(sym, {
        name: editName,
        group_name: editGroup,
        industry: editIndustry,
        notes: editNotes,
      });
      setEditingTicker(null);
      setNotice(`已更新 ${sym} 的自选池信息`);
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "更新失败");
    }
  };

  const handleRunScan = async () => {
    setScanning(true);
    setError("");
    setNotice("");
    try {
      const run = await api.runScan({ trade_date: scanDate, use_llm: useLlm });
      setNotice(
        `自选池盘后扫描 #${run.id} (${run.status}) 完成：成功 ${run.succeeded_symbols}/${run.total_symbols} 只自选标的，生成有效计划 ${String(run.summary?.active_plans ?? 0)} 条`
      );
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "扫描失败");
    } finally {
      setScanning(false);
    }
  };

  const handleQuickLookup = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = normalizeTickerInput(quickLookupTicker);
    if (!cleaned) return;
    onSelectTicker?.(cleaned);
  };

  const groups = Array.from(new Set(items.map((i) => i.group_name)));
  const latestScan = scans[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/10 pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-white/45">
            Watchlist Scan vs. Market Discovery
          </div>
          <h2 className="mt-1 fin-section-title">自选股票池与盘后扫描</h2>
          <p className="mt-1 fin-section-subtitle">
            本页仅对自选池内标的进行盘后风控扫描与计划生成，不包含全市场自动选股
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <input
            type="date"
            value={scanDate}
            onChange={(e) => setScanDate(e.target.value)}
            className="fin-input"
          />
          <label className="flex cursor-pointer items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1.5 text-white/75">
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
              className="accent-white"
            />
            启用公告 LLM 排雷
          </label>
          <button
            type="button"
            onClick={() => void handleRunScan()}
            disabled={scanning || items.length === 0}
            className="fin-btn-primary"
          >
            {scanning ? "扫描自选池中..." : `扫描当前自选池 (${items.length} 只)`}
          </button>
        </div>
      </div>

      {/* Clear Distinction: Watchlist Scan vs. Market Discovery */}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="fin-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-white">自选池盘后扫描（当前模式）</span>
            <span className="rounded-full border border-emerald-400/25 bg-emerald-400/10 px-2.5 py-0.5 text-[10px] text-emerald-300">
              范围：{items.length} 只自选标的
            </span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-white/60">
            逐一计算你维护的自选股信号、8 道硬风控门禁与账户级仓位预算，输出次日可执行交易计划并更新净值快照。
          </p>
          {latestScan && (
            <div className="mt-2.5 font-mono text-[11px] text-white/50">
              最近一次：#{latestScan.id} · 行情日 {latestScan.trade_date} ·{" "}
              {latestScan.finished_at ?? latestScan.started_at} ·{" "}
              {latestScan.use_llm ? "含 LLM 公告排雷" : "仅规则排雷"}
            </div>
          )}
        </div>

        <div className="fin-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-white">市场发现 / 池外标的即查</span>
            <span className="rounded-full border border-white/15 bg-white/[0.04] px-2.5 py-0.5 text-[10px] text-white/55">
              全市场选股暂未开放
            </span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-white/60">
            暂不支持全 A 股自动海选。如需评估池外股票，可直接输入代码进入「个股分析」即时诊断，确认关注后再加入自选池。
          </p>
          <form onSubmit={handleQuickLookup} className="mt-3 flex gap-2">
            <input
              value={quickLookupTicker}
              onChange={(e) => setQuickLookupTicker(e.target.value)}
              placeholder="输入池外代码如 000001.SZ"
              className="fin-input flex-1 font-mono"
            />
            <button type="submit" className="fin-btn-secondary whitespace-nowrap">
              即时分析
            </button>
          </form>
        </div>
      </div>

      {error && <div className="fin-alert-error">{error}</div>}
      {notice && <div className="fin-alert-success">{notice}</div>}

      <form
        onSubmit={handleAdd}
        className="fin-card grid grid-cols-2 gap-3 p-5 text-xs md:grid-cols-5"
      >
        <input
          value={ticker}
          onChange={(e) => setTicker(e.target.value)}
          placeholder="代码 如 603259 或 603259.SH"
          className="fin-input font-mono"
          required
        />
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="简称 (可选)"
          className="fin-input"
        />
        <input
          value={groupName}
          onChange={(e) => setGroupName(e.target.value)}
          placeholder="分组"
          className="fin-input"
        />
        <input
          value={industry}
          onChange={(e) => setIndustry(e.target.value)}
          placeholder="行业 (默认 UNKNOWN)"
          className="fin-input"
        />
        <button type="submit" className="fin-btn-secondary">
          加入自选池
        </button>
      </form>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-white/45">分组筛选：</span>
        <button
          type="button"
          onClick={() => setGroupFilter("")}
          className={`rounded-full px-3 py-1 transition ${
            groupFilter === ""
              ? "bg-white font-semibold text-black"
              : "border border-white/10 bg-white/[0.03] text-white/65 hover:text-white"
          }`}
        >
          全部
        </button>
        {groups.map((g) => (
          <button
            type="button"
            key={g}
            onClick={() => setGroupFilter(g)}
            className={`rounded-full px-3 py-1 transition ${
              groupFilter === g
                ? "bg-white font-semibold text-black"
                : "border border-white/10 bg-white/[0.03] text-white/65 hover:text-white"
            }`}
          >
            {g}
          </button>
        ))}
      </div>

      <div className="fin-card p-5">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-white/10">
              <tr>
                <th className="fin-th">代码</th>
                <th className="fin-th">名称</th>
                <th className="fin-th">板块</th>
                <th className="fin-th">分组</th>
                <th className="fin-th">行业</th>
                <th className="fin-th">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] text-white/80">
              {items.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-white/45">
                    当前自选池为空，请先在上方添加至少 1 只 A 股标的
                  </td>
                </tr>
              ) : (
                items.map((item) => {
                  const isEditing = editingTicker === item.ticker;
                  return (
                    <tr key={item.ticker} className="transition hover:bg-white/[0.025]">
                      <td className="py-3 font-mono font-semibold text-white">
                        <button
                          type="button"
                          onClick={() => onSelectTicker?.(item.ticker)}
                          className="hover:underline"
                        >
                          {item.ticker}
                        </button>
                      </td>
                      <td>
                        {isEditing ? (
                          <input
                            value={editName}
                            onChange={(e) => setEditName(e.target.value)}
                            className="fin-input w-24 py-1"
                          />
                        ) : (
                          item.name || "-"
                        )}
                      </td>
                      <td className="text-white/60">{item.board}</td>
                      <td>
                        {isEditing ? (
                          <input
                            value={editGroup}
                            onChange={(e) => setEditGroup(e.target.value)}
                            className="fin-input w-24 py-1"
                          />
                        ) : (
                          <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 text-[11px] text-white/75">
                            {item.group_name}
                          </span>
                        )}
                      </td>
                      <td>
                        {isEditing ? (
                          <input
                            value={editIndustry}
                            onChange={(e) => setEditIndustry(e.target.value)}
                            className="fin-input w-24 py-1"
                          />
                        ) : (
                          <span className="text-white/65">{item.industry}</span>
                        )}
                      </td>
                      <td className="space-x-3">
                        {isEditing ? (
                          <>
                            <button
                              type="button"
                              onClick={() => void handleSaveEdit(item.ticker)}
                              className="font-medium text-white hover:underline"
                            >
                              保存
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingTicker(null)}
                              className="text-white/50 hover:text-white"
                            >
                              取消
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={() => startEdit(item)}
                              className="text-white/75 hover:text-white hover:underline"
                            >
                              编辑
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleRemove(item.ticker)}
                              className="text-red-400/90 hover:text-red-300 hover:underline"
                            >
                              移除
                            </button>
                          </>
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

      <div className="fin-card p-5">
        <h3 className="mb-3 text-sm font-medium tracking-tight text-white">最近自选池盘后扫描记录</h3>
        <div className="divide-y divide-white/[0.06] text-xs text-white/75">
          {scans.length === 0 ? (
            <div className="py-4 text-center text-white/45">暂无扫描记录</div>
          ) : (
            scans.slice(0, 8).map((s) => (
              <div key={s.id} className="flex flex-wrap justify-between gap-2 py-2.5">
                <span className="font-mono text-white/90">
                  #{s.id} · 行情日 {s.trade_date} · {s.status} ·{" "}
                  <span className={s.use_llm ? "text-emerald-300" : "text-white/50"}>
                    {s.use_llm ? "LLM排雷" : "规则排雷"}
                  </span>
                </span>
                <span className="font-mono text-white/55">
                  自选标的 {s.succeeded_symbols}/{s.total_symbols} · 有效计划{" "}
                  {String(s.summary?.active_plans ?? 0)} · 额度拦截{" "}
                  {String(s.summary?.budget_blocked_plans ?? 0)} · 完成于{" "}
                  {s.finished_at ?? s.started_at}
                </span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
