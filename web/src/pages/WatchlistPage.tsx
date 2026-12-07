import { useEffect, useState } from "react";
import { api, ScanRunView, WatchlistItem } from "../api/client";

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
      await api.addWatchlist({
        ticker,
        name,
        group_name: groupName,
        industry: industry || undefined,
      });
      setTicker("");
      setName("");
      setIndustry("");
      setNotice("已加入自选池");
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
        `扫描 #${run.id} (${run.status}) 完成：成功 ${run.succeeded_symbols}/${run.total_symbols}，有效计划 ${String(run.summary?.active_plans ?? 0)}`
      );
      await load();
    } catch (err) {
      setError((err as { message?: string }).message ?? "扫描失败");
    } finally {
      setScanning(false);
    }
  };

  const groups = Array.from(new Set(items.map((i) => i.group_name)));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xl font-semibold text-white">自选股票池与盘后扫描</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="date"
            value={scanDate}
            onChange={(e) => setScanDate(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
          />
          <label className="flex items-center gap-1 text-slate-300">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
            启用公告 LLM 排雷
          </label>
          <button
            onClick={() => void handleRunScan()}
            disabled={scanning}
            className="rounded bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {scanning ? "扫描中..." : "一键触发盘后扫描"}
          </button>
        </div>
      </div>

      {error && <div className="rounded bg-red-950/60 p-3 text-sm text-red-300">{error}</div>}
      {notice && <div className="rounded bg-emerald-950/60 p-3 text-sm text-emerald-300">{notice}</div>}

      <form onSubmit={handleAdd} className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-900 p-4 text-xs md:grid-cols-5">
        <input value={ticker} onChange={(e) => setTicker(e.target.value)} placeholder="代码 如 600519.SH" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" required />
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="简称 (可选)" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
        <input value={groupName} onChange={(e) => setGroupName(e.target.value)} placeholder="分组" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
        <input value={industry} onChange={(e) => setIndustry(e.target.value)} placeholder="行业 (默认 UNKNOWN)" className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-white" />
        <button type="submit" className="rounded bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500">
          加入自选
        </button>
      </form>

      <div className="flex items-center gap-2 text-xs">
        <span className="text-slate-400">分组筛选：</span>
        <button
          onClick={() => setGroupFilter("")}
          className={`rounded px-2 py-1 ${groupFilter === "" ? "bg-slate-700 text-white" : "text-slate-400"}`}
        >
          全部
        </button>
        {groups.map((g) => (
          <button
            key={g}
            onClick={() => setGroupFilter(g)}
            className={`rounded px-2 py-1 ${groupFilter === g ? "bg-slate-700 text-white" : "text-slate-400"}`}
          >
            {g}
          </button>
        ))}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 text-slate-400">
            <tr>
              <th className="py-2">代码</th>
              <th>名称</th>
              <th>板块</th>
              <th>分组</th>
              <th>行业</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {items.map((item) => {
              const isEditing = editingTicker === item.ticker;
              return (
                <tr key={item.ticker}>
                  <td className="py-2 font-mono font-semibold text-white">
                    <button
                      onClick={() => onSelectTicker?.(item.ticker)}
                      className="hover:text-emerald-400 hover:underline"
                    >
                      {item.ticker}
                    </button>
                  </td>
                  <td>
                    {isEditing ? (
                      <input
                        value={editName}
                        onChange={(e) => setEditName(e.target.value)}
                        className="w-24 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-white"
                      />
                    ) : (
                      item.name || "-"
                    )}
                  </td>
                  <td>{item.board}</td>
                  <td>
                    {isEditing ? (
                      <input
                        value={editGroup}
                        onChange={(e) => setEditGroup(e.target.value)}
                        className="w-24 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-white"
                      />
                    ) : (
                      item.group_name
                    )}
                  </td>
                  <td>
                    {isEditing ? (
                      <input
                        value={editIndustry}
                        onChange={(e) => setEditIndustry(e.target.value)}
                        className="w-24 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-white"
                      />
                    ) : (
                      item.industry
                    )}
                  </td>
                  <td className="space-x-2">
                    {isEditing ? (
                      <>
                        <button
                          onClick={() => void handleSaveEdit(item.ticker)}
                          className="text-emerald-400 hover:underline"
                        >
                          保存
                        </button>
                        <button
                          onClick={() => setEditingTicker(null)}
                          className="text-slate-400 hover:underline"
                        >
                          取消
                        </button>
                      </>
                    ) : (
                      <>
                        <button
                          onClick={() => startEdit(item)}
                          className="text-sky-400 hover:underline"
                        >
                          编辑
                        </button>
                        <button
                          onClick={() => void handleRemove(item.ticker)}
                          className="text-red-400 hover:underline"
                        >
                          移除
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
        <h3 className="mb-2 text-sm font-semibold text-slate-200">最近盘后扫描记录</h3>
        <div className="space-y-1 text-xs text-slate-300">
          {scans.slice(0, 8).map((s) => (
            <div key={s.id} className="flex flex-wrap justify-between border-b border-slate-800/60 py-1">
              <span>
                #{s.id} · {s.trade_date} · {s.trigger_source} · {s.status}
              </span>
              <span className="font-mono text-slate-400">
                标的 {s.succeeded_symbols}/{s.total_symbols} · 有效计划 {String(s.summary?.active_plans ?? 0)} · 额度拦截 {String(s.summary?.budget_blocked_plans ?? 0)}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
