import { useState } from "react";
import { BacktestPage } from "./pages/BacktestPage";
import { DashboardPage } from "./pages/DashboardPage";
import { PlansPage } from "./pages/PlansPage";
import { PositionsPage } from "./pages/PositionsPage";
import { StockAnalysisPage } from "./pages/StockAnalysisPage";
import { WatchlistPage } from "./pages/WatchlistPage";

type PageKey = "dashboard" | "watchlist" | "analysis" | "positions" | "plans" | "backtest";

const NAV_ITEMS: { key: PageKey; label: string }[] = [
  { key: "dashboard", label: "账户总览" },
  { key: "watchlist", label: "自选股票池" },
  { key: "analysis", label: "个股分析" },
  { key: "positions", label: "持仓与成交" },
  { key: "plans", label: "交易计划" },
  { key: "backtest", label: "单股回测" },
];

export default function App() {
  const [page, setPage] = useState<PageKey>("dashboard");
  const [selectedTicker, setSelectedTicker] = useState<string>("600519.SH");

  const handleSelectTicker = (ticker: string) => {
    setSelectedTicker(ticker);
    setPage("analysis");
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <span className="rounded bg-emerald-600 px-2 py-0.5 font-mono text-xs font-bold text-white">
              TRADER
            </span>
            <span className="text-sm font-semibold text-white">A 股个人量化辅助交易平台</span>
          </div>
          <nav className="flex flex-wrap gap-1">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.key}
                onClick={() => setPage(item.key)}
                className={`rounded px-3 py-1.5 text-xs font-medium transition ${
                  page === item.key
                    ? "bg-emerald-600 text-white"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6">
        {page === "dashboard" && <DashboardPage />}
        {page === "watchlist" && <WatchlistPage onSelectTicker={handleSelectTicker} />}
        {page === "analysis" && <StockAnalysisPage initialTicker={selectedTicker} />}
        {page === "positions" && <PositionsPage />}
        {page === "plans" && <PlansPage />}
        {page === "backtest" && <BacktestPage />}
      </main>
    </div>
  );
}
