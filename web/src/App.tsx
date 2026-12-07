import { useState } from "react";
import horizonGlow from "./assets/horizon-glow.jpg";
import { HeroSection } from "./components/HeroSection";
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
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleNavigate = (target: PageKey) => {
    setPage(target);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const scrollToWorkspace = () => {
    const el = document.getElementById("workspace-dashboard");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  return (
    <div className="relative min-h-screen bg-black text-white">
      {/* Subtle Ambient Horizon Glow on Inner Workspace Pages */}
      {page !== "dashboard" && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-x-0 bottom-0 z-0 h-[44vh] select-none overflow-hidden opacity-35"
        >
          <img
            src={horizonGlow}
            alt=""
            className="h-full w-full object-cover object-bottom"
          />
          <div
            className="absolute inset-0"
            style={{
              background:
                "linear-gradient(180deg, #000000 0%, rgba(0,0,0,0.55) 45%, rgba(0,0,0,0.15) 100%)",
            }}
          />
        </div>
      )}

      {/* Translucent Minimalist Top Bar */}
      <header className="sticky top-0 z-50 border-b border-white/10 bg-black/70 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <button
            type="button"
            onClick={() => handleNavigate("dashboard")}
            className="group flex items-center gap-2.5 text-left"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-full border border-white/20 bg-white text-black transition-transform duration-200 group-hover:scale-105">
              <svg
                className="h-3.5 w-3.5"
                viewBox="0 0 16 16"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                aria-hidden="true"
              >
                <path
                  d="M2.5 11.5L6.2 7.8L8.8 10.4L13.5 4.5"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
            <div className="flex items-baseline gap-2">
              <span className="font-mono text-sm font-semibold tracking-[0.16em] text-white">
                TRADER
              </span>
              <span className="hidden text-[11px] text-white/45 lg:inline">
                QUANT TERMINAL
              </span>
            </div>
          </button>

          <nav className="flex flex-wrap items-center gap-1 rounded-full border border-white/10 bg-white/[0.03] p-1">
            {NAV_ITEMS.map((item) => {
              const active = page === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => handleNavigate(item.key)}
                  className={`rounded-full px-3.5 py-1.5 text-xs transition-all duration-150 ${
                    active
                      ? "bg-white font-semibold text-black shadow-sm"
                      : "font-medium text-white/65 hover:bg-white/[0.06] hover:text-white"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={() => handleNavigate("watchlist")}
            className="hidden rounded-full border border-white/15 bg-white/[0.04] px-3.5 py-1.5 text-xs font-medium text-white/85 transition hover:border-white/30 hover:bg-white/[0.1] hover:text-white md:inline-flex"
          >
            盘后扫描
          </button>
        </div>
      </header>

      {/* Full-bleed Hero on Dashboard */}
      {page === "dashboard" && (
        <HeroSection
          onPrimaryAction={scrollToWorkspace}
          onSecondaryAction={() => handleNavigate("analysis")}
        />
      )}

      {/* Main Workspace Container */}
      <main
        id="workspace-dashboard"
        className={`relative z-10 mx-auto max-w-7xl px-5 ${
          page === "dashboard" ? "pb-20 pt-10" : "py-10"
        }`}
      >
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
