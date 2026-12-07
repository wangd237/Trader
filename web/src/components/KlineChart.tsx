import { useEffect, useRef } from "react";
import {
  CandlestickData,
  ColorType,
  createChart,
  LineData,
  LineStyle,
  Time,
} from "lightweight-charts";
import { CandlePoint } from "../api/client";

interface KlineChartProps {
  candles: CandlePoint[];
  stopLoss?: number | null;
  tp1?: number | null;
  tp2?: number | null;
  height?: number;
}

export function KlineChart({
  candles,
  stopLoss,
  tp1,
  tp2,
  height = 400,
}: KlineChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || candles.length === 0) return;

    const chart = createChart(el, {
      height,
      layout: {
        background: { type: ColorType.Solid, color: "#050507" },
        textColor: "rgba(255, 255, 255, 0.58)",
        fontFamily: '"JetBrains Mono", ui-monospace, monospace',
      },
      grid: {
        vertLines: { color: "rgba(255, 255, 255, 0.05)" },
        horzLines: { color: "rgba(255, 255, 255, 0.05)" },
      },
      rightPriceScale: { borderColor: "rgba(255, 255, 255, 0.1)" },
      timeScale: { borderColor: "rgba(255, 255, 255, 0.1)" },
      crosshair: {
        vertLine: { color: "rgba(255, 255, 255, 0.25)", labelBackgroundColor: "#18181b" },
        horzLine: { color: "rgba(255, 255, 255, 0.25)", labelBackgroundColor: "#18181b" },
      },
    });

    // A-share convention: red up, green down
    const candleSeries = chart.addCandlestickSeries({
      upColor: "#ef4444",
      downColor: "#22c55e",
      borderUpColor: "#ef4444",
      borderDownColor: "#22c55e",
      wickUpColor: "#ef4444",
      wickDownColor: "#22c55e",
    });

    const candleData: CandlestickData<Time>[] = candles.map((c) => ({
      time: c.time as Time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));
    candleSeries.setData(candleData);

    const addMaLine = (key: "ma10" | "ma20" | "ma60", color: string) => {
      const pts: LineData<Time>[] = candles
        .filter((c) => c[key] !== null)
        .map((c) => ({ time: c.time as Time, value: c[key] as number }));
      if (pts.length === 0) return;
      const line = chart.addLineSeries({ color, lineWidth: 1, priceLineVisible: false });
      line.setData(pts);
    };

    addMaLine("ma10", "#f59e0b");
    addMaLine("ma20", "#38bdf8");
    addMaLine("ma60", "#c084fc");

    const addLevel = (price: number | null | undefined, title: string, color: string) => {
      if (price === null || price === undefined || !Number.isFinite(price)) return;
      candleSeries.createPriceLine({
        price,
        color,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title,
      });
    };

    addLevel(stopLoss, "止损", "#ef4444");
    addLevel(tp1, "TP1", "#10b981");
    addLevel(tp2, "TP2", "#34d399");

    chart.timeScale().fitContent();

    const onResize = () => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.remove();
    };
  }, [candles, stopLoss, tp1, tp2, height]);

  return (
    <div className="fin-card p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium tracking-tight text-white">
          日线 K 线（不复权成交价 + 复权映射均线）
        </span>
        <div className="flex items-center gap-4 font-mono text-[11px]">
          <span className="flex items-center gap-1.5 text-amber-300">
            <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
            MA10
          </span>
          <span className="flex items-center gap-1.5 text-sky-300">
            <span className="h-1.5 w-1.5 rounded-full bg-sky-400" />
            MA20
          </span>
          <span className="flex items-center gap-1.5 text-purple-300">
            <span className="h-1.5 w-1.5 rounded-full bg-purple-400" />
            MA60
          </span>
        </div>
      </div>
      {candles.length === 0 ? (
        <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-white/10 bg-black/50 text-xs text-white/45">
          暂无 K 线数据
        </div>
      ) : (
        <div ref={containerRef} className="w-full overflow-hidden rounded-xl border border-white/[0.06]" />
      )}
    </div>
  );
}
