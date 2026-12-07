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
  entryRef?: number | null;
  stopLoss?: number | null;
  tp1?: number | null;
  tp2?: number | null;
  height?: number;
}

export function KlineChart({
  candles,
  entryRef,
  stopLoss,
  tp1,
  tp2,
  height = 380,
}: KlineChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || candles.length === 0) return;

    const chart = createChart(el, {
      height,
      layout: {
        background: { type: ColorType.Solid, color: "#0f172a" },
        textColor: "#cbd5e1",
      },
      grid: {
        vertLines: { color: "#1e293b" },
        horzLines: { color: "#1e293b" },
      },
      rightPriceScale: { borderColor: "#334155" },
      timeScale: { borderColor: "#334155" },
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
    addMaLine("ma60", "#a855f7");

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

    addLevel(entryRef, "入场参考", "#38bdf8");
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
  }, [candles, entryRef, stopLoss, tp1, tp2, height]);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span className="font-semibold text-slate-200">日线 K 线（不复权成交价 + 复权映射均线）</span>
        <div className="flex gap-3">
          <span className="text-amber-400">MA10</span>
          <span className="text-sky-400">MA20</span>
          <span className="text-purple-400">MA60</span>
        </div>
      </div>
      {candles.length === 0 ? (
        <div className="flex h-64 items-center justify-center text-sm text-slate-500">暂无 K 线数据</div>
      ) : (
        <div ref={containerRef} className="w-full" />
      )}
    </div>
  );
}
