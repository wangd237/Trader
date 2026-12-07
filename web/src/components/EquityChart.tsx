import { useEffect, useRef } from "react";
import { createChart, ColorType, LineData, Time } from "lightweight-charts";

interface Point {
  time: string;
  value: number;
}

interface EquityChartProps {
  points: Point[];
  title?: string;
  color?: string;
  height?: number;
}

export function EquityChart({
  points,
  title = "TWR 净值曲线",
  color = "#10b981",
  height = 260,
}: EquityChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || points.length === 0) return;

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

    const series = chart.addLineSeries({
      color,
      lineWidth: 2,
    });
    const data: LineData<Time>[] = points.map((p) => ({
      time: p.time as Time,
      value: p.value,
    }));
    series.setData(data);
    chart.timeScale().fitContent();

    const onResize = () => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.remove();
    };
  }, [points, color, height]);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
        <span className="text-xs text-slate-400">{points.length} 个数据点</span>
      </div>
      {points.length === 0 ? (
        <div className="flex h-44 items-center justify-center text-sm text-slate-500">
          暂无净值快照，执行一次盘后扫描后将自动记录 TWR 净值曲线
        </div>
      ) : (
        <div ref={containerRef} className="w-full" />
      )}
    </div>
  );
}
