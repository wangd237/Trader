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
  color = "#ffffff",
  height = 280,
}: EquityChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || points.length === 0) return;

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
    <div className="fin-card p-5">
      <div className="mb-4 flex items-center justify-between">
        <h3 className="text-sm font-medium tracking-tight text-white">{title}</h3>
        <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 font-mono text-[11px] text-white/55">
          {points.length} pts
        </span>
      </div>
      {points.length === 0 ? (
        <div className="flex h-48 items-center justify-center rounded-xl border border-dashed border-white/10 bg-black/50 px-4 text-center text-xs text-white/45">
          暂无净值快照，执行一次盘后扫描后将自动记录 TWR 净值曲线
        </div>
      ) : (
        <div ref={containerRef} className="w-full overflow-hidden rounded-xl border border-white/[0.06]" />
      )}
    </div>
  );
}
