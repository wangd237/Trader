import horizonGlow from "../assets/horizon-glow.jpg";

interface HeroSectionProps {
  onPrimaryAction: () => void;
  onSecondaryAction: () => void;
}

export function HeroSection({ onPrimaryAction, onSecondaryAction }: HeroSectionProps) {
  return (
    <section className="relative flex min-h-[84vh] w-full flex-col items-center justify-center overflow-hidden bg-black px-6 pb-36 pt-24 text-center sm:pb-44 sm:pt-28">
      {/* Atmospheric Horizon Glow Backdrop */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 select-none overflow-hidden"
      >
        <img
          src={horizonGlow}
          alt=""
          className="h-full w-full object-cover object-bottom opacity-95"
        />
        {/* Seamless pitch-black top & edge blend */}
        <div
          className="absolute inset-0"
          style={{
            background:
              "linear-gradient(180deg, #000000 0%, rgba(0,0,0,0.72) 28%, rgba(0,0,0,0.08) 62%, rgba(0,0,0,0.0) 82%, #000000 100%)",
          }}
        />
        <div
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(ellipse 90% 55% at 50% 100%, rgba(255,255,255,0.08) 0%, rgba(0,0,0,0) 70%)",
          }}
        />
      </div>

      {/* Centered Symmetrical Foreground */}
      <div className="relative z-10 mx-auto flex max-w-3xl flex-col items-center">
        <div className="mb-8 inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.04] px-4 py-1.5 text-[11px] font-medium tracking-[0.14em] text-white/70 backdrop-blur-md">
          <span className="h-1.5 w-1.5 rounded-full bg-white shadow-[0_0_8px_rgba(255,255,255,0.9)]" />
          A-SHARE QUANTITATIVE ENGINE · V0.7
        </div>

        <h1 className="text-4xl font-semibold leading-[1.06] tracking-[-0.035em] text-white sm:text-6xl lg:text-[68px]">
          Private Trading
          <br />
          Decision Platform
        </h1>

        <p className="mt-7 max-w-xl text-sm leading-relaxed text-white/70 sm:text-base">
          面向 A 股中短线的确定性量化信号与风控系统。双轨复权计算、8 道硬风控门禁、
          单账户 Decimal 账本与实盘同源回测，在波动中建立清晰秩序。
        </p>

        <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
          <button
            type="button"
            onClick={onPrimaryAction}
            className="inline-flex items-center gap-2 rounded-full bg-white px-7 py-3.5 text-sm font-semibold tracking-tight text-black shadow-[0_0_40px_rgba(255,255,255,0.22)] transition-all duration-200 hover:bg-white/90 hover:shadow-[0_0_52px_rgba(255,255,255,0.32)] active:scale-[0.98]"
          >
            进入账户总览
            <svg
              className="h-4 w-4"
              viewBox="0 0 16 16"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <path
                d="M3.5 8H12.5M12.5 8L8.5 4M12.5 8L8.5 12"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>

          <button
            type="button"
            onClick={onSecondaryAction}
            className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.04] px-6 py-3.5 text-sm font-medium text-white backdrop-blur-md transition-all duration-200 hover:border-white/30 hover:bg-white/[0.1] active:scale-[0.98]"
          >
            个股量化分析
          </button>
        </div>

        {/* Minimalist Pillar Strip */}
        <div className="mt-16 grid grid-cols-3 gap-6 border-t border-white/10 pt-8 text-center sm:gap-12">
          <div>
            <div className="font-mono text-xs font-medium tracking-wider text-white">HFQ / RAW</div>
            <div className="mt-1 text-[11px] text-white/50">双轨复权零未来函数</div>
          </div>
          <div>
            <div className="font-mono text-xs font-medium tracking-wider text-white">8-GATE</div>
            <div className="mt-1 text-[11px] text-white/50">硬风控与公告排雷</div>
          </div>
          <div>
            <div className="font-mono text-xs font-medium tracking-wider text-white">T+1 LEDGER</div>
            <div className="mt-1 text-[11px] text-white/50">Decimal 实盘级账本</div>
          </div>
        </div>
      </div>
    </section>
  );
}
