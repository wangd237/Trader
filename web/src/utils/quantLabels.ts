import { StockAnalysisResponse } from "../api/client";

export const ACTION_META: Record<
  string,
  { label: string; shortLabel: string; tone: "positive" | "negative" | "warning" | "neutral" }
> = {
  BUY: { label: "建议关注建仓", shortLabel: "建议建仓", tone: "positive" },
  HOLD: { label: "维持当前持仓", shortLabel: "继续持有", tone: "neutral" },
  REDUCE: { label: "建议分批减仓", shortLabel: "分批减仓", tone: "warning" },
  SELL: { label: "建议清仓退出", shortLabel: "清仓卖出", tone: "negative" },
  NO_TRADE: { label: "暂不交易（观望）", shortLabel: "暂不交易", tone: "negative" },
};

export const REGIME_LABEL: Record<string, string> = {
  BULL_TREND: "上升趋势",
  RANGE: "震荡整理",
  BEAR_TREND: "下降趋势",
};

export const SETUP_LABEL: Record<string, string> = {
  NONE: "无触发形态",
  PULLBACK: "趋势回踩",
  BREAKOUT: "突破启动",
  HOLDING_MGMT: "持仓管理",
};

export const EVENT_RISK_LABEL: Record<string, { label: string; tone: "positive" | "warning" | "negative" | "neutral" }> = {
  NONE: { label: "无明显公告风险", tone: "positive" },
  LOW: { label: "低风险", tone: "positive" },
  MEDIUM: { label: "中度关注", tone: "warning" },
  HIGH: { label: "高风险警示", tone: "warning" },
  VETO: { label: "重大利空否决", tone: "negative" },
  UNAVAILABLE: { label: "检查不可用（安全拦截）", tone: "negative" },
};

export const RISK_RULE_LABEL: Record<string, string> = {
  st_delist_check: "ST 与退市风险排查",
  listing_age_check: "上市天数门槛（次新过滤）",
  liquidity_check: "流动性门槛（20日均成交额）",
  limit_and_overheat_check: "涨跌停与短期乖离过热",
  market_regime_check: "大盘与个股趋势环境",
  stop_and_rr_check: "止损空间与盈亏比（R:R）",
  event_risk_check: "公告事件排雷门禁",
  position_sizing_check: "仓位预算与 100 股手数校验",
};

export const SEVERITY_LABEL: Record<string, string> = {
  PASS: "通过",
  INFO: "提示",
  WARN: "警示",
  WARNING: "警示",
  BLOCK: "阻断",
  VETO: "否决",
  ERROR: "异常",
};

export function getActionMeta(action: string) {
  return ACTION_META[action] ?? { label: action, shortLabel: action, tone: "neutral" as const };
}

export function getRegimeLabel(regime: string): string {
  return REGIME_LABEL[regime] ?? regime;
}

export function getSetupLabel(setup: string): string {
  return SETUP_LABEL[setup] ?? setup;
}

export function getEventRiskMeta(level: string) {
  return EVENT_RISK_LABEL[level] ?? { label: level, tone: "neutral" as const };
}

export function getRiskRuleLabel(rule: string): string {
  return RISK_RULE_LABEL[rule] ?? rule;
}

export function getSeverityLabel(severity: string): string {
  return SEVERITY_LABEL[severity.toUpperCase()] ?? severity;
}

export function getBlockReasonLabel(reason: string): string {
  if (reason.startsWith("market_regime_check:") && reason.includes("BEAR_TREND")) {
    return "沪深 300 处于下降趋势，策略暂停新开多仓";
  }
  if (reason.startsWith("position_sizing_check: insufficient_capital_for_one_lot")) {
    return "在当前资金、单票仓位上限和止损风险预算下，无法买入 100 股";
  }
  if (reason.startsWith("setup_check:")) {
    return "当日未触发策略规定的趋势回踩或放量突破买入形态";
  }
  return reason;
}

export function buildExecutableSummary(data: StockAnalysisResponse): string {
  const sig = data.latest_signal;
  const failedChecks = data.risk_checks.filter((c) => !c.passed);
  const company = data.company_name ? `${data.company_name}（${data.ticker}）` : data.ticker;

  if (sig.action === "NO_TRADE") {
    const primaryReason =
      (sig.blocking_reasons[0] ? getBlockReasonLabel(sig.blocking_reasons[0]) : null) ??
      (failedChecks[0] ? `${getRiskRuleLabel(failedChecks[0].rule)}未通过` : "未触发有效买入形态");
    return `截至 ${data.bar_date} 收盘，对 ${company} 的建议是【观望 / 不开仓】：${primaryReason}${
      failedChecks.length > 1 ? `（共 ${failedChecks.length} 项风控门禁未通过）` : ""
    }。下方参考价位仅作结构观察，不构成入场指令。`;
  }

  if (sig.action === "BUY") {
    const stop = sig.stop_loss ? `止损 ${sig.stop_loss.toFixed(2)}` : "";
    const rr = sig.rr_ratio ? `盈亏比 ${sig.rr_ratio.toFixed(2)}` : "";
    const parts = [stop, rr].filter(Boolean).join("，");
    return `截至 ${data.bar_date} 收盘，${company} 已通过 8 道硬风控门禁，触发【${getSetupLabel(sig.setup_type)}】买入信号${
      parts ? `（${parts}）` : ""
    }。请结合账户剩余预算与公告复核决定是否执行。`;
  }

  if (sig.action === "SELL" || sig.action === "REDUCE") {
    return `${company} 触发【${getActionMeta(sig.action).shortLabel}】风控信号，请优先核对 T+1 可卖股数并按计划处理持仓。`;
  }

  return `${company} 当前结论为【${getActionMeta(sig.action).shortLabel}】，个股处于${getRegimeLabel(
    sig.stock_regime
  )}、大盘处于${getRegimeLabel(sig.market_regime)}。`;
}
