# Trader — A 股中短线实战交易信号与硬风控系统

**Trader** 专注于 A 股中短线（3~20 交易日、Long-only）实战交易信号生成、确定性硬风控定仓与逐日 Bar 级实战回测。

核心原则：**量化算信号、代码硬风控、LLM 只做非结构化公告排雷与催化**。

## 核心架构

```text
MarketData (双轨 raw/hfq OHLCV + 对应大盘基准指数 + 实盘 ST 校验)
      │
      ├─────────────────────────┐
      ▼                         ▼
QuantSignal (纯 Pandas)   EventCatalyst (巨潮关键词 + 可选单次 LLM, Fail-Closed)
      │                         │
      └────────────┬────────────┘
                   ▼
RiskGate (8 道硬风控闸门 + ATR 波动率 100 股定仓 + 持仓状态机 -> TradeSignal)
```

- **双轨 A 股数据与精准规则**：指标在后复权 `hfq` 计算（无未来函数），挂单/成交额/涨跌停（`Decimal` `ROUND_HALF_UP` 至 0.01 元，含 2020-08-24 创业板 20%、科创板 20%、北交所 30%、主板 ST 5%）与 100 股定仓一律在 `raw` 不复权价格执行。
- **确定性量化与硬风控 (`tradingagents/quant/`)**：零 LangGraph 依赖，支持 `use_llm=False` 纯量化秒级运行，研究与回测 100% 复用 `PositionState`。
- **逐日 Bar 级实战回测 (`tradingagents/backtest.py`)**：完整模拟 T+1 锁仓、一字涨停拒买、一字跌停锁仓顺延、跳空止损、同日双触先止损、100 股 vs >=200 股分批止盈与真实费率（万 2.5 佣金最低 5 元 + 卖出 0.05% 印花税 + 双向 0.001% 过户费 + 0.1% 滑点）。

## 快速开始

### 安装

```powershell
conda create -n trader python=3.11 -y
conda activate trader
python -m pip install -e ".[ashare]"
Copy-Item .env.example .env
```

### 单日交易信号分析

纯量化模式（默认 `--no-llm`，无需 API Key）：

```powershell
trader --ticker 600519.SH --date 2026-09-30 --no-llm --capital 500000 --save --show
```

启用单次公告 LLM 排雷与催化（需在 `.env` 配置 `LLM_API_KEY`/`LLM_MODEL`/`LLM_BASE_URL`）：

```powershell
trader --ticker 600519.SH --date 2026-09-30 --llm --capital 500000 --save --show
```

传入现有持仓上下文（`HOLD` 移动止损上移 / `SELL` 触发平仓）：

```powershell
trader --ticker 600519.SH --date 2026-09-30 --no-llm --portfolio portfolio.json --show
```

### 逐日 Bar 级实战回测

```powershell
trader backtest 600519.SH --start 2025-10-01 --end 2026-09-30 --capital 500000 --no-llm --save
```

### 编程接口

```python
from tradingagents.backtest import run_backtest
from tradingagents.graph.trading_graph import TradingAgentsGraph

graph = TradingAgentsGraph(use_llm=False)
final_state, signal = graph.propagate("600519.SH", "2026-09-30", capital=500_000.0)
print(signal.model_dump_json(indent=2))

report = run_backtest("600519.SH", "2025-10-01", "2026-09-30", initial_capital=500_000.0)
print(report.total_return, report.max_drawdown, report.total_trades)
```

## 目录结构

```text
Trader/
├── cli/                      # Typer CLI 入口（信号分析与实战回测）
├── tradingagents/
│   ├── quant/                # 纯 Python 量化核心（models, ashare_rules, indicators, signal_engine, event_filter, risk_gate）
│   ├── dataflows/            # A 股双轨行情、大盘指数、巨潮公告与本地缓存
│   ├── graph/                # 4 节点 LangGraph 编排壳
│   ├── llm_clients/          # 多提供商 LLM 客户端
│   ├── backtest.py           # 逐日 Bar 级实战回测引擎
│   ├── reporting.py          # TradeSignal & BacktestReport Markdown/JSON 报告
│   └── report_html.py        # CSP 安全单文件 HTML 报告渲染
├── tests/                    # 单元测试与端到端测试
└── pyproject.toml
```
