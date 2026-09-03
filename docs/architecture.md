# 总体架构

- 状态：Draft
- 范围：`quant-core`

## 1. 定位

`quant-core` 是可复用的量化工程与算法能力集合，不是完整投研业务平台。它提供金融计算原语、协议和运行内核，由外部业务系统组合成研究、准入、组合决策、paper 或 live 产品。

核心不拥有以下结论：

- 某个因子是否成为公司的正式因子；
- 某个策略是否批准上线；
- 某个账户应承担多少风险；
- 当前哪个配置是 production；
- 某项数据是否获得商业授权。

## 2. 设计方法

### 2.1 能力与政策分离

核心实现 mechanism，外部业务实现 policy。

| Mechanism | Policy |
|---|---|
| Walk-Forward 切分算法 | 至少需要几个 OOS 窗口 |
| 协方差估计和组合优化 | 哪些策略可参与、权重上限是多少 |
| 撮合、费用和持仓会计 | 使用哪家券商、何时下单 |
| PIT join 和数据质量检测 | 哪个数据源获准用于正式流程 |
| 风险暴露计算 | 超过什么阈值必须降仓 |

### 2.2 两条计算路径

核心同时支持两条路径：

```text
向量化路径：Dataset → FeatureFrame → SignalFrame → Research Evaluation
事件驱动路径：MarketEvent → Insight → Target → Order → Fill → Ledger
```

- 向量化路径用于大规模研究、因子计算和横截面评估。
- 事件驱动路径用于交易语义、路径依赖、撮合和账户会计。
- 两条路径共享类型、时间语义、费用模型和产物规范。
- 可以表达为两条路径的策略必须提供差分测试，解释允许存在的误差。

### 2.3 标准对象链

参考 LEAN 的模块链，但加入研究与可重放语义：

```text
DataSet / MarketEvent
        ↓
Feature / Forecast / Insight
        ↓
PortfolioTarget
        ↓
RiskAdjustedTarget
        ↓
OrderIntent → OrderEvent → FillEvent
        ↓
Position / Cash / Ledger / PnL
```

任何 API 不得用一个 `DataFrame` 或 `dict` 同时代表信号、目标、订单和持仓。

## 3. 领域依赖图

运行时依赖必须满足以下方向：

```text
                         ┌──────────────┐
                         │ quant-types  │
                         └──────┬───────┘
              ┌────────────────┼────────────────────┐
              ↓                ↓                    ↓
        quant-data      quant-artifacts       quant-runtime
              ↓                                      │
       quant-features                                 │
              ↓                                      │
      quant-evaluation                                │
                                                     │
quant-types → quant-portfolio                         │
quant-types → quant-execution                         │
quant-types → quant-accounting                        │
              └──────────────┬───────────────────────┘
                             ↓
                      quant-simulation

quant-testkit → 所有包（仅测试依赖，禁止被生产包反向依赖）
```

补充规则：

- `quant-data` 不依赖任何具体数据商。
- `quant-features` 不依赖回测、组合或执行。
- `quant-portfolio` 不依赖具体策略、准入状态或券商。
- `quant-execution` 产生订单和成交事件，不直接修改账本。
- `quant-accounting` 消费成交与公司行动，不决定下什么订单。
- `quant-simulation` 是组合层，只通过公共接口装配其他能力。
- 禁止循环依赖和跨包读取私有模块。

## 4. 外部框架对照

| 外部体系 | 借鉴内容 | quant-core 对应 |
|---|---|---|
| Qlib | Data、Feature、Model、Strategy、Backtest、Recorder | data、features、evaluation、simulation、artifacts |
| LEAN | Universe、Insight、PortfolioTarget、Risk、Execution | types、portfolio、execution、runtime |
| NautilusTrader | event-driven、ports/adapters、统一仿真与实盘内核 | runtime、simulation、execution、accounting |
| MLflow | Experiment、Run、Metric、Artifact、Lineage | artifacts；业务 Registry 在外部平台 |
| Arrow/Parquet | 列式、跨语言、带 schema 的数据边界 | data、artifacts |

本项目刻意不提供 Qlib 式完整业务 Workflow，也不包含 LEAN/Nautilus 式具体交易平台产品。它提供足以构建这些产品的底层能力。

## 5. API 形态

每个领域可提供三层接口：

1. 纯函数或不可变值对象：最稳定、最容易测试。
2. Protocol/ABC：供外部策略、数据源和执行适配器实现。
3. Service/Engine：组合领域内部能力，但不得读取业务配置。

不允许公共 API：

- 静默读取环境变量；
- 依赖当前工作目录；
- 隐式使用系统当前时间；
- 自动下载数据；
- 自动选择 `latest` 版本；
- 捕获异常后返回空 DataFrame；
- 根据列名猜测单位、币种或时间语义。

## 6. 扩展方式

扩展通过 ports and adapters 完成：

```text
quant-core 定义 MarketDataSource Protocol
外部包实现 AkshareDataSource / TushareDataSource

quant-core 定义 ExecutionClient Protocol
外部包实现 BrokerAClient / PaperClient

quant-core 定义 AlphaModel Protocol
外部业务包实现具体 StrategyVersion
```

数据商、券商、对象存储、数据库和具体策略均是外部插件，不进入核心包。

## 7. 发布单位

代码采用单一仓库、多 wheel 发布：

- 保证跨领域变更可以原子审查；
- 消费者只安装需要的包；
- 每个包独立遵循语义化版本；
- 公共契约变化必须带迁移说明；
- workspace 版本不等于所有包必须同步升级。

## 8. 成功标准

当以下条件成立时，架构才算成功：

- 一个新因子无需依赖完整回测或交易系统即可计算和评估；
- 一个组合优化器可以独立接受标准输入并产生标准目标；
- 同一策略组件能在 backtest、paper 和 live runtime 中运行；
- 每次运行可以在固定输入、代码和配置下重放；
- 外部业务系统能够替换数据源或执行通道而不修改算法；
- 删除某个业务策略不会影响核心包；
- 任何关键对象都能明确指出唯一生产者和上游血缘。

