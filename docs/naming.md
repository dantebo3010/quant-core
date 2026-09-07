# 模块命名与边界

## 结论

原来的八个名称混合了通用软件术语、数据基础设施术语和量化领域术语。当前先用下列名称组织
候选领域；名称不代表对应模块或 API 已经通过准入：

| 原名称 | 建议名称 | 判断 |
|---|---|---|
| `types` | 内部 `_typing`、`_results` | 不是领域能力，不应要求用户从这里开始理解库 |
| `data` | `timeseries` | core 只处理已在内存中的序列，不提供数据源、缓存或存储 |
| `features` | `indicators` + `factors` + `signals` | 三者语义和输入输出阶段不同，不能用 ML 通用词抹平 |
| `stats` | `evaluation` | 只做量化评价，不重复 SciPy/statsmodels 的通用统计 |
| `portfolio` | `risk` + `portfolio` | 风险估计可以脱离优化独立复用，组合模块消费风险结果 |
| `execution` | `execution` | 行业含义稳定，但只保留纯计算，不包含 OMS/Broker |
| `accounting` | `accounting` | 准确表达入账和 PnL 公式；`ledger` 容易暗示持久化日志 |
| `simulation` | `backtest` | 明确是历史量化回测，避免与蒙特卡洛、市场仿真混淆 |

当前候选领域是：

```text
timeseries
indicators
factors
signals
evaluation
risk
portfolio
execution
accounting
backtest
```

## Indicator、Factor、Feature、Signal

这四个词不能互换。

| 名称 | 核心问题 | 典型输出 | 示例 |
|---|---|---|---|
| Indicator | 市场序列现在呈现什么状态？ | 时间序列 | MA、RSI、ATR、MACD |
| Factor | 哪些资产具有某种收益/风险暴露或排序特征？ | 资产 × 时间的分数或暴露 | momentum、value、quality、size |
| Feature | 模型用哪些输入列？ | feature matrix 的列 | factor、indicator、行业编码、日历变量都可以是 feature |
| Signal | 要表达什么方向、进出场或目标强度？ | bool、方向值或连续强度 | RSI 上穿、top-k long、预测值映射 |

因此，“RSI”本身是 indicator；“每日把 RSI 做行业中性化后进行截面排名”可以定义为 factor；“排名前 10% 做多”才是 signal。Qlib 用 `feature` 表示 ML 输入列是合理的，但不代表所有量化库都应该把因子能力命名为 `features`。

## 与 `analysis_v2` 的关系

`analysis_v2` 已经存在较清楚的量化术语：

```text
indicators  技术指标和时间序列变换
factors     独立因子实现
signals     信号检测
evaluation  因子评价
backtesting 回测、组合和风险的应用级组合
data        数据源、路由和缓存
```

`quant-core` 应延续前四个概念，但把应用级 `backtesting` 进一步拆成可复用的 `risk / portfolio / execution / accounting / backtest`。`analysis_v2.data` 的数据源和缓存不能迁入 core；只有纯内存时间变换归入 `timeseries`。

## 开源项目对照

本表只比较术语，不据此推出职责相同。实际实现差异见
[领域实现调研](research/domain-implementation-survey.md)。

| 项目 | 可见模块/术语 | 对本项目的启示 |
|---|---|---|
| Qlib | `data`、`model`、`strategy`、`backtest`；ML 输入组名为 `feature` | `feature` 适合模型输入，平台级 `data` 不适合无 I/O core |
| Zipline | `pipeline.factors`、`finance.execution`、`finance.ledger` | `factors` 是标准量化术语；ledger 比本项目的纯 accounting 更有状态 |
| LEAN | `Indicators`；Framework 下有 `Alphas`、`Portfolio`、`Risk`、`Execution` | 风险、组合和执行应保持清楚边界 |
| NautilusTrader | `indicators`、`analysis`、`portfolio`、`risk`、`execution`、`backtest` | 这些领域名具有跨框架可比性 |
| vectorbt | `indicators`、`signals`、`portfolio`、`returns` | 指标、信号和组合是不同阶段 |
| PyPortfolioOpt | `expected_returns`、`risk_models`、`objective_functions`、`efficient_frontier` | 风险模型可独立于组合优化复用 |
| empyrical / Alphalens | `stats`、`performance` | 可借鉴函数，但本项目用 `evaluation` 限定业务范围 |

## 命名原则

- 名称首先描述数学语义，不描述项目组织形式；
- 一级模块应当能被量化开发者直接理解和比较；
- 不因共享 dataclass 建立一个 `types` 领域；
- 不因函数处理 DataFrame 就把它放进 `data`；
- 不把业务流程包装成 Engine、Manager、Service；
- 同一函数按其主要语义归属，复用通过 import 和组合完成，而不是复制。
