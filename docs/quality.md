# 工程质量

质量要求服务于计算正确性，不建立审批、生命周期或发布治理系统。

## 每个公共组件至少具备

- 清楚的输入、输出、形状和单位说明；
- 正常样本和边界样本单元测试；
- NaN、空数组、常数序列和样本不足行为；
- 不修改输入的测试；
- 确定性测试；
- 必要时与独立实现进行差分验证。

## 推荐测试方式

| 类型 | 用途 |
|---|---|
| Example test | 手算小样本 |
| Property test | 守恒、单调、置换和缩放性质 |
| Differential test | 只在声明兼容目标后，与对应版本的 SciPy、statsmodels、CVXPY、TA-Lib 或旧实现比较 |
| Regression test | 固定 bug 样本，防止复发 |
| Benchmark | 大数组和长面板性能退化检测 |
| Golden | 冻结输入输出，锚定数值口径，见[版本与数值语义](versioning.md) |

## 重点不变量

- 收益计算不偷看未来数据。
- 索引或资产顺序重排后，对齐结果保持一致。
- 组合结果满足声明的约束容差。
- 费用为零时，净结果与毛结果一致。
- 无成交时，账户状态不变化。
- 成交后的现金、数量、费用和损益能够勾稽。
- 相同输入和 RNG 得到相同输出。

## 旧代码复用

旧项目只作为算法来源和差分 oracle。迁入单位应是一项函数或一个小组件，而不是目录或框架。

迁入前回答：

1. 属于哪一档（[ADR-0006](decisions/0006-admission-tiers.md)）？语义型才需要两个真实业务消费者；确定型只需独立预期结果。
2. 能否在没有旧项目配置和数据目录时调用？
3. 数学语义和时间语义是否清楚？
4. 是否有独立预期结果？
5. 新实现是否比直接使用成熟库更有价值？

任一答案不清楚，暂不迁入。

外部项目用于发现契约维度和提供可选 oracle，不计作 ADR-0004 所要求的本地真实消费者。
调研中已发现的实现差异见[领域实现调研](research/domain-implementation-survey.md)。

“真实消费者”是已经在独立业务代码中调用或拥有等价实现、并能提供测试样例的调用方。
notebook 示例、路线图条目和尚未落地的未来项目不计入。迁入规则及责任见
[ADR-0004](decisions/0004-consumer-driven-admission.md)。

## 已裁决的数值语义

以下是曾在跨版本 CI（numpy/pandas 最低声明版本矩阵）中发现、现已明确并测试锚定的数值语义：

- **缺失价格的 `pct_change()` 口径已固定**：`simple_returns`、benchmark 内部转换和
  `rebalance_backtest` 都显式使用 `fill_method=None`（回测价格面板本身还必须是有限值），
  因而不会再依赖 pandas 的隐式前向填充默认值。
- 已排除的可能性：`indicators.ts_ops.bars_since`/`bars_since_count` 与
  `signals.holding.hold_signal` 内部原先使用的 `.fillna(False).astype(bool)` 触发了
  pandas 关于“对象类型数组隐式降级”的同一族 `FutureWarning`——但那三处已确认改为
  `.where(condition.notna(), False)` 后输出逐位相同（golden 锚点未变），属于纯粹的
  实现变更（patch），不在此已知问题之列。
- **`evaluation.significance.split_bootstrap_overfit_probability`**：
  `probability` 现在定义为配对 bootstrap 中 `boot_is_mean >= boot_oos_mean` 的比例，
  无差异样本的基线约为 0.5，明显的 IS 优于 OOS 退化会趋近 1.0；它仍是单序列启发式，
  不能解释为论文定义的 CSCV PBO。
- **结算、分红与可成交性**：结算日超出已知日历尾部返回显式未知值（`None`），分红支持
  `withholding_rate` 且不记入交易 `realized_pnl`，非交易现金流通过
  `apply_cash_adjustment` 入账；`is_buyable`/`is_sellable` 的参数统一称为实际成交参考价
  `price`，`tradable_mask` 的规范 side 为 `buy`/`sell`（旧 `long`/`short` 仍兼容）。
