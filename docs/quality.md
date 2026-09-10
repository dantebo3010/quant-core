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

## 已知的开放数值语义问题

以下几点是在加固跨版本 CI（numpy/pandas 最低声明版本矩阵）过程中发现的、**尚未裁决**的
数值语义模糊点。记录在此是为了不让它们无声无息地丢失，而不是把它们当作已经修好的问题：

- **`Series.pct_change()` 的隐式 `fill_method`**：`evaluation.performance.simple_returns`、
  `evaluation.benchmark`（内部）与 `backtest.vectorized.rebalance_backtest` 都调用不带
  `fill_method` 参数的 `.pct_change()`。pandas 在该参数上留有一个尚未走完的弃用周期——
  当前受支持的 pandas 版本范围内默认值仍是历史的 `fill_method="pad"`（缺失价格被前向填充后
  再计算收益率），但 pandas 官方已经多个版本发出关于该默认值即将改变的 `FutureWarning`，
  且 `pyproject.toml` 对 pandas 的版本上界（`<3`）正是为了不在这个默认值实际改变之前无声
  滑过去。也就是说：**只要调用方传入的价格面板存在缺失值，这三个函数今天的输出就依赖于
  “当前默认值尚未改变”这一事实，而不是一个 quant_core 自己显式选定的口径**——这与
  [API 设计](api-design.md)第 3 节“缺失值方法必须显式或有数学上清楚的默认值”的原则不符。
  修正方式（显式传入 `fill_method=None`，让缺失价格产生 NaN 收益而不是被填充）本身就是一次
  [数值语义变更](versioning.md)，需要独立评估对下游历史回测结论的影响、走主版本号，
  而不能顺带塞进一次 CI/依赖加固里——因此本次只做了两件事：把 pandas 版本上界锁在 `<3`
  以防止这个默认值在无人注意的情况下真的变掉，以及在这里把问题挂出来。
  处理办法留给下一个专门评估这三个函数数值口径的改动。
- 已排除的可能性：`indicators.ts_ops.bars_since`/`bars_since_count` 与
  `signals.holding.hold_signal` 内部原先使用的 `.fillna(False).astype(bool)` 触发了
  pandas 关于“对象类型数组隐式降级”的同一族 `FutureWarning`——但那三处已确认改为
  `.where(condition.notna(), False)` 后输出逐位相同（golden 锚点未变），属于纯粹的
  实现变更（patch），不在此已知问题之列。
- **`evaluation.significance.split_bootstrap_overfit_probability` 的 `probability`
  字段可能没有测量它名字承诺的东西**：这是在为 97 个 `oracle: none` 目录项补充独立
  oracle 的过程中发现的（见 `docs/migration/catalog.yaml` 该函数条目、
  `tests/differential/evaluation/test_resampling_significance_vs_manual.py`）。
  该字段的定义是"独立地对 IS 做一次 bootstrap 并与 IS 自身实际均值比较，同时独立地对
  OOS 做一次 bootstrap 并与 OOS 自身实际均值比较，两者同时成立才计一次"——因为两次比较
  各自都只跟"该样本自己的实际均值"比，从未把 IS 和 OOS 相互比较过，所以它在零假设下
  （IS 与 OOS 无真实差异）的期望值是两个约 50% 独立事件的乘积，约 0.25，而不是名字暗示
  的 0.5；更值得注意的是：即使人为构造一个 IS 均值 0.05、OOS 均值 -0.9（分布几乎完全不
  重叠）的极端退化场景，这个字段仍然停留在约 0.25 附近，跟零假设场景在统计上无法区分——
  也就是说它可能对"IS 相对 OOS 到底退化了多少"完全不敏感。同一返回字典里的
  `oos_value_drop`/`oos_value_decay` 确实正确反映了退化幅度，可能是目前更值得信赖的字段。
  这不是本次顺手修的问题：改变 `probability` 字段的定义本身就是一次数值语义变更，需要
  单独评估对下游历史结论的影响并走主版本号，比 `pct_change` 那条更复杂（后者只是显式化
  一个隐式默认值，这里是要重新设计统计量本身）。
