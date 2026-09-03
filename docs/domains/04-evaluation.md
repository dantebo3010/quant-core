# Evaluation：`quant-evaluation`

- 状态：Draft
- 依赖：`quant-types`、`quant-data`、`quant-features`

## 1. 使命

`quant-evaluation` 提供因子、预测、信号、模型和组合结果的统计评估能力，重点防止前视、数据重叠、多重试验和不稳健结论。

它输出证据和统计事实，不做 Promote/Reject 等业务决策。

## 2. 核心对象

```text
LabelDefinition        forward return 或其他目标定义
EvaluationSpec         样本、切分、指标和估计方法
SampleSplit            train/validation/test 的时间范围
MetricRecord           metric + estimate + uncertainty + sample count
EvaluationResult       完整评估结果和诊断
AttributionResult      收益/风险/交易归因
RobustnessReport       稳定性与敏感性证据
```

`EvaluationResult` 必须引用 FeatureFrame、Label、Universe、成本假设和代码版本。

## 3. 标签与收益

支持：

- close-to-close、open-to-open、close-to-open 等明确价格路径；
- simple/log return；
- total return；
- benchmark/industry/market-neutral excess return；
- forward horizon 与 execution lag；
- overlapping label 标记。

标签计算不允许用模糊的 `shift(-n)` 作为完整语义，必须通过 `LabelDefinition` 记录起止时点和可交易假设。

## 4. 样本切分

- chronological holdout；
- rolling/expanding Walk-Forward；
- purged cross-validation；
- embargo；
- regime/market-cap/industry 条件切片；
- frozen OOS holdout。

所有切分返回显式 index，并验证 train 与 test 的标签窗口没有泄漏。

## 5. 评估能力

### 5.1 因子与预测

- Pearson/Spearman IC；
- ICIR、t-stat、HAC/Newey-West 可选估计；
- quantile/group return；
- monotonicity；
- turnover、decay、coverage；
- calibration 和 rank stability；
- conditional IC。

### 5.2 组合与交易结果

- return、volatility、Sharpe/Sortino、drawdown；
- benchmark excess 和 information ratio；
- turnover、capacity proxies、cost sensitivity；
- exposure、factor/sector attribution；
- contribution by signal/strategy/instrument；
- tail risk 和 scenario statistics。

### 5.3 稳健性

- bootstrap/block bootstrap；
- subperiod stability；
- parameter sensitivity；
- universe sensitivity；
- multiple testing correction；
- deflated Sharpe 或同类选择偏差诊断；
- placebo/permutation tests。

## 6. 公共 API 草案

```python
result = evaluate_signal(
    signal=signal_ref,
    labels=LabelDefinition(...),
    split=WalkForwardSpec(...),
    metrics=[RankIC(), QuantileReturn(), Turnover()],
    estimator=HACEstimator(...),
)
```

指标函数不得自行下载 benchmark、猜测年化频率或读取业务阈值。

## 7. 明确不做

- 不搜索最优参数。
- 不维护候选排行榜或正式因子池。
- 不批准策略上线。
- 不根据结果自动修改信号。
- 不隐藏失败试验。
- 不将回测曲线当成实盘损益。

## 8. 核心不变量

- 所有指标带有效样本数和缺失处理说明。
- OOS 指标与 IS 指标在对象层面可区分。
- 年化结果记录 frequency/calendar。
- 重叠 forward return 使用相应误差估计或警告。
- 切分边界考虑 lookback、label horizon 和 execution lag。
- 成本前后结果分开，不用单一“收益”字段混淆。
- 评估结果不得因输入原始行顺序改变。

## 9. 失败与警告

```text
InsufficientSample
TemporalLeakage
OverlappingLabelWarning
DegenerateFeature
SingularDesign
UnstableEstimate
MultipleTestingRisk
UnsupportedAnnualization
```

警告必须进入结构化结果，不能只写日志。

## 10. 测试策略

- 已知收益序列的手算指标。
- shift 边界和标签起止时间测试。
- purging/embargo 不重叠性质测试。
- 常量因子、反向因子和随机因子检验。
- bootstrap 固定 seed replay。
- HAC 与独立统计库差分测试。
- 几何收益和最大回撤恒等式测试。
- 注入未来信息后必须被检测的负向测试。

## 11. 外部对照

- Qlib Recorder/analysis：记录研究结果和组合分析。
- MLflow Tracking：Run、参数、指标和产物的组织方式。
- 学术时间序列交叉验证：purging、embargo 和重叠标签处理。

## 12. MVP

- 明确的 forward return label；
- chronological 和 Walk-Forward split；
- IC、分组收益、turnover；
- Sharpe、drawdown、excess return；
- HAC t-stat；
- EvaluationResult + artifact 输出；
- 前视和重叠标签测试。

