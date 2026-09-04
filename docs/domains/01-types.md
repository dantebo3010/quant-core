# Types：`quant_core.types`

## 目标

提供跨模块复用的轻量类型，不建立复杂金融领域模型。

## 包含

- 常用 type aliases；
- 少量枚举；
- frozen 配置 dataclass；
- 多返回值结果 dataclass；
- 公共异常。

示例：

```python
@dataclass(frozen=True)
class OptimizationResult:
    weights: pd.Series
    objective_value: float
    success: bool
    residuals: Mapping[str, float]
    message: str = ""
```

## 不包含

- AccountId、RunId、ArtifactId 等平台标识体系；
- StrategyVersion、AdmissionDecision 等业务对象；
- 自定义 Price/Money 类替代全部 float/Decimal；
- EventBus 消息 envelope；
- Registry 和序列化框架。

## 设计取舍

优先使用 Python、NumPy 和 pandas 已有类型。只有以下情况才增加新类型：

1. 返回值超过两个且字段容易混淆；
2. 需要冻结一组算法参数；
3. 需要跨模块统一异常；
4. 类型能明显阻止轴、单位或状态混淆。

不因为“看起来更领域化”包装每个 scalar。

## 初始内容

```text
ArrayLike
SeriesLike
AxisLabels
NanPolicy
AlignmentError
InsufficientDataError
NumericalError
InfeasibleError
OptimizationResult
SimulationResult
```

## 测试重点

- frozen 对象不可修改；
- 结果对象不共享可变默认值；
- 异常包含可定位的 shape/index 信息；
- typing 与运行时对象一致。

## 边界

如果一个类型只被某个模块使用，就留在该模块，不提升到 `types`。`types` 不能变成新的 `common` 垃圾箱。

