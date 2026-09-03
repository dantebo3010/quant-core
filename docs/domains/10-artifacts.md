# Artifacts：`quant-artifacts`

- 状态：Draft
- 依赖：`quant-types`

## 1. 使命

`quant-artifacts` 提供 Experiment/Run、不可变产物、内容寻址、血缘、原子发布和 replay 验证的通用技术能力。

它类似 MLflow Tracking 的底层能力，但不实现业务 Strategy Registry、审批和 production alias。

## 2. 核心对象

```text
ExperimentRef
RunSpec
RunManifest
ArtifactRef
MetricRecord
ParameterRecord
LineageEdge
PublishReceipt
ReplayReceipt
```

### 2.1 Experiment 与 Run

- Experiment 是技术任务分组。
- Run 是一次固定输入、代码、参数和环境下的执行。
- Run 状态至少区分 CREATED/RUNNING/SUCCEEDED/FAILED/CANCELLED。
- FAILED run 的日志和部分产物可以保留，但不能冒充成功 release。

### 2.2 Artifact

Artifact 可以是：

- Parquet/Arrow 数据；
- JSON/YAML manifest；
- 模型权重；
- 图表和报告；
- event journal；
- solver receipt；
- checkpoint。

每个 ArtifactRef 记录 media type、schema、size、hash、producer 和 input refs。

## 3. 不可变 Run Bundle

建议结构：

```text
runs/<run_id>/
├── manifest.json
├── request/
│   ├── run_spec.json
│   └── resolved_spec.json
├── inputs/
│   └── refs.json
├── outputs/
├── metrics/
├── logs/
├── environment/
└── receipts/
```

发布过程：

```text
temporary build
→ validate schemas
→ hash every artifact
→ write manifest
→ fsync/commit as applicable
→ atomic publish
→ post-publish verify
```

目标 run ID 已存在时默认拒绝覆盖。

## 4. 内容哈希

- JSON 使用 canonical serialization。
- 表格先规范 schema、列顺序、key 排序和 null 表示。
- hash 不包含绝对路径和机器临时信息。
- 大文件支持 chunk/tree hash。
- hash 算法和 canonicalization version 写入 manifest。
- 语义等价 hash 与二进制文件 hash 分开记录。

## 5. 血缘

Lineage 是有向无环图：

```text
DatasetManifest
→ FeatureFrame
→ EvaluationResult
→ PortfolioTarget
→ SimulationResult
```

每条边描述：

```text
source_artifact_id
target_artifact_id
relation_type
transform_component
transform_version
```

不允许产物只引用人类可变路径而没有内容标识。

## 6. Replay

Replay 分两类：

- recompute replay：从固定输入重新执行并比较结果；
- event replay：使用已记录事件重建状态和输出。

ReplayReceipt 包含：

```text
input_integrity
environment_compatibility
recomputed_outputs
exact_matches
tolerance_matches
mismatches
final_status
```

数值容差匹配必须由产物 schema 指定，不能由 replay 临时决定。

## 7. Ports

```python
class ArtifactStore(Protocol): ...
class RunStore(Protocol): ...
class LineageStore(Protocol): ...
class LockManager(Protocol): ...
```

本地目录、对象存储、数据库和 MLflow adapter 位于外部集成包或可选 backend。

## 8. 明确不做

- 不维护哪个 StrategyVersion 被批准。
- 不提供 production/champion mutable alias。
- 不把日志文本作为唯一运行状态。
- 不允许成功 run 引用未固定的 `latest` 输入。
- 不在 artifact metadata 中保存凭据。
- 不强制所有消费者部署 MLflow。

## 9. 核心不变量

- manifest 引用的每个 artifact 均通过 hash 验证。
- 成功 bundle 原子可见。
- 已发布 bundle 不可覆盖修改。
- replay 先验证输入，再执行算法。
- lineage 不产生循环。
- 删除缓存不影响权威 artifact。
- 路径迁移不改变内容身份。

## 10. 测试策略

- canonical JSON 和 Parquet hash golden tests。
- 原子发布失败注入。
- 已存在 run 拒绝覆盖。
- bundle 文件缺失/篡改检测。
- 跨目录复制后身份一致。
- lineage cycle 检测。
- exact/tolerance/mismatch replay。
- 并发发布冲突。

## 11. 外部对照

- MLflow Tracking：Experiment、Run、参数、指标和 artifact。
- MLflow Model Registry：lineage/version 的概念参照，但业务注册表不进入核心。
- OpenLineage：标准化 lineage event 的潜在 adapter。
- FPE 现有不可变 bundle/replay：未来迁移候选和差分参照。

## 12. MVP

- RunSpec/Manifest；
- ArtifactRef；
- canonical JSON/Parquet hash；
- 本地原子 Run Bundle；
- lineage DAG；
- recompute replay receipt；
- 篡改、覆盖和并发测试。

