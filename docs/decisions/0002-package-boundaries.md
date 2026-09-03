# ADR-0002：领域包和依赖方向

- 状态：Proposed
- 日期：2026-09-03

## 决策

采用单一仓库、多独立发布包：

```text
quant-types
quant-data
quant-features
quant-evaluation
quant-portfolio
quant-execution
quant-accounting
quant-runtime
quant-simulation
quant-artifacts
quant-testkit
```

依赖方向以[总体架构](../architecture.md)为准，并通过静态 dependency test 强制执行。

## 关键边界

- execution 产生事件，accounting 消费事件；二者不能互相修改内部状态。
- simulation 负责装配，不重新实现领域算法。
- artifacts 管理技术运行和血缘，不实现业务 Registry。
- testkit 可以依赖全部生产包，生产包不能依赖 testkit。
- provider/broker/storage adapter 默认位于 core 之外。

## 为什么使用 monorepo

- 基础契约变更可与消费者原子审查；
- 容易建立跨包 contract 和差分测试；
- 当前团队规模不需要多仓库协调成本；
- 仍通过独立 wheel 和依赖检查保持逻辑边界。

如果未来某个包形成独立团队、发布节奏或安全边界，可以从 monorepo 拆出，但公共契约不因此改变。

## 禁止事项

- 通过相对文件路径访问另一个包的资源。
- 跨包 import `_internal` 或私有模块。
- 为避免设计契约而把所有代码放进 `common`/`utils`。
- 在 `quant-types` 中不断堆入有行为的高级服务。
- 以 optional import 绕过循环依赖。

