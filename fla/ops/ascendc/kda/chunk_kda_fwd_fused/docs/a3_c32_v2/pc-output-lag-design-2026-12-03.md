# P/C 输出延后一代的依赖审查

基线是 `a16c8d70` H4 定长 quartet，候选仅内部 opt-in，保持公开接口、
单 kernel/launch、C64/CP 和其余六项原路由。目标 shape 为
B1/K=V128、H4×T16K/128K；完成这两项短实验后按收益决定是否扩八项。

| 实际数据/阶段 | 下一 state 所需 | 输出所需 | 当前最后消费者 |
| --- | --- | --- | --- |
| S0 因子、metadata；S1 Score；S2 M/A | M 与 S4 的 Ccorr 在 S5 汇合 | A 也供 S8b | S5 读 M、S8b 读 A |
| S3 `Kplus @ oldState -> D` | D 供 S4 | 否 | S4 两 AIV 的 GM 读 |
| S4 `BF16(beta*(V-D)) -> Ccorr` | S5 | 间接经 Y | S5 L1 读 |
| S5 `BF16(M @ Ccorr) -> Y` | S6 | S8b | S6、S8b 分别读同一 L1 Y |
| S6 `Kres^T @ Y -> Delta`；S7 `gamma*oldState+Delta` | 是，S7 两 AIV 完整写回后下一 S3 才读 state | 否 | S7 更新及下一 S3 |
| S8a `Qplus @ oldState -> E` | 否 | S8b | S8b 的 MMAD 读 E L0C |
| S8b `E + A @ Y -> output` | 否 | 是 | 输出 Fixpipe 完成 |

当前每轮是 S3→S8a→等待 M/A+Ccorr→S5→S6→S8b→发布 Delta→等新 state。
可行的延后一代顺序为：首块 S3/S8a/S5/S6→发布 Delta；稳态块 j
先 S3/S8a(j)，再 S8b(j-1)，然后等 M/A+Ccorr(j)、S5/S6(j)、发布
Delta(j)、等 state(j)；末块在 S6 后补 S8b(j) 并排空 S7。这样
E(j-1) 始终读旧 state 的投影，绝不拿新 state 重算。

H4 quartet 的 E L0C 是相隔 16 KiB 的双 bank；A L1 各 2 KiB，
Y L1 各 4 KiB，前一代输出在下一代 S5 覆写同一 bank 之前完成。
S3/S8a(j) 用当前 L0A/B，S8b(j-1) 后重载前代 A/Y 到相同 L0A/B，
不会覆盖 E(j) 的独立 L0C bank。下一因子预取必须在 S8b(j-1)
后进行；四槽 GM record 的 FREE 与 state ready 原协议不变。
V128 非 quartet 的 Ccorr/Y L1 当前仅以 4 KiB 交错，不能直接用于
跨代保留 8 KiB Y；本候选不进入那六项。
第一次编译时 `lagOutput` 为循环内运行时布尔值，虽六项未进入延后输出，
其完整耗时出现约 0.5–3% 波动/退化。第二版改为
`RunProducerConsumer<FastConsumer,LagOutput>` 的编译期实例，只有
H4 定长 quartet 的专用实例执行延后输出；其余六项循环体在编译时
消除该分支。第二版必须重新核对产物、八项精度和完整耗时。

同版有效阶段诊断的 S8b 为约 15.95 tick、consumer 整轮约
227.6 tick，故即使把全部输出时长藏进 S4/M-A 等待，理想局部
上界也仅约 7%。H4T16 当前完整 2230 us，C64 约 2435 us，
1.8× 目标需 ≤1353 us，单靠本候选不可能达标。只做 H4 两项
短实验辨别是否有稳定净收益；若无则不再扩八项，转向 state 与
M/A+Ccorr 汇合的实质工作量。与 A5 的 `RunPipelineStages` 对照仅为
跨 chunk 调度方式，不把其 arch35 API 或性能数字外推到 DAV2201。
