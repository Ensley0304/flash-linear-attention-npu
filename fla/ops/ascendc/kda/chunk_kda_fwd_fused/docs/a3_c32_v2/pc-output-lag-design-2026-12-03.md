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

## A3 实测与路由结论

隔离源码 `bfe3f1e2` 首版使用运行时分支；`0ddbdd34` 将延后输出
拆为 `RunProducerConsumer<true,true>` 编译期实例。第二版对象由全新
私有 build 目录生成；旧 build 的 CMake src-copy 标记不会因源文件
更新自动重编，旧对象 SHA256 `26452764...` 已作废，真实第二版
`ChunkKdaFwdFused_0540...o` SHA256 为
`4d0768dad981ad20140d7af71a4f8d870b002341464767a586fb703683545c22`，
host lib 为 `bbf226a52046993d14d79bbefe0f3a9854840d5b533b8d63e76fd72e75e4b44f`。
两者均已覆盖私有 venv 的顶层 OPP 和活动 wheel layer。固定 a16
Release 对象 `b5b200df...`，C64 三算子也来自同一 a16 源 Release。
设备为 Ascend910_9362/CANN 9.3.0.P009，物理 Phy-ID 0。

同输入 seed 20261201 八项与固定 a16 逐位相同、非有限值 0；
八项直接 Python FP64 normalized RMSE：定长 H4T16/H4T128/H8T16/H8T128
为 `0.0041359/0.0042283/0.0042090/0.0041404`，三段变长同序为
`0.0041355/0.0042282/0.0042085/0.0041404`，维持原数值阈值。
原始结果在远端 `fp64-specialized-eight.json` 及本地摘要目录。
完整 `msprof --task-time=l0`，预热 2、
采样 5，取逐调用 Task Duration 中位数；C32 一 task/launch，C64
Prepare/FwdH/Finalize 三 task 逐调用求和。三方占用记录均无外部 PID。

| 路径 | H | T | 第二版 us | a16 us | C64 us | 第二版/a16 | C64/第二版 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2141.8 | 2278.9 | 2456.9 | 0.9398 | 1.147 |
| 定长 | 4 | 131072 | 16936.3 | 18109.5 | 20088.9 | 0.9352 | 1.186 |
| 定长 | 8 | 16384 | 2945.7 | 2943.1 | 3135.1 | 1.0009 | 1.064 |
| 定长 | 8 | 131072 | 23216.0 | 23214.7 | 24610.5 | 1.0001 | 1.060 |
| 三段变长 | 4 | 16384 | 1826.2 | 1828.2 | 2158.7 | 0.9989 | 1.182 |
| 三段变长 | 4 | 131072 | 14388.9 | 14405.4 | 17543.4 | 0.9989 | 1.219 |
| 三段变长 | 8 | 16384 | 2662.0 | 2609.9 | 3007.3 | 1.0200 | 1.130 |
| 三段变长 | 8 | 131072 | 20994.2 | 20646.3 | 23691.2 | 1.0169 | 1.128 |

H4 定长同卡 A/B/A 两轮候选约 `2144/2140`、`17004/16957` us，
夹在中间的 a16 为 `2277/18079` us，说明约 6% 收益并非单轮噪声。
H8 两项变长反而退约 1.7–2.0%；即便编译期实例分流，这份单一
fused 对象也没有实测保持原性能，可能涉及整体代码布局/资源，
尚未归因。该 fused 对象从固定 a16 的 106528 B 增至 147560 B，
两份 kernel JSON 除对象哈希外无资源字段差异；代码尺寸关联
不能单独证明指令缓存就是退化原因。所有八项仍远低于 1.8× 目标。
**保留隔离 opt-in，
不提升为统一默认；H8 变长须沿用精确 a16 产物或先证明新对象
无退化。** 原始 CSV、占用日志和摘要留在 A3 私有目录
`/data/codex-kda-c32-output-lag-20261203/profile-{specialized-eight,a16-eight-current,c64-eight-current}/`，
摘要镜像至本地 `outputs/chunk-kda-c32-design/output-lag-a3/`。
