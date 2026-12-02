# P/C S2 转到 consumer 的跨 chunk 空档实验

基线 `a3cfff1a` 在 A2 八项 FP64 通过、单 kernel/launch，consumer AIC 已在 StateReady 等待期间预取下一 chunk 的三个 projection factor。相邻 chunk producer owner AIV 仍在每个本属 chunk 的 S0 后独自完成完整 S2，约62 tick/chunk（旧破坏输出诊断，仅作方向参考）；consumer AIV 在 S4 后等 Delta 约100 tick。此实验试把 S2(j+1) 安排在 consumer S4(j) 之后、S7(j) 之前，评估是否能用这段空档释放 producer 服务率，而不增加 group 或 launch。

仅当 `PC_EXPERIMENT=1, PC_CHUNK_OWNER=1, PC_FACTOR_PREFETCH=1, PC_CONSUMER_SOLVE=1` 四个私有开关同时设置时启用。分核、四槽 ring 和三段变长常驻 pair 不变。producer AIC 完成 score(j) Fixpipe 后用现有 `CubeReady0(j)` 通知 producer 两 AIV；owner 不再读 score/写 M/A，而在该完成事件后把原本 `PcSolveEpochPtr` 的独立128B flag 发布为 **score-ready epoch**。consumer AIV lane `j&1` 在同代际 score-ready 后，从当前 record GM 读取两张 score 和完整 beta32，在本 lane UB FP32 求逆，写回 M/A BF16；因为 AIC 仍只在两个 consumer AIV 的 `VecReady1(j)` 后加载 M/A，owner 在 S2 写完成及 S4(j) 完成后才发该本地 flag。另一 lane 按原 S4 完成后发本地 flag。

调度：task 首块 j=0 先 S4(0)，owner 再求 S2(0)，两者就绪才发 VecReady1(0)。对 j>0，owner 的 S2(j) 已在上一迭代 S4(j-1) 和 FREE(j-2) 发布后、等待 Delta(j-1) 前完成；本迭代只做 S4(j)，随后发 VecReady1(j)。在迭代 j 的 VecReady1(j) 与 FREE(j-1) 后，lane `(j+1)&1` 等 score-ready(j+1)、求 S2(j+1)，再进入原 Delta(j) 等待及 S7(j)。这样仍每 lane 每 chunk 更新自己的64×128 state，S7 的 Delta 和 StateReady 完整交接不变。若 score(j+1) 晚到，S2 可能延后 S7(j)，属于要实测的风险，不用未完成标志提前通知。

所有权：producer 写 Score 和六 factor/metadata，consumer owner 写 M/A；在 FREE(slot) 前两方均不重写该 slot。consumer S2(j+1) scratch 使用 WorkUb，前一 S4(j) 的 Ccorr GM 写已由 `MTE3_S` 完成，S7(j) 尚未开始，因此 UB scratch 可复用；下一 metadata bank 与当前 S7 所需 gamma bank 独立。consumer AIC 原有 `VecReady1` 双 lane 握手仍门控完整 M/A+Ccorr，AIC 不需要跨组直接读 score epoch。原 `PcSolveEpochPtr` 字段在此路径只由 producer owner 写、由 consumer owner 读，仍单写者递增代际，不与新 M/A 混用。task 边界 epoch base 原样推进，不跨序列重用不正确代际。

此举不保证收益：consumer AIV 工作虽尝试藏在 Delta 等待中，若 score 尚未就绪或 S2 比空档长，反而会推迟 S7/state 链。需先八项 Python FP64，再完整同机 C64/固定稳定/预取基线 `msprof`；单 launch、非有限值、Block Num 和实际 wheel/OPP hash 均核验。失败保持默认和已验证基线，不因局部探针声称达到1.8×。

## A2 实测及决策

2026-12-03 在 `chenlinxin@179.166.1.3` 的 Ascend910B3、CANN 9.2.0、私有 `consumer-solve-venv` 测得。wheel SHA256 `cbbd3efee3fb5cda16c307c60db913becb499c936ad4140e60bfe11a52481e5f`；两个嵌入 OPP `.o` 的 SHA256 分别为 `4a8ce169875e8b7c61b38d800d2a333bbe9f7d6050c9c1c62598afca5bce1733` 和 `6a2ed7ba1ddce2456210ed7200498d9951c0eb4c15c187cad9e276322940940c`。定长物理卡5、变长物理卡4，测前两卡均无其他 device 进程。`msprof --task-time=l0`，同卡同 wheel 完整调用，预热1、采样2；C64 三 task 求和，C32 一 task。稳定单组版在更早同卡批次采样，未与此次重新配对；本表中“相对预取版”也跨批次，因此只能作为一致回退的判断，C64/C32 比为本轮配对。

|路径|H|T|C64 us|本候选 us|C64/C32|本候选/预取版|
|---|---:|---:|---:|---:|---:|---:|
|定长|4|16384|2251.98|3023.81|0.745|1.088|
|定长|4|131072|19346.49|24349.61|0.795|1.089|
|定长|8|16384|2895.33|3073.46|0.942|1.093|
|定长|8|131072|23425.71|24669.32|0.950|1.100|
|三段变长|4|16384|1896.14|1892.37|1.002|1.059|
|三段变长|4|131072|16259.06|15175.02|1.071|1.075|
|三段变长|8|16384|2741.01|2689.01|1.019|1.065|
|三段变长|8|131072|21989.30|21511.27|1.022|1.070|

八项直接 Python FP64 均通过，normalized RMSE 0.0041359/0.0042283/0.0042090/0.0041404（定长 H4T16/H4T128/H8T16/H8T128）及 0.0041355/0.0042282/0.0042085/0.0041404（变长同顺序），非有限值计数全为0。C32 每项唯一 kernel launch；定长 Block Num 8/16、三段变长16/20。原始 CSV 和 summary 位于 A2 私有目录 `msprof-consumer-solve-a2-card5-dense/`、`msprof-consumer-solve-a2-card4-varlen/`；摘要镜像到本地 `outputs/chunk-kda-c32-design/consumer-solve-{dense,varlen}-summary.json`。

**不保留这个调度改动。** 八项均慢于 `a3cfff1a` 的预取基线 5.9–10.0%；把 S2 放在 consumer S7 之前，没有成功藏在等待空档，反而拉长递推链。精度正确不构成性能收益，目标 1.8×仍未达到。代码先作为隔离实验提交，再把 host/kernel 路由恢复到 `a3cfff1a`；文档和 raw CSV 保留供复查。
