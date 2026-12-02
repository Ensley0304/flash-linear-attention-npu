# P/C 稳态服务诊断方案

`2e5d23e9` 的八项 A2 完整调用中，四个 T128K 形状按最慢常驻 pair 的 chunk 数归一化，P/C+pivot 分别约为 `6.64/6.69/6.64/6.71 µs/chunk`（定长 H4/H8、三段变长 H4/H8）。这只是整 pair 链的商；它不能确定 producer S0/S1/S2、consumer S3–S8b 或 FREE/ready 等待谁占主导。下一步先诊断，再决定是否增加 producer 或改变任务分配。

## 固定任务的容量模型

三段长度为 `T/8, T/4, 5T/8`。当前 H4 用 8 个常驻 pair（16 MIX group）：4 pair 各处理一个长段 head，4 pair 各处理短+中段同 head；最长 `5T/8`，总工作 `4T/8=T/2` 每 pair 平均，单纯完美均衡的上限仅 `1.25×`。H8 用 10 pair（20 MIX group）：4 pair 处理中+长段，4 pair 处理短+长段，2 pair 各处理四个短/中段 head；最长 `7T/8`，平均 `8T/10=0.8T`，**仅固定 10 pair 服务率不变时**单纯均衡上限约 `1.094×`。共享 producer 池还可能改变 P:C 数量和 chunk 准备服务率，不能用 `1.094×` 排除该结构；它必须单独建立任务/credit/核数模型并实测。这两个均衡上限还没扣除交接和调度开销，不能宣称可达。定长 H4/H8 为每 head 一 pair，20 AIC 容量分别剩 12/4 个 group。若 producer 确为瓶颈，H4 `2P:1C` 共 12 group 可试；H8 全 head `2P:1C` 要 24 group，超过 20 AIC，不可部署有互等的超额 group。

## 诊断插桩与判读

只在私有诊断构建定义 `KDA_PC_TRACE`，正式 wheel 不定义。每条 AIV 在一个 `(seq,head)` task 周期累计 `GetSystemCycle()` 相对 tick：总时间、S0 当前/前瞻、FREE 等待、Score 等待、S2 solve、factor 等待、D 等待、S4、solve 等待、Delta 等待、S7；producer/consumer AIC 分别记录因子等待/S1 与因子等待/S3/S8a/M-A等待/S5–S8b/state等待。在本 task 所有输出完成后，把整数计数覆盖该 `(seq,head)` 的前六个输出 token 行，各物理 lane/group 独占一行。数据地址和输出破坏只用于诊断，**不做 FP64 或正式 Task Duration 验收**。若计时本身改变服务率，只比较同一诊断版中各字段比例，再以无插桩的 `2e5d23e9` profile 作真实性边界。

先测 H4/T128K 定长、H8/T128K 定长与 H4/H8/T128K 三段变长，记录所有 pair/lane 的 chunk 数、总 tick/chunk、producer FREE/Score/S2 和 consumer factor/D/solve/Delta 等待。识别 producer 的 AIV 与 AIC score 间隔是否限制 ready 供给，consumer 是否等 producer，以及 H8 变长各 pair 的最慢尾部。只在 producer 占链且 consumer 有空闲时设计 `2P:1C` 或共享 producer；若 consumer 已接近整条 6.7 µs/chunk，增加 producer 只会增加占核与 GM 交接，须改 consumer 结构。相同设备不同频率下 tick 不换算为绝对 µs，避免把诊断插桩当生产下界。

## A2 诊断结果

私有 Ascend910B3/CANN 9.2.0 诊断 wheel SHA256 `2a31983ffd8b2e194317623129ee9eb576810bd4e67d79ca6e32c29335f04e22`，`chunk_kda_fwd_32_pc.h` 中私有 `#define KDA_PC_TRACE 1` 源 SHA256 `7078cc88163bb4dad5ea7ed90cba188d94d99ab169ff757b04e004cd35563cb2`。fused 目标及 `package -j16` 编译成功；H4/T16K smoke 和四个 T128K case 都读回全部 AIC/AIV trace magic，四段 task 映射未发生输出行碰撞。私有包仅诊断，公众源码默认无该 define。原始日志本地 `outputs/chunk-kda-c32-design/pc-trace-cube-h{4,8}t128-{dense,varlen}.log`，汇总脚本同目录 `summarize_pc_service_trace.py`；服务器私有目录亦保留日志及 wheel。下表为四项加权每 chunk tick 的范围，**不能与未插桩生产 Task Duration 相加或等同**。

| 物理角色 | 阶段/等待 | 四项范围，tick/chunk | 判读 |
| --- | --- | ---: | --- |
| producer AIV 每 lane | 前瞻 S0（含 FREE） | 269.5–272.1 | 主要工作段；FREE 等待另计在内约 35–39，不能重复相加 |
| producer AIV 每 lane | S2 owner 均摊 | 66.3–68.2 | 每 lane 负责隔 chunk 的完整求逆 |
| producer AIV 每 lane | 等 Score | 约 0.1 | S1 已提前覆盖当前 S2 等待 |
| producer AIC | 等 score 因子 / S1 | 291.7–296.3 / 46.1–46.3 | AIC 大部分时间等 AIV 的 S0 因子 |
| consumer AIC | 等 factor / S3 / S8a | 45–46 / 53.7–54.4 / 16.9–17.2 | S3 已与 producer S2 重叠 |
| consumer AIC | 等 M/A / S5–S8b / 等 state | 59.1–62.6 / 75.9–77.2 / 83.9–85.8 | 除 producer ready 外仍有递推链 |
| consumer AIV 每 lane | S4 / S7 | 33.9–35.4 / 80.9–84.2 | S7 在整块 Delta 和本 chunk 输出后启动 |
| consumer AIV 每 lane | 等 D / 等 Delta | 81.6–86.6 / 110.7–115.0 | 等待与 AIC 工作重叠，不能全算可删除空泡 |

最慢 pair 总 tick/chunk：H4/H8 定长约 `340/344`；H4 三段约 `345`（长段 pair 2560 chunk），H8 三段约 `342`（中+长 pair 3584 chunk）。H8 的 pair8/9 各有四个 `(seq,head)` task、总计 **3072** chunk，汇总时须以 `(seq,head)` 去重，不能按 `seq` 去重误报 1536。其累计总时间约 `1043–1047k` tick，仍短于最慢 pair0–3 的 `1216–1225k` tick。

进一步的私有 A2 subtrace wheel SHA256 `e760fda2bf5f3559041f9f0e8ccb6dd8b78fa14150a61fd7f33ed2c51c482222` 将上述 S7 区间拆成：Delta GM→UB `DataCopy` 发起约 `0.2–0.3` tick，`UpdateState64` 调用约 `17.6–18.3` tick，state GM `DataCopy` 与 `MTE3_V` 段约 `0.3` tick，发布/信用段约 `62–66` tick。`UpdateState64` 包含内部 `MTE2_V` 等待以及 Brcb、Cast、Mul、Add、Cast，**不是纯向量算术**；GM DMA 发起和后续跨核发布可能异步，不能把前段的 `0.3` tick解释为完整 16 KiB GM 传输。AIC 从完整 Delta 结果返回至 S8b 输出和 `CubeReady2` 的区间为约 `17–18` tick；这是让 S7 提前开始能覆盖的诊断区间，不是可保证收益。该单变量由独立单组窗口负责，本路线不重复实验。

更细的私有发布 trace wheel SHA256 `ca9acfe20a9035aa1453fd4c7112fc593a2783a5f4e2b1f4fdfabdae66fcfa80` 在 H4/T128K 定长复现：`StateReady` 的 `CrossCoreSetFlag` 调用约 `0.1` tick，随后 `FREE` 的 `IBSet` 调用约 `60.5–62.9` tick。这个调用区间可能包含前序 MTE3 完成、跨核同步和 flag 背压；不能未经独立证据全称“可删除的 FREE 空等”。原始日志本地 `outputs/chunk-kda-c32-design/pc-trace-publish-h4t128-dense.log`。当前 consumer AIC `StateReady` 等待约 `83` tick，AIV call 返回与 AIC flag 可见性、异步写回的时间关系需看硬件 timeline 才能确定；跨 AIC/AIV 各段直接相加的 `228–234` tick **只作结构性估算，绝非已经证明的下界**。官方 [IBSet 文档](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/sync_control/inter_core_sync/IBSet.md) 描述了写 GM flag 与 IBWait 轮询语义，但未给出此调用耗时的组成。

实际 A2 CANN 9.2.0 源码 `/usr/local/Ascend/cann-9.2.0/asc/impl/basic_api/kernel_operator_block_sync_intf_impl.h`（SHA256 `05f9b0bc08813ee42f06303738fe8a7fcd2d25b8066eb11186c632a38bf68668`）表明 DAV2201 MIX AIV 的 `IBSet<false>` 在 `__ib_set_stub` 前后各有一次 `pipe_barrier(PIPE_ALL)`，两次 barrier 间轮询目标 32 B GM flag，读到零后写一；`IBWait<false>` 也在两次 `PIPE_ALL` 间轮询读一并写零。因此每次 FREE 不是单条本地通知，且 `60–63` tick 包含排干前序流水和 GM 协议，不能从生产调用中直接扣除。后续可保持同一 flag/slot/credit 协议，只把发布时点移到前一 slot 真正最后消费者之后，让这段同步与当前 Cube 工作重叠；必须单变量完整验证。

H4/T128K 定长 1.8× 相对 C64 的目标生产预算约 `19146/1.8/4096=2.60 µs/chunk`；当前约 `6.64 µs/chunk`。2P:1C 能测试 producer 供给的上限，但不能靠这一个改变就承诺达标。H8 全 head `2P:1C` 共 24 group 超过 20 AIC，不能用超额互等 group 测试。
