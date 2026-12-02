# A3 C32 双 MIX group/head 候选（2026-12-02）

## 证据边界

稳定生产源码 `121c0617` 为每 head 一个 MIX group、一个融合 kernel/launch。A3 Ascend910_9362 上 C32/C64 V2 完整调用八项耗时比：定长 `1.726/1.723/1.383/1.397`，三段变长 `1.276/1.255/1.101/1.134`，顺序均为 H4/T16K、H4/T128K、H8/T16K、H8/T128K。先追平 `≤1`，最终仍要 `≤0.5`。

插桩 H4/T16K 的每 chunk AIV stage elapsed：S0 约 224、隔块 S2 均摊约 79、S4 约 41、S7 约 17 tick，总计约 417 tick。这些包含局部等待和搬运，且插桩扰动生产版本；不是纯 busy 时间或严格下界。此前通知、gate 前缀扫描及广播实验八项均未追平，见 `validation.md`。

## 结构选择

| 路线 | 物理组 | state 归属 | 主要代价 |
| --- | --- | --- | --- |
| R：chunk owner 轮转 | H4 四组/head、H8 两组/head | 每 chunk 跨组 | 每 chunk 两条 AIV 各 16 KiB state 交接；串行 IB 延迟落在递推链 |
| P/C：固定 producer+consumer | 两组/head，H4/H8 总共 8/16 组 | consumer 一组保留 UB state | producer→consumer 交接 S0 factors/Score/MA、metadata，READY/FREE credit |

先实验 P/C。它不新增跨组 state 读取，producer 可以有限提前准备。producer AIV 做 S0 和单 owner S2，producer AIC 做 S1；consumer AIC 做 S3/S8a/S5/S6/S8b，consumer AIV 做 S4/S7。沿用当前 `M @ C` 数学、BF16 state/FP32 更新边界；A5 图的 W/U 代数不能直接挪用。首版仍每 chunk 两条 AIV 各做 16 行 S0；两 chunk/轮、两 lane 分别做相邻 chunk 是后续独立实验。粗略的诊断 elapsed 提示 producer AIV S0+S2 均摊约 303 tick，consumer AIV S4+S7 约 58 tick，但两边 AIC、等待和跨组代价尚未计入。须在真实候选上测两组 service time，不能推断已达 1×。

## 组、slot、生命周期

定长 `blockDim=2H`：H4 为 8，H8 为 16，低于当前 die6 的 20 AIC。三段变长保持同样物理组，依次处理 `cu=[0,T/8,3T/8,T]` 的三个 sequence，段边界全组 barrier；不能投放 24/48 个互等 block。

实验版 host 在 opt-in 时核对 `blockDim≤GetCoreNumAic()` 且 `2*blockDim≤GetCoreNumAiv()`，不足则报错；不让有相互等待的 block 分批调度。分支选择在 tiling `gateFlags` 的实验 bit2 明示，避免仅凭 `blockNum==2*headNum` 与普通两序列任务数撞值。默认路由不置位。

每 head 用四个 180 KiB record，`slot=j mod 4`。每 record 保持六个 8 KiB factors、4 KiB MA、8 KiB Ccorr、8 KiB Score、16 KiB D、64 KiB Delta、32 KiB State 的旧布局；另每 slot 分配 1 KiB metadata，保存 beta 128 B、gamma 512 B，避免在 S2 消费 Score 时覆写。每 head record 从 360 KiB 增至 720 KiB，加 metadata 4 KiB；H8 共约 5.656 MiB，三段依次复用，不乘三。每物理 AIV、每 slot 的每类 READY/FREE 均有 32 B flag；H8 两相 READY+FREE 共 12 KiB。

Producer 在 `j<4` 或两条 lane 均收到 `FREE(j-4)` 后方可写 slot(j)。S0、Score、MA、metadata 的所有写入完成，producer 两条 AIV 各对 consumer 对应 lane 发 READY。Consumer 两条 AIV 各等 READY，随后通过本组跨 AIV→AIC flag 告知 AIC；AIC 不直接 `IBWait`。Consumer S3(j+1) 会读 record(j) 的 GM State，所以 `FREE(j)` **只能在 S3(j+1) 读完之后**发出；首版保守地在完整 chunk(j+1) 结束后发。最后一 chunk 无后继读取，producer 已结束则不必发送。四槽最多容纳 consumer 当前和三个已准备 chunk；producer 等 FREE 构成 credit，不允许无界领先。

在 DAV2201 分离架构上 `IBSet/IBWait<false>` 只在 AIV 有效。第一轮 per-slot 实测使用 READY/FREE 各四套按 slot 分离的 flag 数组，每套按目标 AIV 编址并使用 eventID 0，避免依赖未测的 eventID 2–7 支持。第二轮实验把 READY 拆成 factor/metadata 与 M/A 两相，连同 FREE 共十二套；每段每条 AIV 将自己十二个 32 B flag 置零，MTE3 完成后全部 `2H` MIX group 进入 `SyncAll<false>()`，再开始交接。每个 IBWait 消费并清零，不可在消费前复用。原单组 CrossCore flag 轮次、计数与 bank 均需重新推导。段尾必须汇合，防止下一段初始化覆盖未消费通知。

两相 READY 的精确边界：producer 两 AIV 的 S0 六因子写完，并把各自 beta/gamma 写入独立 metadata 后各自发布 factorReady；producer AIC 可并行算 S1，owner AIV 等 Score 后算 S2，完整 MA 写完才由 owner 发布 solveReady。Consumer 两 AIV 各等 factorReady 并装入自己 beta/gamma，然后通知本组 AIC 开始 S3/S8a；S3 的 D ready 后 consumer AIV 做 S4。只有 owner AIV 等 solveReady，两个 consumer AIV 向本组 AIC 发布本地 M/A ready 后，AIC 才搬 MA 并进入 S5；S8b 仍读原 E，S7 仍等完整 Delta。这个事件图不让未完成的 M 提前被读，也不改变数学边界。跨组信号发出前均以对应 MTE3 完成事件约束；本组 AIC 搬入 MA 前等两个 AIV 通知。

## 已验证的同步子协议

`tests/compile/chunk_kda_fwd_c32_ib_ring_mix_probe.cpp` 与直接 ACL runner 仅用于诊断：16 MIX groups、32 AIV、四条独立 state 环、一次 launch；每 AIV 自初始化 GM flag，全组 barrier，串行跨组交接 4096 chunk。4/64/4096 chunk 均 `errors=0`。4096 chunk、每 lane 16 KiB state 的三次 ACL event kernel 时间 `18.581579/15.613680/15.474980 ms`；缩为 32 B 后 `14.108720/14.989560/14.989820 ms`，也均 `errors=0`。日志在 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/run-ib-ring-*`。它包含 GM copy、Vector Duplicate、IBSet/Wait 与调度，且其串行环拓扑与有提前量的 P/C 不同；不是 IB 单指令耗时，也不能换算成完整算子收益。一次 msprof 探针启动未产出 op_summary，这里只报告 ACL event。

探针早期曾在 Vector Duplicate 后直接 Scalar GetValue 导致不确定结果；补显式 `V_S` 事件后稳定。这证实 `PIPE_V` barrier 不能替代该读后依赖。官方 [IBSet 文档](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/sync_control/inter_core_sync/IBSet.md) 要求参与同步的 block 同驻留，否则可能挂住；当前 8/16 group 满足设备数量前提，但仍须验证双向 READY/FREE 和混合组协议。

`tests/compile/chunk_kda_fwd_c32_pc_credit_mix_probe.cpp` 覆盖八对 producer/consumer MIX group、四槽、三个依次处理的段 `512/1024/2560` chunk。首次运行挂在尾部：consumer 在 producer 不再复用 slot 时继续发布 FREE，单个未消费的 FREE flag 被下一次 `IBSet` 阻塞。修成只有 `j-1+4<chunks` 才通知后，`KDA_PC_SLOT_FLAGS=0` 单 READY/单 FREE 版的三段各 4 chunk 短链 `errors=0`，三段共 4096 chunk、每 lane 32 B 为 `15.300640 ms`，每 lane 16 KiB 三次为 `15.003200/15.170340/17.151699 ms`，均 `errors=0`。单 flag 限制真实提前量，四个数据槽本身不等于四个在途完成任务。默认 `KDA_PC_SLOT_FLAGS=1` 的每槽独立 READY/FREE 版，4096 chunk、每 lane 32 B 为 `3.518040 ms`，每 lane 16 KiB 三次为 `3.779420/3.966420/3.922300 ms`，均 `errors=0`。这些是 ACL event 诊断，不是完整算子或 msprof 验收。

## 下一门禁

双向探针通过后，已在 `op_kernel/arch22/chunk_kda_fwd_32_pc.h` 和 host 中加入独立实验路由：仅 `KDA_A3_C32_PC_EXPERIMENT=1` 时选双组，默认仍为稳定单组。单 flag 初版 wheel SHA256 `64bd8c9803d2ca7233bdc94f8fa1407732f76ea65d09eda00120b4a21e71d927` 的 H4/T16K 定长 Python FP64 归一化 RMSE `0.004135899`、最大绝对误差 `3.19015e-5`、无非有限值；msprof 确认 `Block Num=8`、C32 一条 kernel。完整调用 C32/C64 V2 `5193.7555/2535.0595 us`，耗时比 `2.0488`，较稳定单组版回退。新 per-slot flag 融合版仍须构建并重跑八项。每项仍按相同输入的完整调用 `msprof op_summary Task Duration` A/B，且 C32 每次一条 kernel；探针不得冒充完整 A3 验收。

Per-slot flag wheel SHA256 `8fb3a5daf3ff94acea203ecf98320fc09d7b9cada08067009d0b7a18ac595e5e` 的 H4/T16K 定长 FP64 指标与初版相同，但完整调用 C32/C64 `5040.339/2445.901 us`，比值 `2.0607`，仍回退。其余七项、同机稳定版对照仍在采集；目前不能把探针的 4ms 视为整核收益。

随后同一 per-slot wheel 固定种子八项 Python checkpoint 对 FP64 已核对的 wheel `77e07380...` 输出均逐位相同，非有限值均零。完整调用 msprof 每项预热 1 次、采样 2 次，C32 均 1 kernel，C64 均 Prepare/FwdH/Finalize 3 kernel；逐项 C32/C64 V2 中位 Task Duration（us）与比值：

| 路径 | H/T | C32 | C64 V2 | C32/C64 |
| --- | --- | ---: | ---: | ---: |
| 定长 | 4/16384 | 5172.047 | 2446.231 | 2.1143 |
| 定长 | 4/131072 | 41549.230 | 19867.974 | 2.0913 |
| 定长 | 8/16384 | 5281.565 | 3094.198 | 1.7069 |
| 定长 | 8/131072 | 42539.571 | 24432.362 | 1.7411 |
| 三段变长 | 4/16384 | 5152.907 | 2121.608 | 2.4288 |
| 三段变长 | 4/131072 | 42083.579 | 17288.824 | 2.4341 |
| 三段变长 | 8/16384 | 5307.484 | 2884.122 | 1.8402 |
| 三段变长 | 8/131072 | 41596.679 | 22670.908 | 1.8348 |

原始 CSV 与 summary：`/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-pc-slotflags-all8/`。本轮八项均未追平。三段变长顺序占用同一组 consumer，丢掉稳定版不同段间的并行；后续须按物理核数做常驻 pair 的段间分配，不能把该退化留作最终调度。两相 READY 候选已 CCEC 编译，但尚未打包或测量。

## 两相 READY 完整候选（更新）

上句的“尚未打包或测量”为当时状态。现已用 wheel SHA256 `73fe384b8a2738489e7642f96f5abb1baff92ecb2263ff0b6bca5b975173d276` 完成验证，OPP 最前层 ID 为 `10cd96bfd6c34a05b1118510f1d6ade4`。`KDA_A3_C32_PC_EXPERIMENT=1` 明确打开 2H MIX group 路由，host 核对 AIC/AIV 物理核数；默认仍为未修改的 `RunFixed`。A3 Ascend910_9362 die6、CANN 9.3.0.P009。H4/T16K 定长 CPU FP64 对照：归一化 RMSE `0.004135899`、最大绝对误差 `3.19015e-5`、非有限值 0；八项固定种子 Python checkpoint 与已核过 FP64 的稳定轮 `77e07380...` 逐位相同，非有限值均 0。

`msprof` 对完整调用每项预热 1、采样 2（单独复测 H8/T16K 定长预热 2、采样 3）。C32 一条融合 kernel、`Block Num=8/16`，C64 V2 为 Prepare/FwdH/Finalize 三条；比较每次调用的 `Task Duration` 和。H8/T16K 定长初次 C32 两样本 `25330.034/5223.876 us` 有异常长样本，表中采用独立复测的三样本中位数。H8/T128K 变长第一次 profiler 在 C64 设备初始化时失败、没有 op_summary，表中采用单独重试。原始 CSV 分别在 `msprof-pc-factor-ready-all8/`、`msprof-pc-factor-ready-h8t16-retry/`、`msprof-pc-factor-ready-h8-varlen-retry/` 下。

| 路径 | H/T | 两相 C32 us | 同轮 C64 us | 两相/C64 | 稳定 C32 us | 两相/稳定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4/16384 | 5035.230 | 2465.431 | 2.0423 | 4223.186 | 1.1923 |
| 定长 | 4/131072 | 41014.131 | 20087.119 | 2.0418 | 34393.843 | 1.1925 |
| 定长 | 8/16384 | 5210.536 | 3114.178 | 1.6732 | 4273.165 | 1.2194 |
| 定长 | 8/131072 | 41586.719 | 24541.130 | 1.6946 | 34323.104 | 1.2116 |
| 三段变长 | 4/16384 | 5174.597 | 2056.730 | 2.5159 | 2662.927 | 1.9432 |
| 三段变长 | 4/131072 | 41956.432 | 17070.318 | 2.4579 | 21569.899 | 1.9451 |
| 三段变长 | 8/16384 | 5202.246 | 2936.131 | 1.7718 | 3208.616 | 1.6213 |
| 三段变长 | 8/131072 | 40509.280 | 22729.276 | 1.7823 | 25627.288 | 1.5807 |

稳定 C32 数值来自同一设备、同一物理 die、同一次实验期的默认路由 wheel `8fb3a5...`，该 wheel 中 `RunFixed` 源码与 `121c0617` 比对相同。前六项原始 CSV 在 `msprof-stable-route-all8/`，后两项因一次 C64 设备初始化 507033 失败而在 `msprof-stable-h8-varlen-retry/` 重试。稳定与两相候选不是同一次 `msprof` 子进程，表中两相/稳定仅作近邻轮次 A/B；每一列的 C64 都是与其对应 C32 同轮测量。两相 READY 较单 READY/每槽旗标略有改善，但八项均较稳定路线慢，离 1× 和最终 0.5× 目标尚远。

下一单变量实验把 producer S0 的 gate/prefix 挪到上一 chunk 等 S1 的窗口，并保持两相 READY。该实验尚未给出精度和性能结果，不能提升默认路由。

## Producer gate/prefix 跨 chunk 预取（更新）

上句的“尚未给出结果”为当时状态。此轮 wheel SHA256 `4973121ad13bd221c71662b50592f6f861ba5e9869110d4e81d6ec1c8a8392db`，OPP 最前层 `3a28fac84edf4314b07bca62d04ab112`。S0(j+1) 的 gate/prefix 在 producer 等 S1(j) Score 时预计算于另一 metadata bank，S0(j+1) 后续用 `PrepareFactors32<true>`；两相 factor/solve READY、四槽 credit、consumer 与数学 BF16 边界不变。八项 Python checkpoint 相对 FP64 已核对基线逐位一致、无非有限值。`msprof` 仍是每项预热 1、采样 2，C32 一条 kernel/launch、H4/H8 `Block Num=8/16`，C64 三条完整前向。首次整批在 H8/T16K 定长的 C32 进程出现 `507033/E39007` 设备启动失败、无 kernel task；该项用独立同配置重试，原始失败日志保留。

| 路径 | H/T | gate C32 us | 同轮 C64 us | gate/C64 | 稳定 C32 us | gate/稳定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4/16384 | 3902.702 | 2446.801 | 1.5950 | 4223.186 | 0.9241 |
| 定长 | 4/131072 | 32063.570 | 20123.588 | 1.5933 | 34393.843 | 0.9322 |
| 定长 | 8/16384 | 4029.949 | 3129.998 | 1.2875 | 4273.165 | 0.9431 |
| 定长 | 8/131072 | 32198.867 | 24725.276 | 1.3023 | 34323.104 | 0.9381 |
| 三段变长 | 4/16384 | 4005.470 | 2085.388 | 1.9207 | 2662.927 | 1.5042 |
| 三段变长 | 4/131072 | 32221.285 | 17090.318 | 1.8854 | 21569.899 | 1.4938 |
| 三段变长 | 8/16384 | 4043.940 | 2907.192 | 1.3910 | 3208.616 | 1.2603 |
| 三段变长 | 8/131072 | 32611.238 | 23044.660 | 1.4151 | 25627.288 | 1.2725 |

原始 CSV 和 summary 在 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-pc-gateprefetch-all8/`（前两项）、`msprof-pc-gateprefetch-h8-dense/`（后两项定长）、`msprof-pc-gateprefetch-varlen/`（四项变长）。表中稳定 C32 仍为前述相同 die 的固定 `RunFixed` 路由近邻轮次，因其源码未变仅作 A/B；C64 是各项候选同轮输入。Gate 预取相对两相 READY 约快 20%–23%，定长略快于稳定单组，但八项仍全部慢于 C64。变长三段顺序处理使 H4/H8 分别较稳定路由慢约 49%/26%，是独立结构问题，不能靠只缩短 producer S0 消除。

下一候选尝试 Score 三因子写完就通知 producer AIC 开始 S1，producer AIV 再写投影三因子；这仅改变实验路径的 S0 内部依赖切点，默认 `RunFixed` 保持旧调用。该候选尚未编译/测量，不能宣称收益。真正的 S1(j+1) 与 S2(j) 并行、双 AIV 各负责相邻 chunk 的 S2 owner 都尚未实现；尚无 P/C 两组逐 chunk service time 与 credit 等待的诊断数据，不能据上述总时长归因所有剩余差距。

## Score 三因子提前发布（更新）

上句的“尚未编译/测量”为当时状态。此轮 wheel SHA256 `4b7bd5d61075b08950603416e30f1228bd8320d732f63a7ce747170c818afdca`、OPP 最前层 `359b4e2b873d45f0b1969b7d41f9bbad`。实验路径在前三个 Score 因子 GM 写完后发本组 `VecReady0`，AIC 可开始 S1；AIV 随后生成另外三个投影因子，写完 metadata 才跨组发 factorReady。S2 仍等本 chunk Score，consumer 仍等完整投影与 metadata；写入后发通知，未提前消费。`RunFixed` 调用原 `PrepareFactors32` 的模板默认分支，原 `BuildCenteredScoreFactors16` 函数未改动。八项 Python checkpoint 与 FP64 已核过的固定基线逐位一致、非有限值均 0。

`msprof` 每项预热 1、采样 2，同轮 C64 V2 三条 kernel 对照 C32 单融合 kernel，H4/H8 C32 `Block Num=8/16`。首次 H4/T128K 变长 C64 profiler 的 `SetDevice` 发生 `507033/E39007`、没有任务 CSV；独立同配置重试后该项有效。其它七项原始 CSV 在 `msprof-pc-scoreearly-h4-dense/`、`msprof-pc-scoreearly-h8-dense/`、`msprof-pc-scoreearly-h4-varlen/`、`msprof-pc-scoreearly-h8-varlen/`，重试项在 `msprof-pc-scoreearly-h4t128-varlen-retry/`。

| 路径 | H/T | Score-early C32 us | 同轮 C64 us | C32/C64 | 固定稳定 C32 us | C32/稳定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4/16384 | 3637.337 | 2457.901 | 1.4799 | 4223.186 | 0.8613 |
| 定长 | 4/131072 | 30239.246 | 20023.850 | 1.5102 | 34393.843 | 0.8792 |
| 定长 | 8/16384 | 3783.465 | 3122.458 | 1.2117 | 4273.165 | 0.8854 |
| 定长 | 8/131072 | 30319.094 | 24620.359 | 1.2315 | 34323.104 | 0.8833 |
| 三段变长 | 4/16384 | 3689.717 | 2085.939 | 1.7689 | 2662.927 | 1.3856 |
| 三段变长 | 4/131072 | 30275.015 | 16913.033 | 1.7900 | 21569.899 | 1.4036 |
| 三段变长 | 8/16384 | 3823.434 | 2883.613 | 1.3259 | 3208.616 | 1.1916 |
| 三段变长 | 8/131072 | 30437.582 | 22754.745 | 1.3376 | 25627.288 | 1.1877 |

定长较稳定单组快约 11%–14%，但八项仍全部未追平 C64。三段变长较固定稳定仍慢 H4 39%–40%、H8 19%左右，因为三段在同一 pair 上串行处理；下一步优先将这三个独立 sequence/head 任务分给固定常驻 pair，同时保持活跃互等 group 不超过实际 20 AIC。最终要求八项至少 C64/C32 1.8×，即 `C32/C64≤0.555556`；目前 1× 都未达。该实验保持 opt-in，不提升默认。

## 三段变长固定常驻 pair 候选（待 NPU 验证）

已编译 wheel SHA256 `47c5ae3fd8aa63dcefab636726b293abad7fc91877693171e3d63f822ffa7f8a`，OPP 最前层 `0aba8eafc279453f985c66fb04a7a338`；尚未运行 Python 精度或 msprof。只在实验开关与固定 `cu=[0,T/8,3T/8,T]` 同时满足时设置独立 tiling bit3。定长、默认单组、CP/C64 路由不切此模式。H4 用 8 对 =16 MIX group，pair 0–3 各处理一个长度 `5T/8` 的 seq2/head，pair 4–7 各处理同一 head 的 seq0+seq1（`3T/8`）；理论最大任务工作量从每 pair `T` 降到 `5T/8`。H8 用 10 对 =20 MIX group：pair 0–3 各做 seq2+seq1，pair 4–7 各做 seq2+seq0，pair 8/9 平分剩余四个 seq1 与四个 seq0 任务；最大每 pair 为 `7T/8`。这些是长度配平上界，非性能结论。

每 pair 独享四个 180 KiB record、四个 1 KiB metadata slot 和自己的 factor/solve/FREE flags；workspace 按物理 pair 数而非 head 数分配。所有 AIV 仅在 kernel 开始初始化 flag，全部 group 一次 `SyncAll<false>()` 后按各自静态任务清单运行。任务之间不使用全组 barrier；consumer 两 AIV 完成最后 S7 后分别向对应 producer AIV 发单独 `done`，producer 下一任务写 ring 前等待。尾 FREE 仅在未来确有 slot 复用时发送，防止未消费的 IB flag 堵塞下一代。不同 pair 的任务列表长度可不同，完成后退出，没有跨 pair 互等。这个同步协议必须通过 H4/H8 变长 Python 长链与重复启动验证；编译成功不代表无死锁、数值正确或性能改善。若失败，保留固定稳定默认路由。

当前 die6 上有其它用户的 NPU fuzz 进程，单组优化窗口独占 die3 采样。本候选仅完成远端 CPU 构建/私有 venv OPP 装载，等待无并发的 NPU 测量窗口；已归档的 die6 P/C/C64 比较带有潜在并发扰动，需在空闲设备同输入复测后用于正式验收。

后续静态审计修正：`CrossCore` 本组 flag ID 以每 pair 累积的 chunk ordinal 旋转，避免第二任务在没有全组 barrier 的情况下把硬件计数代际重置为 chunk0。consumer AIC 在消费最后 `StateReady` 后用专用 flag 6 向本组两 AIV 确认，后者完成 S7 且收到 AIC 确认后才向 producer 发 `done`。CPU 任务映射检查 H4 覆盖 12/12、H8 覆盖 24/24 个 `(seq,head)` 且无重复；各 pair 的八分之一 T 负载分别为 H4 `[5,5,5,5,3,3,3,3]`、H8 `[7,7,7,7,6,6,6,6,6,6]`。这两处同步修正均已 CCEC/包构建，尚无可信 NPU 验证。

首版（未含跨任务 ordinal/AIC 确认）的 card4 H4/T16K 变长试跑一次超时、一次完成但与 checkpoint 有 `2,047,428` 个不相等 BF16 元素（数量接近 seq1 全段）、再一次 dispatch 后同步超时；原始日志在 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/checkpoint-pc-balanced-h4t16-varlen-card4*.log`。同期另一用户 0–7 卡全测进程进入 card4，宿主机 load 40–60，16/20 个互等 MIX group 的同驻留不再有保证，不能据这些记录将错值/超时只归因于源码或只归因于外部干扰。该失败如实保留，不能视为精度通过。新同步版须在空闲设备重新做最小 case、八项 Python 和完整三方性能；若仍错，先按每 `(seq,head)` 分区差异定位，不自动上升为默认。

最终同步版 wheel SHA256 `9d9c001d0b8572d5def07d26e68adf68308afa46ea3ef3edccbaebe8d77d2a63`、OPP 最前层 `d48dce8ce71c48b3b5f9d2935325d0f0` 已完成最小真实 NPU 门禁：card5 上 H4/T16K 与 H8/T16K 三段 Python checkpoint 对 FP64 已核对基线逐位相同，所有 `(seq,head)` 分区 RMSE 0，非有限值 0；H8 路由为 20 MIX group。原始日志为 `checkpoint-pc-balanced-boundary-h4t16-varlen-card5.log` 与 `checkpoint-pc-balanced-boundary-h8t16-varlen-card5.log`。长链 128K、定长四项、八项单 launch/msprof 和无并发性能均未验证；这两项正确性不能推断整轮通过或加速达标。card5 已释放给其它工作窗口，后续测量前须重新确认物理卡与宿主负载。

同 wheel 后续在 card5 补齐了 H4/H8×T131072 三段变长和四项定长 Python，八项全部与固定 checkpoint 逐位相同、非有限0；四个变长 case 每个 `(seq,head)` RMSE 均0。日志为 `checkpoint-pc-balanced-boundary-h4t128-varlen-card5.log`、`checkpoint-pc-balanced-boundary-h8t128-varlen-card5.log` 和 `checkpoint-pc-balanced-boundary-dense-card5.log`。此前“长链/定长未验证”已被本段更新；**实际 launch 数、三方同机完整性能和是否达到 1×/1.8× 仍未验证**。这些 Python 检查在另一窗口 card4 上做 msprof 时使用 card5，仅作精度证据，不作为性能数据。

### 设备编号勘误与重新核实的精度证据

`npu-smi info -m` 表明每个 `NPU ID` 是双 Chip 卡号，`ASCEND_RT_VISIBLE_DEVICES` 用 `Chip Phy-ID`：卡2 为物理4/5、卡3 为6/7、卡4 为8/9、卡5 为10/11、卡6 为12/13。因此上述日志名中 `card5` 实际设置 `visible=5`，即**卡2 Chip1**；早期 `visible=6` 是卡3 Chip0，不能把 `npu-smi -i 6` 的卡6 fuzz 进程认作同一设备。旧轮性能对“与该 fuzz 并发”的归因撤回；由于其它时段的占用未按物理 ID 核实且有 profiler 异常，这些旧轮仍是非验收观测。日志名保留作为原始证据，不按误称重命名。

同一最终同步版 wheel 在重新核实为空闲的**卡4 Chip0、物理8**（`ASCEND_RT_VISIBLE_DEVICES=8`）用一个 Python 进程重跑了八项，`checkpoint-pc-balanced-boundary-all8-physical8.log` 中八项均与固定 FP64 已核对基线逐位相同，非有限0，`compare_rc=0`。这是目前最完整、设备映射无歧义的八项精度证据；仍需在物理设备上用 `msprof op_summary` 确认单 launch 和候选/固定稳定/C64 三方完整耗时。另一窗口使用物理10 测性能，本窗口在其采样期未做同机性能测量。

为下一轮三方验收，`tests/profile_chunk_kda_fwd_c32_a3_v2.py --include-stable --target-speedup 1.8` 已支持同一设备、同一随机种子每 case 依次采 C64 V2、默认稳定 C32、实验 P/C C32；逐次检查 C64 三条 kernel、两条 C32 路线各一条以及稳定/候选的实际 `Block Num`。输出每次 Task Duration 样本、median、原始 CSV 路径及 C32/C64、候选/稳定比值。当前只是脚本静态/语法检查通过，尚未得到本候选的 profiling CSV；性能结论仍空缺。

随后在卡4 Chip0、物理8 的一次 H4/T16K 定长三方小样本中，C64 V2 三条 Task Duration 和中位数 `2426.522 us`、默认稳定 C32 `4235.7555 us`、P/C 候选 `3677.8965 us`；候选/稳定 `0.8683`、候选/C64 `1.5157`。两条 C32 路线分别恰好一条 `ChunkKdaFwdFused`，稳定/候选 `Block Num=4/8`；C64 为三条 kernel。配置预热1、采样2，逐次样本和原始 CSV 位于 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-pc-balanced-threeway-physical8-smoke/`。这仅是脚本与量级检查，不是八项验收。紧接着启动的八项轮在首个 C64 profiler 期间遇到其他人的全卡 fulltest 占用同一物理8，未生成 CSV；已停止本轮自有进程，目录 `msprof-pc-balanced-threeway-physical8-all8/` 不用于性能结论。脚本现支持 `--device-card/--device-chip` 在每次 profiler 前后检查目标 Chip 的进程，并逐项写 `summary.partial.json`；当前 fulltest 占用全部 A3 物理 Chip，完整八项仍待空闲设备上重新采集。

### balanced P/C 八项完整三方测量

随后在 **Ascend910_9362、CANN 9.3.0.P009** 补齐八项。固定 wheel SHA256 `9d9c001d0b8572d5def07d26e68adf68308afa46ea3ef3edccbaebe8d77d2a63`，私有 venv 的 OPP 最前层 `d48dce8ce71c48b3b5f9d2935325d0f0` 已经 `fla_npu_opp_manage --status` 核对。每个 case 的 C64、默认稳定 C32、实验 P/C C32 使用相同生成种子、相同物理 Chip，分别预热1、采样2；表中为每次调用 `msprof op_summary Task Duration` 中位数（us）。C64 每调用 Prepare/FwdH/Finalize 三条 kernel；两条 C32 每调用各一条 `ChunkKdaFwdFused`，无额外预处理/输出 kernel。变长固定 `cu=[0,T/8,3T/8,T]`。前六项在卡4 Chip0/物理8，后两项在卡6 Chip0/物理12；**只在同一行内比较三方，不跨物理 Chip 混算耗时**。

| 路径 | H | T | 物理 Chip | C64 us | 稳定 C32 us | P/C C32 us | P/C/C64 | P/C/稳定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 8 | 2459.501 | 4156.527 | 3683.777 | 1.498 | 0.886 |
| 定长 | 4 | 131072 | 8 | 19801.974 | 34313.305 | 30229.316 | 1.527 | 0.881 |
| 定长 | 8 | 16384 | 8 | 3089.108 | 4277.695 | 3800.115 | 1.230 | 0.888 |
| 定长 | 8 | 131072 | 8 | 24505.450 | 34216.716 | 30457.192 | 1.243 | 0.890 |
| 三段变长 | 4 | 16384 | 8 | 2107.087 | 2641.567 | 2313.634 | 1.098 | 0.876 |
| 三段变长 | 4 | 131072 | 8 | 17175.787 | 21444.072 | 18968.172 | 1.104 | 0.885 |
| 三段变长 | 8 | 16384 | 12 | 2911.312 | 3212.336 | 3331.103 | 1.144 | 1.037 |
| 三段变长 | 8 | 131072 | 12 | 22919.503 | 25633.949 | 26584.039 | 1.160 | 1.037 |

原始 CSV 与逐次 Task Duration：`/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-pc-balanced-threeway-physical8-all8-guarded/summary.partial.json`（前五项完整）、`msprof-pc-balanced-threeway-physical8-h4t128varlen-retry/summary.json`、`msprof-pc-balanced-threeway-physical12-h8t16varlen/summary.json`、`msprof-pc-balanced-threeway-physical12-h8t128varlen-retry/summary.json`，各 JSON 的 `csv` 字段直指原始文件。第一目录在 H4/T128K 变长稳定版后置占用检查时被别人进程打断，该项整行取独立重测；所有纳入表格的三方均通过各自前后占用检查。七项 P/C 比稳定版快约 11%–12% 的说法不成立：H8 两项变长反而慢约 3.7%。八项 P/C 均慢于 C64，阶段 1× 和最终 1.8× 都未达到；实验路由继续只在显式环境开关下使用，默认保持稳定单组版。
