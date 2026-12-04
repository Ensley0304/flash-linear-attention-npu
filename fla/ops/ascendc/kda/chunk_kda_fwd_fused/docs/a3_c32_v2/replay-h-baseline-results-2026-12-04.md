# V2 同形态递推：第一步实测结果

第一步的实现、逐位验证、八项数值诊断和配对测量已完成。此为反事实诊断，
不是新优化，也未达到八项 1.8×。原 Python FP64 脚本没有定义正式阈值，故不
将其诊断数字写成正式精度验收通过。没有进行第二步 state 移植或其他优化。
设计、字段与同步见 [模式设计](replay-h-baseline-2026-12-04.md)。

## 环境与证据

基线精确为 `9afa2b23`，私有实现为 `ff8b16f9`，分支
`codex/kda-c32-replay-baseline-a3`。A3 `Ascend910_9362`，CANN
9.3.0.P009，SSH `root@199.211.3.2`；核实 hostname=localhost.localdomain、
whoami=root、pwd=/root。正式八项全部在物理 Phy-ID15（NPU7/Chip1）测量。
每行前后占用记录均无其他进程。此前 chip13 采前发现外部任务的一次尝试已拒收。

C32 是私有 direct ACL binary，Release `-O2`，没有安装/覆盖 OPP。C64 使用
既有隔离 venv 的 `high_performance` 包；其原始编译命令未重新推定，保留了
安装包搜索顺序、配置和对象哈希。每次调用从相同零初态重置；小例另测随机非零初态。
所有输入同 seed=20261201、同 q/k/v/g/beta/aLog/dtBias/scale；变长固定
`cu=[0,T/8,3T/8,T]`。FULL/HO/H 保持相同物理组和 V 分片。

本地完整原始记录位于 `outputs/chunk-kda-c32-design/replay-h-baseline-20261204/`：

| 归档 | SHA256 |
| --- | --- |
| recovery-evidence.tar | f506c0ada5d3cd2e9e2fe82a0a20c580e2a4ec8d50b5b99b8af9a3b96b234bf6 |
| supplement-evidence.tar | 3d8502bbec3428de38a3f5f3c4d71edbcdc26752e6bbc9e7a2dcf01b75fa6f67 |
| completion-evidence.tar | 3daaa902bfbcb1baada7831246dae33d6fe8a7bc75e8b0b5b3f5ef2c87174356 |
| matched-scope-evidence.tar | a00f4b5d249a375ce72b05ef8dc3e75fec669820825b6378607c3b3336ad8643 |
| scope-validation-evidence.tar | e18be5a946a2dd914ec7c39c414fd1ce43109e65839f57b45ae87f1c7692133c |
| trace-v2-evidence.tar | 7a6ae8630a8b9c0b56edf62dd3aa4f5d28fdbd01b035f92f97d468655ccf372a |
| source-v3.tar（正式计时源码） | 44fe7988c4cd766c829a4e03510370339e9ad31f298dc87f4e564eedc02e0bc2 |

这些包均已下载并本地校验，不再是先前仅 console-observed 的状态。远端路径为
`/data/codex-kda-c32-replay-20261204/`。`named-v3/profiles-matched-scope/` 保留最终计时；首轮 `named-v3/profiles-chip15/` 保留
原始 op_summary CSV、八项 JSON、逐行 before/after 占用、完整 log。
`named-v3/replay-build/sha256.txt` 中五对象和 shim 当前校验全部 OK：

| 对象 | SHA256 |
| --- | --- |
| full.o | 8e1f98916052d2c4bb1ab4ef0a883b952531fc4a4c41b8afa661bbb44901559b |
| ho.o | 62dd820cba59239356e6f482e077ead3f8da252d2f74f3e5e519b71031f4b21e |
| h.o | e919f28379b5b3b0675564ff1f5be71fcb0bffc1bc4bdbc6e5e40fabb8e589b0 |
| prepare.o | fd473e99e400fcb4b9bde384265abc0dc847cbadd6655cfb78a7ead840b7d000 |
| capture.o | bd280598d71a9caae2e16655d82a71e91b629a753be7fe08782a95f5dd40956c |

C64 配置按实际输入 BF16 q/k/v、FP32 g/beta 选择 Prepare `9a5c7ba...`，其
对象 SHA256=d5476d17af8dfffebd65520dc7d7a1550175ad6575045d04c3d68113b6fe74ab；
H 单一对象 SHA256=2f86141800c2ac02978043f80fcd9ca1e356d5807909d3e74bb07c6cc10e329d，
Finalize 单一对象 SHA256=326622454f1c6ae92918922d877f6de1a0a97b4c4f6cd454454dd9563ef2b67e。
`c64-resolved-artifacts.json` 保存首个匹配 vendor 层和所有后备层、dtype/config 映射。
另以 strace 的 open/openat 审计实际文件读取，确认三对象均来自首层 d67db834...，
与上列路径/哈希相符，见原始 `c64-open-files.log`。该单次加载审计使用同机空闲、
健康的 Phy-ID13，仅核对路径；其含 strace 的 wall 不参与任何性能比值，正式数据
仍全部来自 Phy-ID15。

## 无 trace 完整 Task Duration

正确性调用开启最终 state 导出；下表正式计时的 C32/C64 均关闭可选末态导出，
与原 attention-only C64 基线保持一致，真实逐 chunk state 更新仍保留。首轮
profiles-chip15 的 C32 曾开导出而 C64 关闭，该轮留作历史诊断，未用作下表。
补测只修正参数口径，未重编对象、未改数学；精度复用同 seed、未变输入生成器及
既有逐位/FP64记录。两轮变化还包含运行波动，不能全归因于关闭末态导出。
另以同一进程遍历八case核验计时范围：关闭导出后的 FULL/HO 输出逐位等于开启
导出的 FULL 正确性基准，八项均通过。scope-validation 包保留断言与逐项 JSON。

单位 us，中位数。每模式预热2、采样5，调用顺序 FULL→HO→H→P+capture→FULL，
两次 FULL 均有5样本，关键 H4 dense/H8 varlen 包含 A/B/A。C64 另预热2、采样5，
逐次将 Prepare/H/Finalize 三任务求和再取中位数，未将三个中位数直接相加。
`final-eight-results.json` 保留所有样本、min/max、两次 FULL、增量及比值；wall 在
各 case 原 JSON 单列，不作为性能判定。
仓内另存[八项汇总](evidence/replay-h-final-eight.json)及
[trace汇总](evidence/replay-h-trace-summary.json)，原始CSV/二进制仍在上述证据目录。

| H/T/路径 | FULL | HO | H核心 | P+capture | C64完整 | C64 H | C64/FULL | C64/H核心 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4/16K/dense | 2119.458 | 2013.060 | 1952.581 | 1722.266 | 2402.632 | 1881.282 | 1.1336 | 1.2305 |
| 4/128K/dense | 16877.543 | 16365.533 | 15849.563 | 13989.961 | 19737.205 | 15629.687 | 1.1694 | 1.2453 |
| 4/16K/varlen | 1801.864 | 1736.105 | 1569.889 | 2116.478 | 2032.919 | 1511.670 | 1.1282 | 1.2949 |
| 4/128K/varlen | 14886.103 | 14099.478 | 12837.244 | 17397.933 | 16730.946 | 12624.468 | 1.1239 | 1.3033 |
| 8/16K/dense | 2956.201 | 2842.303 | 2571.528 | 3488.791 | 3032.341 | 1960.361 | 1.0258 | 1.1792 |
| 8/128K/dense | 23863.663 | 22787.565 | 20741.705 | 27913.682 | 23902.942 | 15773.505 | 1.0016 | 1.1524 |
| 8/16K/varlen | 2599.688 | 2528.630 | 2269.694 | 3050.779 | 2828.004 | 1751.365 | 1.0878 | 1.2460 |
| 8/128K/varlen | 20708.206 | 20017.560 | 18309.214 | 24322.654 | 22103.678 | 13967.841 | 1.0674 | 1.2072 |

每次 FULL/HO/H/P 调用均为一个 task/一个 launch。CSV 精确匹配 kernel 名，
FULL 共15条（含正确性1、两轮各2预热+5样本），HO/H/P 各8条；没有把 `_ho`
算入 `_h`。所有完整 T 因子地址唯一，最大 H8/T128K 分配 973078528B、有效写入
960495616B，未循环回放同一短环。P+capture 包括 UB/GM 捕获 DMA、保留 idle
consumer 和初始化，不能解释为纯 P 服务率，不能加到 H 或用来预测最终融合。
这里的显存字节为 tensor 申请/逻辑 storage 范围，不是 allocator 保留显存峰值。
回放全 T 因子流与 FULL 小 ring 的 cache/访问环境也不同，因此 FULL−HO 不是纯
Prepare 贡献。H-only 保留 idle producer 物理组；H8varlen 为10个 consumer 对
C64 H20组，H4varlen为8对12。该 H 不是所有重分核方案或A3的硬下界。

| 路径 | C32 Block/Mix | consumer | C64 H Block/Mix |
| --- | --- | --- | --- |
| H4 dense | 16/32 | 8组，各V64；另8组producer | 4/8 |
| H8 dense | 16/32 | 8组，各V128；另8组producer | 8/16 |
| H4 varlen | 16/32 | 8组，各V128，固定常驻任务队列 | 12/24 |
| H8 varlen | 20/40 | 10组，各V128，固定常驻任务队列 | 20/40 |

FULL−HO 是去在线 P 后竞争/等待/调度的整体增量；HO−H 同样是输出分支整体增量。
H4 长 dense 分别为512.010/515.970us，共1027.980us；H8 长 varlen 为
690.646/1708.346us。不能称纯 P/O 指令时间。在固定当前映射、GM桥与helper组织的
反事实下，即使两端免费，八项 H 核心仍需额外1.38–1.56×提速才进入C64完整/1.8预算。

## 数值验证

最终具名五模式：H1/H4 × 2/3/5/9 chunks、随机非零初态，八小例通过；目标八项
FULL/CAPTURE/HO 输出逐位一致，FULL/HO/H 末态逐位一致，P 的全序列因子字节
逐位等于 FULL 捕获。每个 kernel 每次都重新初始化 state，未跨 launch 继承末态。

| H/T/路径 | 输出 NRMSE | 输出 maxabs | 末态 NRMSE | 末态 maxabs |
| --- | ---: | ---: | ---: | ---: |
| 4/16K/dense | .0041358994 | 3.19017e-5 | .0034344236 | 3.17370e-4 |
| 4/128K/dense | .0042283252 | 3.58376e-5 | .0035598510 | 4.01289e-4 |
| 4/16K/varlen | .0041354991 | 3.19017e-5 | .0034029991 | 3.54407e-4 |
| 4/128K/varlen | .0042281937 | 3.58376e-5 | .0035522020 | 4.76213e-4 |
| 8/16K/dense | .0042089812 | 3.31670e-5 | .0035707516 | 6.03805e-4 |
| 8/128K/dense | .0041404070 | 5.40478e-5 | .0034111322 | 3.63309e-4 |
| 8/16K/varlen | .0042084926 | 3.30966e-5 | .0035463483 | 6.03805e-4 |
| 8/128K/varlen | .0041403818 | 5.40478e-5 | .0034213828 | 4.42728e-4 |

全部实际输出/末态 nonfinite=0。正式阈值未定义，不自行增加或放宽阈值。
原两项 quartet 末态错误 host reshape 数字已废弃；上述来自修正 V64+V64 拼接后
单独重跑的 `corrected-quartet-t16/t128.json`，不是 kernel 数值失败。

## 独立 GM 稀疏 trace

H4采用 `completion-trace/`，H8采用修正的 `trace-v2/`；其短例和目标长例均先对无
trace FULL 逐位核验输出/末态，HO/H亦通过。4个采样chunk=8/128/512/2048；V2每个
(seq,head,group,lane)另记录本地task起止。trace尾区按128B段对齐，bypass仅用每段前32B，每记录
1024B，与因子和 mutable ring 无交集。不改变 tensor UB/L1/L0 分配；标量局部变量
可能影响编译器代码/栈。V2 H8变长尾区分配7372800B，解码断言72个consumer task和
216个consumer采样记录齐全。初版 trace 少head维，会覆盖H8部分pair同seq内第二head，
其最慢组排行废弃；H4每组只处理一个head且24个task/96个采样齐全，可保留。
没有使用旧输出损坏的 trace。关闭 trace 宏重编的 audit-full.o 与正式 full.o
SHA256逐字节相同（8e1f9891...），可选诊断未改变本次非trace FULL机器码。

所有数值是 GetSystemCycle 本地 uint32 模差 tick，未跨核求差、未转换为 busy。
最慢 consumer 按同一 lane 各 sequence 的 task elapsed 之和选取，未以未校准的跨核
绝对时间判断最后完工者；这些时长不能
与其他 lane 或 Task Duration 再相加。正式计时仍用无 trace 版本。诊断同进程
FULL wall/无trace FULL wall 约1.0461（H4长dense）、1.0278（V2 H8长varlen），包含
插桩和调度波动，不能把比例当纯采样指令开销。H4 trace计时双方均开启末态导出；
V2 H8双方均关闭导出，正确性快照均开启。长case采样点不是最后chunk，不进入导出分支。

最慢消费者的 H-only 局部均值：

| case/group | AIC D投影含state装载/完成 | AIC Ccorr/MA汇合调用 | AIC Y含装载/完成 | AIC Delta完成 | AIC state等待调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H4长dense/g1 | 32.50 | 51.75 | 18.75 | 23.50 | 63.75 |
| H8长varlen/g1 | 46.00 | 66.57 | 27.14 | 36.00 | 97.00 |

| case/group/AIV | D等待调用 | D装载→Ccorr真实GM完成 | Delta等待调用 | Delta wait发射后→state真实GM完成 | 其中稀疏完成fence等待 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H4长dense/g1/AIV0 | 79.50 | 21.25 | 74.25 | 32.75 | 20.75 |
| H4长dense/g1/AIV1 | 79.25 | 22.25 | 73.25 | 33.25 | 21.75 |
| H8长varlen/g1/AIV0 | 113.57 | 33.57 | 96.71 | 59.43 | 39.71 |
| H8长varlen/g1/AIV1 | 111.71 | 34.00 | 96.57 | 60.00 | 40.57 |

AIC helper 返回前原有 PIPE_ALL，D/Y/Delta 的完成区间含其装载、MMAD、Fixpipe
及等待，绝非纯 Cube/FIX busy。AIV Ccorr 后原有 MTE3_S，确实完成到标量时钟。
AIV UpdateState64 返回、MTE3_V 返回后的标量时间戳只能标注发射位置，不能叫
state 完成；因此此版本仅在4采样点复用已经空闲的 MTE3_S event0，记录真实 GM
完成，并单列该 fence。`state_store_issue_to_StateReady_issue` 含这个诊断 fence，
不能称通知成本。原 `sparse-trace/` 未加该 fence 的 state-store 数字只代表发射，
不得沿用其旧 decoder 的“complete”标签。完整原始字段与边界在源码和 decoded JSON。

没有在线 P 的 H-only 中仍有明显 Ccorr 汇合和 state 递推等待。AIV 的 Delta 等待
包含上游整链；AIC state等待与 AIV 更新是重叠观察，不能相加。S7 发射约10–16tick
不能代表完成所需的H4约33tick、V2 H8约59–60tick，后者还含Delta GM接收和state GM写回。

## 下一步建议（未实施）

这一步没有实现 A5 四 chunk 动态角色流水。V2 仍按当前 helper 完成等待和
PIPE_ALL 保留逐 chunk 递推，回放只是将已有计算链拆清，不能机械删除这些屏障。
A5 与 V2 的链拓扑接近，数值路径并不完全一致：arch35 matmul.h 的
`copy_l0c_to_ub_kds1` 用 `copy_l0c_to_ub_bf16` 把 D 写成 BF16 UB；V2 的
ProjectState32 将 FP32 D 写入 GM。第一步刻意保留 V2 的 FP32 D 断点，没有宣称
D dtype/舍入已经与 A5 对齐，也没有生产独立 W/U/H/Vnew 全序列接口。

优先对 consumer 的 D→Ccorr→Y 和 Delta→BF16 state→下一D 的交接/布局闭环做
结构评审，而非继续只隐藏两端或优化标量 Cast 发射。当前 state 已在私有 UB 跨
chunk 常驻，Y 已在 L1，E 已在 L0C，不能把已有驻留当新方案。保持原数值断点。

现 V128 每 head/chunk 四条必要 GM桥的逻辑请求量（写+读）为 D32KiB、Ccorr16KiB、
Delta128KiB、state64KiB，合240KiB，不含因子、输出、初始化及末态导出；V64
consumer 为120KiB，两 consumer/head 又合240KiB。它不是实测 HBM流量，L2可能命中。
这解释分片主要改变并行粒度/队列，而非自然删除这些字节。下一设计需要明确究竟
减少哪一条请求或在哪个已完成块真正启动下一消费者，之后再决定是否移植。

C64独立 H 不能作为同算式纯 H 下界：其 W/U 由 Prepare 先生成，H 中两个 GEMM；
V2 H 核心保留 D、M@Ccorr、Delta 三个 GEMM 和原 BF16 断点。按每64 token计算，
仅这些 GEMM 的 MAC量 V2多12.5%，递推/交接次数也不同。H4长 H/C64H约1.014
与H8长dense约1.315，不能把差额全归同步或概括成同一映射问题；表中实际映射
已分别列出。没有据此启动 W/U 重排或重复旧失败方案。

## 复现入口

1. source 目标 CANN，私有源码目录运行 `bash tests/compile/build_c32_replay.sh`；
   正式既有数据应复用 source-v3.tar 与相应对象，先核对哈希再决定是否重建。
2. `C32_REPLAY_SMALL_ONLY=1 REPLAY_PYTHON=<venv>/bin/python bash tests/compile/run_c32_replay_matrix.sh`。
3. `tests/profile_chunk_kda_c32_replay.py --output <dir> --reference-dir <reference> --card 7 --chip 1`，
   配合 `ASCEND_RT_VISIBLE_DEVICES=15`。raw application 每模式 warm2/repeat5。
4. 本地 `summarize_chunk_kda_c32_replay.py <profiles>` 精确匹配并核对映射，
   `report_chunk_kda_c32_replay.py <evidence-root>` 校验归档并合入修正精度记录。
5. trace 独立编译 `build_c32_replay_trace.sh`；harness 用 `--trace-directory <trace-build>`，
   随后 `summarize_chunk_kda_c32_replay_trace.py <trace-result.json>` 解码。

默认/C64/CP未修改；没有推送或发布。第一步在此收束，第二步只提出建议。
