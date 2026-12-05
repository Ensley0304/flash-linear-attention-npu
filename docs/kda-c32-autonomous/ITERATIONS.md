# 自主 A3 优化账

目标保持 active：八项各自 C64 完整 P/H/F / C32 FULL ≥1.8；1.5 仅为里程碑。

## 环境与基线（2026-12-05）

本地树 `codex/kda-c32-autonomous-a3` 起点 a8e678388ee504b416cab2ebb86614a7da038928，干净。
A3 公钥身份 localhost.localdomain/root，初始目录 /root。私有目录为
`/data/codex-kda-c32-autonomous-a3-20261205`，CANN9.3.0.P009，Python3.12.16，
torch2.10.0+cpu、torch_npu2.10.0，现场 SoC Ascend910_9362。未修改共享环境。
新 venv 只读引用旧 output-lag site-packages；运行时 C64 模块及映射动态库记录在验证 JSON。

源由完整 archive 传输后用远端任务分支 index 核对。初次传输未结束即解包导致 EOF，
等待传输完成后重新完整解包；基线构建在成功解包和 Git 核对后执行。

首个 h4-t16384-dense 的 fresh CPU FP64/原 mixed attention 通过，poison 重跑输出/末态
逐 uint8 一致、全部有限。辅助 FP32 末态精度仍单列，不宣称接口通过。

首次两次 msprof 退出0但没有有效数据。plog 明确显示文件系统 available volume=0，
`df -h /data` 为100%；不算性能证据。后续只在独立 `/tmp/codex-kda-c32-autonomous-a3-20261205`
tmpfs 采集，原始证据及时转存本地。未删除历史或他人文件。

## S2 pack batch：候选、自审与回退

工作流位置：06，不改变 Stage、数学或资源设计。CANNBot 未实际执行，不声称 workflow complete。
依据：当前 SolveScore32 热循环对32列逐列 Mul，同一 upper-mask 对两张 score 分别 Duplicate。
候选把两个相隔4096B的 mask 写合成 repeat=2/stride=128 blocks；把32列乘同一个
FP32 negativeBeta 合成 mask32/repeat32 的 Mul，dst/src0 repeat stride=4 blocks、src1=0。
数据范围与逐元素 FP32 运算完全相同，逆矩阵31步 MulAddDst、全部 cast/同步不变。
总 UB180KiB、L1/L0和GM workspace、slot所有者/代际及 ready/free 闭环均不变。
所有repeat≤32、stride≤128，32B对齐；两张score和各列地址不相交。

可达性：只缩短 Prepare 的 S2 发射开销，不预期单独达到1.8；必须由 FULL A/B/A证明收益，
不能把指令数下降当完整耗时收益。优先 H4短dense、H8长dense；通过才扩大到八项。
开关 `KDA_C32_SOLVE_PACK_BATCH` 默认false，私有构建使用 `--solve-pack-batch --variant-tag s2pack`。
候选比准确新编baseline逐uint8检查输出/末态，再 fresh 原CPU FP64/mixed。
无收益则不进入选择表；恢复 `baseline-build` 和原 cases.json，即为准确回退。

测试工具增加同一输入/context A/B/A、独立 entry tag 和 C64 映射库SHA；
`profile_one.py` 必须拿到唯一实际CSV，否则退出失败，避免重现空profiler成功的误判。
阶段05正式ATK、完整八项和最终公开适配仍待最终候选，不把直接比较器称作ATK task。

结果：H4短dense baseline/candidate/bracket=2011.120/2014.100/2014.120µs；
H8短dense=2593.568/2598.148/2594.208µs。两项原FP64/mixed与输出/末态uint8均通过，
但FULL无可信净收益，不采用。PipeUtilization显示AIV vec/scalar下降，未兑现关键路径收益。
本地raw包 `outputs/kda-c32-autonomous/round-s2pack/s2pack-evidence.tar.gz`（483070B）
含原始CSV、PID归属、精度JSON、源码/对象构建清单。C64实际映射旧output-lag OPP库SHA已记录。

## 精确前缀修复 V1

见 EXACT-REPAIR-DESIGN.md；新增私有完整一次launch，实现在线Prepare→分段推测→各波次精确修复。
Prepare全T保存实际29KiB因子，无CPU预计算或计时外上传。当前只验证dense，不宣称varlen适配。
checkpoint为1/2/4/8/16/32/64/128/256共9处；Xor逐16bit、int16→FP32→Abs正和归约，
严格检测每个bit，包括±0；双方AIV报告后AIC统一决定，各处有真DMA/FIX退休与完整回退。

H4/T16384 dense原CPU FP64与原mixed attention通过，输出/末态与准确选择逐uint8一致；
两次不同poison也一致。修复多在16/32/64 chunk重合，有完整段重算回退。该次启动前观测到
外部PID，后续检查其已结束，但没有完整逐PID时窗，因此wall数据不计性能证据。
已修正新driver：NPU上下文打开之前必须强制空卡断言。

H4/T131072 dense在guarded profiler中输出/末态逐uint8通过，未重跑该长例CPU。
candidate正式5样本µs=26898.422/26886.982/26908.922/26875.403/26882.023，median26886.982；
baseline前后中位约15357.254/15358.273。明显回退，不采用。
head0四个后段均在前256chunk没有逐bit重合而完整重算；head1为8–16，head2为32，head3为64–128。
独立trace候选保留逐group同核stage端点；该trace行只说明全局Prepare、推测和四个修复波次
各自真实完成，不能把不同核时钟相减或trace性能当trace-off速度。
全部FULL阶段都有完整代码与实测，失败归因为精确匹配条件触发长修复，而非仅组件估算。

恢复：准确生产kernel默认未变；cases.json未改，最优仍baseline-build。所有repair均opt-in。
当前准备进一步CPU检验新的W/U数值组织；不能沿用旧分配律的0.465失败作笼统否决，
必须隔离当前实际因子和W非零态投影。尚无新W/U精度或速度结论。
当前A3全部16芯片出现外部任务，强制空卡检查已挡住新launch，未中断其他作业。

## W/U CPU实因子隔离：新的正证据，尚无NPU候选

A3空卡恢复后，重新执行完整repair并导出本窗口H4/T16384 dense原输入/真实NPU因子；
另只读使用B0已有32及4096chunk因子资产（B0非零初态为额外场景，独立标记，不替代八项）。
analyze_wu.py原式CPU模拟与本窗口NPU准确输出NRMSE3.90e-5，说明当前字段/数学链对齐。
H4短dense：BF16 W/U重排的原FP64 NRMSE0.0042066，FP32 W0.0038637，双BF16 W0.0038636，
均通过原mixed；B0长4096chunk原FP64约0.004352/0.004012/0.004012，也均通过原mixed。
此前0.4655不能直接外推为数学重排的必然失败。这些是CPU实际因子模拟，**不是NPU W/U精度通过**。
结果JSON已提交evidence/round-01；真实输入/因子context保留本地outputs和A3私有tmpfs。
首轮B0 CPU模拟漏取其非零初态，已纠正并以v2报告为准；不把v1误差用于结论。

下一步：用当前真实因子隔离NPU U/W及非零态W@H，优先标准ND FP32 Fixpipe，
跳过旧有问题的L1→L0C初值装载；证明beta metadata生命周期与W符号/布局后，
再整合在线FULL、原CPU/mixed和完整性能。不要从旧错误实现继续堆优化。
阶段03需先登记新的Ccorr舍入变化与FP32/双BF16 W候选；旧生产路线始终可回退。

## 第二轮：W/U数值链已修复，FULL供给成本尚不合算

详细同步、数值与生命周期见WU-REVISIT-DESIGN.md。真实U/W/非零态投影probe的
zero/random/basis各640 job通过；全FP32 dot标准误差上界及BF16边界检查均通过。
在线P12 W/U V3通过七个短边界、poison、非零态及H8短dense原CPU FP64/mixed，
FP64 NRMSE=0.00432235454。旧0.465失败确属实现问题，不能概括为数学不可能。
但完整单launch为2977.920µs，原P12控制前后2424.148/2422.268µs，**不采用**。

V3曾修复跨核通知复用错误：未来score dummy提前满足WU输入join，2-chunk即暴露。
独立6/7输入及8/9结果域修复；非owner在等待未来FREE前先发布当前dummy信用。
V4 AIC显式FIX_S退休后发布完成epoch，AIV无需等待WU结果，七边界和原模型重新通过。
physical12两次性能因外部任务拒绝；未从作废数据取收益。
physical14同session/输入/context空卡A/B/A：V4=2931.262µs，控制2461.791/2463.911µs，
C64完整3019.060µs。V5只改score-order0，原精度和对V4逐uint8通过，
FULL2991.660µs，控制2509.270/2508.890µs。都慢于控制，不修改cases.json。
V5导入阶段外部任务结束后才计量，完整测量窗及±2s无foreign；明细guard保留。

S0独立精确批处理通过H8短dense原FP64/mixed及相对G5输出/末态uint8。
Task中位G5前/候选/G5后=2544.631/2490.309/2548.231µs，约2.2%收益；
C64完整3032.080µs，倍率1.21755。仅一项/一个方向，尚不采用，八项目标仍未达到。

计量工具补充：导入torch后、打开NPU context前再次实时检查占用，允许有界空卡等待。
记录全部warmup、baseline前后、candidate及C64在同一完整measurement_windows，
依已有guard的±2s规则判干扰；新采集目录不得含既有CSV。数学输入/FP64/原mixed未改变。
纯性能skip-fp64结果始终precision_pass=null，不冒充精度通过。

原始摘要、对象SHA、CSV与PID见evidence/round-02/manifest.json。
完整source snapshots/对象在本地ignored outputs/round-wu-v3及round-wu-v4-v5归档；
后者归档SHA256=54cb8e13bd4cc944f24c4b5cacb2ff2b56dc289426225e8f16949a2080ed2070。
三个V4/V5构建的source snapshots和对象SHA已全部复核。未执行正式ATK或八项最终验收。

## 双摘要实际因子CPU可行性重检

新增analyze_cp.py保留原NPU因子及相应D/Delta BF16边界。PR1493式首段真输出给seed1，
中间段从I/0分别跑F/G两摘要，串行合并seed，后段replay；不做固定长度截断或因子替换。
H4/T16384六段，seed及replay相对顺序CPU模拟逐bit一致，原FP64/mixed通过，
NRMSE0.00419428946；顺序模拟对NPU NRMSE3.90e-5。
这是CPU模型证据，非NPU候选、非性能证据。下一步检查本窗口真实长例弱遗忘head，
再决定完整单launch构建；不能从强遗忘短例外推正确性或倍率。

随后补做本窗口真实H4/T131072六段：对顺序CPU seed/replay仍逐bit一致，
原FP64 NRMSE0.00433832209/mixed通过；顺序CPU对NPU NRMSE0.0002664479。
额外H4短dense g-=8弱gate明确model_case=false，seed NRMSE约0.0062，
replay对原FP64约0.00594407914，原mixed仍通过。弱例非逐bit等价，不隐去误差。
CP-ACTUAL-DESIGN.md登记完整NPU实现的资源/phase/数值/回退；当前尚无NPU CP结果。

V6整块beta搬运七边界和H8原模型均对V4逐uint8并fresh原mixed通过；
性能因EP16 foreign落入measurement_windows±2s拒绝。完整V6归档SHA256
f205d7b21746c575980fed54eb0ae94e4d74c86776c82d2b299e0994ca681888。
本轮所有候选仍opt-in，默认选择表和原CPU/mixed规则未改。
