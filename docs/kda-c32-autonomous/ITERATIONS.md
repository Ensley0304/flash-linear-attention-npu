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

## 完整双摘要 NPU 原型 V1→V2

已经完整实现单MIX launch在线Prepare→首段真输出/中段F/G→seed合并→后段replay，
不是只实现组件。H4/S6的summary/replay各20组，符合PR1493每phase仅S−1段的映射。
中段F/G不算E和output，F不读V，首段没有F0或重放，末段没有摘要。
先限定私有dense H4；未适配的H8/varlen与默认生产选择表均保留原G5。

V1最小192-token例在merge报507015，PC+0x3d34，L0A读写冲突；未重置卡/服务。
V2仅把merge的raw事件0改为TPipe分配/释放，随后192/3072token边界和H4短/长dense
fresh原CPU FP64/mixed、poison、finite全部通过。原两模型输出/末态相对G5逐uint8通过。
merge最后乘积另按FP64 dot及标准FP32累计误差界，seed舍入逐uint8通过。
原strict FP32末态mixed仍单列，未伪报完整导出接口通过。

wall短约2.23ms、长约15.34ms仅作诊断。首次msprof因foreign拒绝，未得到可接受Task倍率。
原始证据evidence/round-03；完整对象/源码snapshot与采集包在本地outputs/round-cp-v1/v2。
V2包SHA256=ca5e77514d1bc1ddef67ebd5cf2acb63d844d45e30cdf28e58829cd06cc302b1。
长/弱真实context另收本地real-context-long-weak.tar.gz，SHA256
6a28b99d1d5d85524e64ed67c70bb6b266e19e1c8cfff1351d23395170a90235，避免外部重启丢失。

V3阶段端点诊断及V4原G5下一输入槽预取详见CP-ACTUAL-DESIGN；当前仅完成构建，
V3等待外部EP16释放卡，V4还未NPU执行。没有将预取或F归零猜想宣称已获益。
目标仍active，八项1.8×未完成，继续自主推进。

V3已采回同核周期：短30991.5/47823/1440/25481，长213429/352190/1440/188733，
分别为Prepare/summary/merge/replay。摘要及replay约70%，merge很小。
真实NPU长F慢head0/3仍有subnormal，未实施“F必早归零”剪枝。

V4预取96chunk及原短模型对CP2逐uint8、fresh原CPU/mixed通过。physical15同context
V2/V4/V2 Task中位2093.120/2022.480/2094.380µs，约3.5%改善；
完整C64=2401.780µs，C64/V4=1.18754。PID guard通过，无反向/全八项，不采用。
V3/V4完整归档SHA256=3f2d47b95f1c496518e346c3c6a6c445c8398e7c7e56de62c8d238f023a1f254。
继续从状态递推本身寻找结构变化；新的仿射状态map仅开始真实因子CPU可行性，未有NPU实现。

状态map CPU新线：F=diag(gamma)-Kres^T W、B=Kres^T BF16(U)，
Hnext=BF16(F H+B)，attention保留W/U的Y/O。短/长map_bf16 NRMSE0.00416578/0.00429651，
map_dual0.00414769/0.00424238，fresh原mixed通过。弱gate+非零态额外例也通过；
非零BF16初始化与baseline不可比字段已修正，以v2为准；旧v1仅初步CPU实验，不混入NPU证据。
三份v2 self source SHA与当前analyzer实际bytes一致，见round-04-state-map。
这些仍CPU，不是新完整NPU路线。设计见STATE-MAP-DESIGN.md。
新分量F/B/状态投影probe已编译（349175b0...），首测20random等待空卡，尚无NPU通过结论。
准备完整在线路线前必须继续严格dot/对角/舍入/poison诊断，不从CPU正结果推算速度。

新state-map分量随后通过20random首测及6×640job（BF16/dual各random/zero/basis），
三项FP32标准dot界、F对角与符号、hi/lo RNE、state自身RNE、poison/finite全过。
它的W/U由CPU实因子生成后上传，严格仅新F/B与状态原语，不是完整forward或性能证据。
完整source/object/raw包SHA256=dbb84d21102f5b15b1582c10b48dc7fc5b0f521e3d79add705ba37ada78cd22d。
官方ACL实际属性核20/20/40，cap JSON与分量结果在round-04；不会假设24Cube能解决吞吐。
下一步三phase完整在线单launch原型、再流式池，设计和风险已写STATE-MAP-DESIGN。
默认最优G5仍未改变；真实goal active，不因这3840个分量通过就标为完成。

## 完整 State-map 三阶段前向

新增私有单MIX、14参完整入口及build/validate/profile/product-audit工具；每次launch从原始
输入在线Prepare，随后生成全T W/U/F/B并递推输出，不上传CPU产品，不修改默认G5路由。
V1单chunk挂起，核实SDK TPipe预占3个M_MTE1，加slots5已满，额外map第9次分配错误；
只终止已核ownPID。V2将额外退休改M_S后32/672token及H4短模型fresh原FP64/mixed过，
原模型NRMSE0.00416574222，首8+末20job实际在线产品通过标准dot/舍入误差界。
阶段trace为32791/44132/172588 cycles，仅定位，state/O占约69%，无Task倍率。

V3改B为BF16，用I×B初始化L0C再F×H，直接Fix新态。672token/H4短原精度、poison/finite、
在线产品审计均过，模型NRMSE0.00422659478。一次同context V2/V3/V2 profiler因foreign落在
±2秒窗口整次拒绝，不将诊断墙钟当收益。原始JSON/CSV/guard/object/source SHA在round-05。
完整source/object/profile包SHA256=3b8e9f2b5f3987e3c189a3fd60da49b032d154a002fe41a56c2a884be736d4f2。

V4完整低秩结构：R=BF16(gamma H+Kres^T BF16(U))，
Hnext=BF16(R−Kres^T BF16(W H))。CPU真实因子短/长/弱+非零初态原mixed过。
NPU单chunk已原精度通过并对G5逐uint8，首次672token poison失败，后续正在定位；
没有接受V4完整模型/性能，也没有从此否决尚未接入的四槽流水。

随后V4单chunk对G5逐uint8通过，V4/V5多chunk失败诊断的W/U/B/负K仍严格通过。
V5只加D cast→Y的Vector barrier仍失败；V6只增加新态FIX_MTE2依赖保护下一次AIC状态读，
672token和H4短模型fresh原CPU/mixed、poison/finite恢复通过，NRMSE0.00423541463。
低秩Y/D-ready早于state Fix，不能像原consumer一样靠晚Y-ready保护下一MTE2。
V4/V5失败包SHA256分别2a5685428218dffde0bc842e441f75be474016b2bdeaf76911a8b47c94a32fbe、
6e791ef82754a12c9f641454576842391d145e2e4fe352f8c497f0d72c7e5705，包含实际失败张量。

V6同context V3/V6/V3 Task中位4137.340/3617.020/4134.400µs，PID guard通过；
完整C64三task逐调用和2408.940µs，倍率0.666001，仍慢，不采用。仅单项/单方向。
phase cycles V6=31845.5/43638/110514，V3=31622/43233/136519；供给并未明显改善。
完整V6 source/object/profile/context包SHA256=b081ab25fff32012c1db85d27a7c90accd5d29139a0d0a92cc5af55a47c9e3e9。
下一步完整owned producer四槽流式，默认G5和目标active不变。

## 完整四槽 State-map rank 流水 V1 / value-band V2

已完整实现原始输入→Prepare/Solve/W/U/B→递推/O的单MIX流水，P16/H4和P12/H8。
独立消费者scratch、四槽FREE/read retirement、owner/peer预发两轮join、Cube FIX_S发布Solve均闭合。
V1边界32/672token、H4短原模型、H8的1536token及短原模型原CPU/mixed、poison/finite通过，
H4对三阶段V6输出/末态逐uint8。H4/H8 NRMSE分别0.00423541463/0.00439208623。
两模型最终resident产品严格dot界、negative K逐uint8通过；compact保留真实输出与输入hash，
再次离线产品审计通过。辅助FP32末态旧strict失败仍单列，没冒称全接口通过。

V2只做H4 value列64×2分片，改P12/8消费者，FREE收齐全部band。精度通过且完整模型输出/
末态hash与V1相同；有效Task V1/V2/V1=2690.546/2800.444/2693.387µs，C64=2388.513，
V2倍率0.852905，反而更慢。H8有效Task G5/V1/G5=2541.269/3235.035/2539.929µs，
C64=3011.720，V1倍率0.930970。均PID guard过、单方向、慢于G5，不采用。

首次physical14内置Fill在候选启动前507018/open so failed；不是新kernel故障。
保留own plog，计时外`--host-poison`复制同样workspace poison/NaN后复测成功，未放宽精度。
完整包SHA256=dd7aef76e1b28db32fb87c1173e8bf9f3ab6509d65269fbed250f397d17e45fa，
原JSON/CSV/guard在round-06，详细设计与实测STATE-MAP-POOL-PLAN末节。

下一方向为F状态直接驻留L1，公开Fixpipe接口及9.3/2201实现确认支持float→BF16、NZ、32B步长。
新的两步状态+立即投影probe已编译，正在等空卡验证；只是组件，未宣称完整路线或速度。
设计STATE-MAP-RESIDENT-DESIGN。八项1.8×仍未达到，goal保持active。

## Native original-Y resident FULL (round-08)

V2 full online Gamma/Y/state-L1 implementation passes H4/H8 short original FP64/mixed;
V3 H4 split64 is exact but no gain. V4 H8 full Y Fix is exact and fresh original
precision passes. Same-context guarded forward/reverse C64/C32=1.518..1.531x on H8
short dense, a single-row 1.5 milestone only. Full raw receipts and CSV in round-08;
archive SHA dcaaf939e6f7069b265c464d876f043ec8851d3e6fbc3a1efd6bdca1241b4dea.
V1's wrong D-scratch operand was hidden by zero initial H for one chunk; fixed inV2,
and that V1 result is not accepted. Diagnostics V5 show large factor/Gamma/solve/Corr
waits with little producer free-lease wait. Next variable: generate eight packed NZ
Gamma diagonal fractals with supported Gather; Scatter is unsupported on installed
SDK dav-c220 and was rejected before implementation. Eight-row1.8 remains active.


## Packed Gamma controls (round-09)

V6单向guard过的完整C64/C32=1.655374，原FP64/mixed、poison/finite、strict V4字节和实际packed Gamma audit过。V7 strided V无净收益。V8 merged-ready精度过，首轮性能因foreign PID拒绝，不报倍率。详round-09原始回执，下一优先双head交错完整闭环设计。

## 完整双 head 与原始 V 搬运 (round-10)

完整 Pair V1、提前本head下一chunk的波前V2、V64两state波前V3均实现，H8短原CPU
FP64/mixed、poison/finite、strict驻留字节过；H4 V1也过。完整 Task H8分别
2491.730/2050.999/1921.222µs，驻留约1836µs，均无净收益。原始V由producer在线打包
的V9精度/strict/真实V审计过，但Task1949.321µs，也不采用。不能把半套组件当FULL，
以上均是包含Prepare/Solve/Gamma/Y/H/O的真单launch。旧PMU模式原始证据保留在round-10。

## 任务只计时与统一三段 cu (round-11)

发现 msprof ai-core 默认on，旧脚本指定PipeUtilization；新profile_state_map显式
task-time=l0/ai-core=off并保存配置和guard源码SHA，未削弱原PID前后各2秒规则。
同V6对象H8短新口径正反向完整倍率1.656427..1.659583，guard均过。
统一V10真正实现raw参数13的cu读取、每序列零状态和可选末态导出，奇数chunk边界
cu=[0,32,96,224]及原三段H8短精度过；dense严格等于V6。完整构建七个对象/精确源码
在归档 edf5addbf607bd0b39ca1a5e930b379f4cb503a525fe7d8930e61e1393fa894f。

## 全八项 fresh 精度、正向性能与生产批处理 (round-12)

统一V10全八项原CPU FP64/mixed attention及poison/finite通过，辅助FP32末态strict
失败单列。全部八项有效task-only正向完整倍率依cases顺序：
1.330140/1.119439/1.388693/1.148312/1.662793/1.520219/1.625944/1.278566。
H4短cu前两次有真实外部forkserver/ATK进程而拒绝，第三次guard过，未改守卫。
有一个口头状态误把r3的保守summary占位当guard失败，已读回原guard并明确更正。
raw摘要未改写，最终按独立measurement-guard接受。未反向/ATK/正式路由，目标未成。

V11 single-Free H8短及奇数cu原精度、strictV10过，性能foreign拒绝。
V12 H4 V64原精度/strict过，约3%改善，完整倍率1.388982。
V13在V12基础只开生产norm/factor batch，原精度过，Task对照/候选/对照=
1746.285/1528.030/1749.505µs，完整C64=2391.452，1.565056倍，guard过。
真实compact输出/Gamma再次审计过；输出非严格等V12但没有放宽原精度。
本轮完整包 d916d8de07e17a32e3acb70c2bc94b2b74951de20d012dffdc8daac2b341c002。

W/U+Gamma组合三组真实NPU因子CPU模拟原mixed通过，仅可行性，未声称NPU或速度。
当前已编码/编译可调消费者V14：跨组BF16状态GM传递、FIX_S后独占HReady发布，
两作业投影ahead，H8 C6/P14和H4 V64 C6/P14+batch。H8 32/672/短模型原精度及
strictV10过，首轮Task被foreign拒绝。GM状态往返和新增等待全部计入FULL，不直接推算收益。

## 动态 consumer 的实际闭环 (round-13)

V15保持C6/P14，仅在HReady/factor/Gamma已齐时提前投影第二项，否则先完成当前作业，
cu reset不作可选lookahead。H8/H4 V64短模型原精度、poison/finite、strict对应驻留过，
奇数cu也过。guarded task-only H8=2697.940µs，驻留1847.880/1848.800µs，倍率1.116607；
H4=2367.400µs，V13驻留1533.980/1532.460µs，倍率1.004891，均明显回退不采用。
没有把GM、轮询或调度的某一项当未经测量的确定根因。完整实现负结果留档。
selector14有持续外部作业，确认own等待无context后仅SIGINT自己等待者，重查空闲
selector0/card0/chip0继续；未碰外部进程。旧中断和新目录均保留。
完整包 de2758996f5b34f8e83491be763d2321a917e2a762971dfe2491419b0520c92a。
同次当前源码全七个V10对象重编与实际八项使用对象逐字节相同，29个可达源+builder
逐项对Git index，V15原型31个可达源也对齐。下一完整W/U+Gamma组合，公开路由不变。

## 完整 W/U+Gamma 已编码/编译 (round-14 preflight)

新增独立 native_wu_resident.h/raw14 MIX，在线Prepare/Score/Solve/beta/W/U/Y/Gamma/
Delta/H/O闭环。采用已验证WuPoolBetaOperands batch和WuProduct32，不生成F/B/NegK，
保留原Gamma/Delta Cube累加和L1状态；Y直接从AIV BF16送Cube，移除M×Corr/Y-local-FIX。
peer join早于future lease，只有Cube经FIX_S发布ProductsReady；Free等两AIV U读者闭合。
四槽204KiB/head820KiB/consumer scratch180KiB，metadata位置、workspace和cu/reset
都按实际新布局接入。builder禁止未支持组合，不改公开G5/驻留路径。

H4 batch单band三次编译同对象SHA。源码核验发现第二回执仍含旧注释，第三次按
Git index精确字节重传/重编后29个可达源+builder通过，旧回执保存、不改SHA。
新实际产品审计器支持原布局及204KiB布局、betaK/V逐字节和W/U点积界；原V13/V15
真实compact回归过。三份真实因子CPU组合可行性仍仅CPU，不作为NPU FULL通过。
first32 NPU原精度进程正在有界空卡等待，原时全部16颗芯片被外部作业占用，无新组合
accepted精度/性能，后续继续最小→完整代表→fresh八项。不把未测组合判失败。
编译preflight完整包 e1ef50a33e49a48836b40d8c5daa67729a05e82d4f03c77fe72545fadf8ca7cf。
精确index包 71e77ccd96dc7b8fb729251c49646ac83bfc73efc8ba2e7cd613495aa9a5d1ff。

新增WU选项后的默认V10全七对象再次重编，与八项使用对象逐字节同SHA。首轮最小
运行等待600秒占用后退出，未开context，不判kernel失败。R2有界扫描任一空闲芯片，
实际selector/card/chip交给原validator/profile守卫复核，原日志和脚本保存，不覆盖前轮。

## 完整 W/U 与重排、M-beta 实际结果 (round-15/16)

V1 H4 32/672/完整短dense原CPU FP64/mixed attention、poison/finite过，NRMSE
0.004170927739，实际betaK/V/W/U/Gamma审计过。V13/V1/V13 Task=
1529.980/2126.480/1529.340us，完整倍率1.139376，guard过，慢于最好。
V2只提前独立QH/GammaH，原精度/strict V1输出及辅助态过；V1/V2/V1=
2128.660/2060.280/2130.500us，完整倍率1.172074，guard过，改善约3.3%仍不采用。
原始包8d3ee9cb87c546fc16e2ef79cff2ec2173e35f4ab03dc2a6bf7876a72d63db03。

V3 beta从K/V移到M的列，1024元素替代8192；舍入变化先CPU短/长/弱非零原mixed过，
再实际32/672/完整短模型原精度，NRMSE0.004078925036，实际Mb/rawV逐uint8与W/U dot界过。
V1/V3/V1=2137.240/2026.580/2132.760us，完整倍率1.185475，guard过，约5%改善但仍慢。
三版本都完整Prepare/WU/Y/Gamma/Delta/H/O，全history；未外推长/cu，也不判未做组合无效。
原始包d9b3c0354b665c54e30aa06acb2c8ed6ebb45f4847005cf026d16c2d84fd8de9。

V4诊断加producer真scalar退休的score/WU/input wait，与consumer ProductsReady/Y join
计数。正确性快照窗口单独记录correctness_windows并用原±2秒PID规则保护；首次原精度/
strict V3过，但快照窗口foreign拒绝，禁止归因。R2新目录重采。关闭trace当前重编逐字节
同已验V3，不让插桩Task冒充性能。下一高收益：H4三段cu两独立consumer流、长seq提前供给。

## 真实退休与完整Cube Y (round-17/18)

V4第三次捕获原精度/strict V3及实际poison窗口原±2秒foreign guard通过。
消费本核Y退休等待37.18%，重复Gamma/Solve等待9.79%；生产Vector等Free67.43%。
仅是插桩局部elapsed，不能相加、扣除或直接外推Task速度；首轮/R2 foreign捕获保留但不归因。
原包35793dff59a2d19ad004d411e0ad991eeae0d771b24606910e2e513287cfe183。

V5只删被最终ProductsReady支配的查询，H4 672/完整原精度与strict V3通过。
Task V3/V5/V3=2031.980/2032.860/2030.920us，无可测净益，不能把9.79%查询直接当提速。
V6完整在线负Wn、BF16 Ub、精确I32，Cube WnH+I32Ub直接BF16 Fix L1 Y，
保留真实Gamma/Delta/状态/全部输出历史，移除消费AIV逐块D/U/Y往返。
CPU短/长/弱非零先通过；NPU H4 32/672/完整原FP64/mixed、poison/finite与实际产品审计通过。
Task V5/V6/V5=2030.960/1777.340/2039.040us，C64完整2385.740us，1.342309×，guard通过。
约12.6%改善仍慢于最好V13，不采用；不是八项/反向/ATK验收。辅助态strict失败仍单列。
原包69ffe3649a21398eab9a4291de4026a761e51c95a93557846b85a2932c17a6ba。

V7单独扩展Cube Y bands2真实ProductsReady索引和Ub全128源stride，H4 32/672原精度、
strict V6及实际审计过，完整模型/H8同一runner继续。GlobalWu独立新入口完整实现所有40 AIV
供给、GM四阶段真实退休、仅export=true辅助导出尾barrier；H4/H8编译过，尚无NPU结论。
新CU调度实际纯header CPU覆盖6case/18600唯一job通过，不等于完整CU并行kernel完成。

## Cube Y跨配置、全AIV供给与Score前看 (round-19至22)

V7 H4 bands2与H8 bands1的32/672/16384原精度、实际审计通过，H4还strict V6过。
guarded Task分别1786.620/1998.660us，完整倍率1.345076/1.523951，都慢于已留最好，不采用。
原包50bb664e434733b1aee12b8fb77594928cea1dcc182ff6f1cb5c84f963844cbc。

独立GlobalWu让全部40 AIV以job=2group+lane+40n处理Prepare/Solve，Cube分工不变，
四个GM真实退休epoch保护全链。辅助态只在export=true时尾barrier后导出，模型无尾barrier。
H4 bands2/H8 bands1、2的全部小/整模型原精度、strict V7/对应完整路径与产品审计通过。
guarded Task1958.260/2318.340/6450.080us，完整倍率1.230899/1.318055/0.472769，全部回退。
不从40 AIV数量宣称重叠有效。原包3be2cb51cf9563e57768445d719febdf6ada15b4617f036ac9814beec5a3e701。

V3独立Score前看在当前WU等待前计算下一真实Score，原数学不变。
H8 bands2全部原精度/strict V1与实际审计过，guarded Task3224.560us，参考6440.340/6442.960us。
实际约2x净益但完整C64倍率0.933734，仍不采用，后续原始结果单独归档。
V2原文件helper重排虽编译通过却使关闭对象SHA变化，未上NPU；已恢复原源、独立header，
关闭后逐字节同V1。原编译负结果和31源index证明在round-20。

V4同数学仅加大队列距离，D=min(request,floor(3H/P))，未来Free依赖严格早于当前chunk。
H8 bands2允许D6，bands1允许D2，H4 bands2允许D1；Score已FIX_S退休才复用双bank。
默认D1当前重编逐字节同已用V3，当前源31可达文件与实际编译hash一致，见round-22。
V4全部原精度/strict V3/产品审计已过；首次Task真实foreign拒绝，保留原目录，不报该速度。
当前run_global_wu_v5.py先在新目录重测V4 Task，再H8 bands1/D2、H4 bands2/D1原精度和Task。
所有实现完整真实FULL，默认G5与正确回退不变，八项1.8目标仍active。


## H4 cu两项重复1.8及H8独立AV完整实测

最新候选里程碑：H4三段cu短/长两个case在完整单MIX原精度和原PID守卫下，
正反重复分别1.841–1.844×及1.891–1.902×，2/8达到候选层1.8；见
[round-28](evidence/round-28-native-cu-h4-two-targets/README.md)。
H8加权双head短流完整正确但回退；32S0/8Corr新完整流水原精度通过，
短cu正反1.552–1.555×，仅约2.3%净益，见[round-29](evidence/round-29-native-cu-h8-pair-actual/README.md)、
[round-30](evidence/round-30-native-cu-h8-av-roles-actual/README.md)。
公开实际路由仍历史G5；最终fresh八项、正式集成/ATK尚未完成，真实goal继续active。
Global WU distance/opportunistic完整负结果见round-23至26，保留最快实现，不采用更慢路径。

## S0前看、提前score与Cube Corr完整实测

最新：候选层3/8重复达到完整1.8。H4 cu短1.841–1.844、长1.891–1.902（round-28）；
H8 cu短CubeCorr1.831–1.835（round-37），原FP64/mixed/poison/finite、实际beta操作数和原PID守卫均过。
H8 cu前看/提前score/输入batch分别1.61–1.62、1.66–1.67、1.70–1.72，见round-32/33/35；
repeat scan仅0.3–0.7%净益，见round-36。32S0/8Corr dense完整正确但慢，见round-34。
全目标仍active，最终fresh八项/实际路由/正式ATK尚未完成；公开route仍G5，旧最优与回退保留。

## 四个cu候选重复达到1.8

最新：四个cu候选全部正反重复完整>=1.8，H4短1.841–1.844、长1.891–1.902（round-28），
H8短1.831–1.835（round-37）、长1.8198–1.8219（round-40）。原FP64/mixed、poison/finite、
实际产物/原PID守卫均通过；辅助末态旧strict单列。当前源码三个重编对象逐字节等已测对象（round-39）。
现在4/8，四个dense尚未达标；真实goal继续active，最终fresh八项/路由/正式ATK未完成。
