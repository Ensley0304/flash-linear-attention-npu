# C32开发期验证计划与证据

> **验收范围**：以[四个固定性能case](performance-cases.md)为准，不再使用历史1K范围。

状态：Arch22 的 S0、S1、S2 局部代码和 S1→S2 单次 MIX 测试 launch 已在 Ascend910_9362 上隔离验证；完整 S0—S8b 融合 kernel、C32 wheel 路由、四个整算子精度与候选性能仍未完成。对应方案见design.md，唯一接口事实见api.md。

本分支增量状态见[implementation-status.md](implementation-status.md)。本机使用 Python 3.12 标准库执行
`python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py -v`，2 个 CPU 数学用例通过；仅检查单 owner 前代的代数结果，不是 A3 指令或整算子精度证据。

追加 `python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py tests/test_chunk_kda_fwd_c32_a3_gate_math.py -v`，共 4 个 CPU 数学用例通过；gate 用例仅检查[数值修订](design-errata.md)的实数代数与指数界限，不覆盖 BF16/Cube 精度。

原输出目录的 `python outputs/chunk-kda-c32-design/check_v2.py` 已运行，静态区间检查通过；它检查的是被 S0 指数溢出问题阻塞的原稿预算，不表示修改数值分解后的资源仍满足上限。本机无 CANN 编译器，现已在授权服务器上确认 `aclrtGetSocName()` 为 Ascend910_9362，CANN 为 9.3.0.P009。

2026-12-01 在该服务器的隔离目录 `/data/codex-kda-c32-a3-v2` 中，最初用旧 `--cce-aicore-arch=dav-c220-vec` 编译局部探针虽成功，但首个直调发生 507015。核对当前 `ccec --help` 和目标 SoC 后，改为 `ccec -xcce -c -O2 -std=c++17 --npu-arch=dav-2201`，从对象文件提取 `.aicore_binary` 后经 ACL 直调。归一化 16×128 BF16 输入的 FP32 输出与 CPU 参考最大绝对误差 `2.98023e-08`；强衰减 `-5` 的后半个 chunk 六张 BF16 因子最大相对误差 `0.00386089`、无非有限值；32 阶前代与 CPU 顺序参考最大绝对误差 `4.65661e-10`；safe gate 32 行前缀与 CPU 参考最大绝对误差 `7.62939e-06`，beta sigmoid 最大绝对误差 `5.96046e-08`，强衰减通道末端前缀为 `-159.998`、gamma 为零。首次逆矩阵探针用 UB 标量 `SetValue` 初始化单位阵得到全零，改为从 GM 明确加载单位阵后通过。

新增 S1 `__cube__` 三角 score 探针：常数、零 Q、逐行、逐通道、普通 gate 与强 gate 输入均通过；已计算的下三角两张 32×32 FP32 score 与 BF16 因子点积参考最大绝对误差 `3.72529e-09`、规范化相对误差 `8.72128e-08`，上右 16×16 tile 保持未写。开始的 `LoadData3D` 右操作数布局错误，改用 NZ 分形直接加载；复用 L0 时原局部事件仍发生旧值串扰，加 `PipeBarrier<PIPE_ALL>` 后通过。这个保守屏障的性能待完整 kernel 优化。S2 新增 `SolveScore32` 探针，输入上三角为 NaN，单 AIV 内以标量写入完整单位阵和掩码、完成 FP32 前代，再 cast BF16；M/A 对 CPU 参考的最大绝对误差分别为 `5.52535e-05`、`2.43597e-04`。S1→S2 的一次 `KERNEL_TYPE_MIX_AIC_1_2` 直调 launch 在普通/强 gate 下通过，M 最大绝对误差分别为 `4.60129e-05`/`1.65193e-07`，A 为 `7.62404e-06`/`5.09806e-06`。该测试确认了这一段的 AIC→AIV GM 交接与 owner0；它没有包含 S0、S3—S8b，也不是生产 C32 完整调用的单 launch 证据。

S3/S8a/S8b 的隔离 Cube 探针在同一 A3 上按 BF16 输入的 CPU 点积参考通过：`D=Kplus@H` 最大绝对误差 `7.27596e-11`；`E=Qplus@H` 留在 L0C，`A@Y` 原位累加并经 BF16 Fixpipe 直接写 512 元素行距的输出，最大绝对误差 `1.90613e-06`，相邻 head 区域无写入。初版按 S1 的右操作数布局直接加载 state/Y 数值错误；对 K×V 和 C×V 原始 ND 右操作数改用 16×16 分形转置后通过。该探针只验证这些 Cube 子步骤和 H4 BSND stride，不覆盖 H8、递推 state、两代缓存、完整精度或生产单 launch。

同一服务器从分支快照 `d7fba0ca` 构建 `ascend910_93` wheel 成功，安装到 `/data/codex-kda-c32-a3-v2/venv`；`fla_npu.__file__` 指向该 venv。Python 为 3.12，torch/torch_npu 均为 2.10.0，导入时提示 torch_npu 低于推荐的 2.10.0.post2；本次 C64 前向调用实际成功，但此环境警告需保留在精度验收记录中。Arch22 局部头文件尚未接入生产 fused entry，不将这次 wheel 构建算作完整 C32 构建。

## 已有证据

- A5参考代码快照：gdn-cp-main b517e2cd。
- 历史V1静态生成器：outputs/c32-review-pipeline/build.py；其检查结果不覆盖V2。V2现有检查仅覆盖check_v2.py的静态容量与地址区间。
- 修订后容量算术：L1 200KiB、每AIV UB180KiB 候选；这些不是编译后的真实峰值。S1/S2 隔离探针只分配其局部资源，未证明完整布局可用。
- 无完整 C32 算子的目标设备运行日志、sanitizer、精度或 msprof 证据；局部及 S1→S2 MIX 探针不替代这些门禁。

## 测试矩阵与门禁

当前迭代精度门禁只采用 B1、N={4,8}、S={16384,131072} 的四个组合，K=V128；这四个 case 达到既定标杆和数值阈值后直接进入性能优化。非 2 幂长度及 31/32/33、127/128/129 附近边界留待支持域与回归验证，不阻塞这四个 case 的迭代，但不放宽四个 case 的阈值。

逐stage保存Qplus/Kplus/Kminus/Kres、B/Araw、M/A、D/Ccorr/Y、Delta、state、E/Z/O，和唯一CPU标杆比较；重点检查门控强衰减、零输入、极小范数、极端beta、非零initial_state、长序列累积及非有限值。

S2先验证完整逆矩阵、owner奇偶轮换和单生产者通知，S7验证FP32更新与BF16落盘的确切舍入位置。不得仅看最终O而漏掉state漂移。正式阈值引用产品既有precision policy；当前未取得，不能自行给出一个宽松阈值并判通过。

同步测试覆盖两个bank多次回绕、跨group、首chunk无state、尾chunk、AIV速度不一致、输出写回反压。metadata beta/gamma不覆盖、L0C E不被短结果或Delta覆盖、GM字段不会被下一代提前重写为必检项。

CP验收必须在原通信边界和真实数据布局下执行；本地无通信的单kernel精度不等价于CP闭环通过。

## 性能测量计划

目标配置：相同输入预热20次，采样100次，每个case重复3轮；用逐次调用聚合后的Task Duration中位数报告，并记录P10/P90及轮间波动。开发期首轮基线仅预热2次、测量3次，用来固定 kernel 集合和量级；不是最终验收统计。候选实现后基线与候选共同提高到目标配置，若 profiler 开销过大则共同调整并记录。

多 kernel C64 基线：列出实际 kernel 名称，按每次调用所含 kernel 时长求和。C32 候选每次完整前向必须在 `op_summary` 中恰好出现一条融合 kernel 任务；任何预处理、初始化、转置、输出适配或 state 处理的额外 kernel 均视为单 launch 合同失败，不得只取其中一段与基线比较。同步流水诊断使用 MTE、Cube/Vector、等待等指标；端到端 CP 耗时单列。

命令模板（入口未冻结，不可直接运行）：

```text
msprof --application="python <实际同口径benchmark入口> <case参数>" --output=<输出目录>
```

具体参数必须以目标CANN安装的msprof --help校准。此模板不是测试证据，也没有在未知入口上执行。

|H|T|C64 首轮 msprof 中位数|C32耗时|当前半数门槛|
|---|---|---|---|---|
|4|16384|2456.851 us|未测|≤1228.426 us|
|4|131072|20087.259 us|未测|≤10043.630 us|
|8|16384|3073.898 us|未测|≤1536.949 us|
|8|131072|24482.151 us|未测|≤12241.076 us|

首轮命令：`msprof --output=<case目录> --task-time=l0 --ai-core=off python tests/bench_chunk_kda_fwd_c32_a3_v2.py --heads H --tokens T --chunk-size 64 --warmup 2 --repeat 3`。四个 case 均确认每次调用依次有 `ChunkKdaFwdPrepare`、`ChunkFwdH`、`ChunkKdaFwdFinalize` 三行；`tests/summarize_chunk_kda_fwd_c32_a3_msprof.py` 跳过两次预热，逐调用求三行 `Task Duration(us)` 之和，再取三次中位数。对应 `op_summary_*.csv` 位于服务器 `/data/codex-kda-c32-a3-v2/msprof_h{H}_t{T}_c64/`；汇总 JSON 归档在本地 `outputs/chunk-kda-c32-design/baseline-a3-2026-12-01.json`。H4 短 case 预热后 FwdH 单段中位数约 1896.743 us，是该 case 的最大单段耗时。

## 性能追踪表

|模型case|轮次/状态|触发证据或预计关键路径|结构决策/唯一变量|精度结果|性能前后值|瓶颈变化|依据/结论|
|---|---|---|---|---|---|---|---|
|全部|基线首轮完成|四 case 的 C64 三段式 Task Duration 见上表|固定 C64 V2，尚非 CP 端到端|C64 调用运行成功，未做 CT dual|2456.851/20087.259/3073.898/24482.151 us|H4 短 case FwdH 占主导|样本仅 3 次，候选未就绪，不能宣布可达|
|全部|设计采用|UB/L1联合FREE阻塞Prepare|分层释放|未测|未测|仅逻辑模型|metadata等待已加入设计，异步验证待执行|
|全部|设计采用|远期预取占工作槽|最多提前两个chunk LOAD|未测|未测|逻辑槽反压下降|T格数不是耗时|
|全部|设计采用|重复GM读Y|Y驻L1|未测|未测|预计少16KiB/chunk逻辑流量|需测真实带宽|
|全部|未采用|A5更细的更新流水|部分Delta/state更新|未测|未测|未知|违反当前整块边界，另议|

## 进入实现前的待闭环项

- P0：CP兼容接口与S含义；C64基线commit和kernel集合。
- P0：C32 完整前向每次调用恰好一个融合 kernel launch；S0—S8b、initial/final state 和输出布局均在内部完成。局部探针不能替代这项核验。
- P0：gate值域/稳定性、精度合同与BF16 state长序列误差。
- P0：S2单owner前代算法的性能与精度、真实临时峰值及相应同步。
- P0：metadata两代驻留的FREE约束，重新生成带该依赖的最终流水。
- P0：逐stage物理地址及所有异步并发组合合法；目标实际可用容量与flag/event配额。
- P1：CG1仅4或8个AIC组的性能可达性；不得未测就引入多head或跨chunk递推并行。
- P1：初始化、final_state、V首次读取与tail事件完全纳入调度。

回退：保留现有C64和原CP三段式路径；任何精度、死锁、空间或性能门禁失败，不替换已验证路径。

## V2新增验证

旧build.py/旧图的检查结果仅属于V1。V2需覆盖metadata阻塞S0(j+2)、S2 owner单READY、L0C E/短结果/Delta不相交、L0B多消费者及从L1重载回退。检查S8b累加不清零E，验证Fixpipe最终布局。分别比较原E+Z和L0C累加的精度与性能。空间算术检查见check_v2.py；它不替代运行时同步验证。
