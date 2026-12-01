# C32开发期验证计划与证据

> **验收范围**：以[四个固定性能case](performance-cases.md)为准，不再使用历史1K范围。

状态：局部 Arch22 子步骤已编码并经目标 CCEC 编译；完整 kernel、算子安装、设备精度与性能仍未完成。对应方案见design.md，唯一接口事实见api.md。

本分支增量状态见[implementation-status.md](implementation-status.md)。本机使用 Python 3.12 标准库执行
`python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py -v`，2 个 CPU 数学用例通过；仅检查单 owner 前代的代数结果，不是 A3 指令或精度证据。A3 构建、安装、运行与四个性能 case 均未执行。

追加 `python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py tests/test_chunk_kda_fwd_c32_a3_gate_math.py -v`，共 4 个 CPU 数学用例通过；gate 用例仅检查[数值修订](design-errata.md)的实数代数与指数界限，不覆盖 BF16/Cube 精度。

原输出目录的 `python outputs/chunk-kda-c32-design/check_v2.py` 已运行，静态区间检查通过；它检查的是被 S0 指数溢出问题阻塞的原稿预算，不表示修改数值分解后的资源仍满足上限。本机无 CANN 编译器，现已在授权服务器上确认 `aclrtGetSocName()` 为 Ascend910_9362，CANN 为 9.3.0.P009。

2026-12-01 在该服务器的隔离目录 `/data/codex-kda-c32-a3-v2` 中，用 `ccec -xcce -c -O2 -std=c++17 --cce-aicore-arch=dav-c220-vec` 和目标 CANN/ascend-toolkit 头文件，分别编译 `tests/compile/chunk_kda_fwd_c32_a3_inverse_probe.cpp` 与 `tests/compile/chunk_kda_fwd_c32_a3_factors_probe.cpp`，两者生成对象文件且日志无错误。此证据只覆盖 API 语法/编译，不表示二者已被注册、执行或通过数值比较；因子探针以预先归一化的 FP32 Q/K 与自然对数域 gate 前缀为输入，不覆盖 S0 其它步骤。

同一服务器从分支快照 `d7fba0ca` 构建 `ascend910_93` wheel 成功，安装到 `/data/codex-kda-c32-a3-v2/venv`；`fla_npu.__file__` 指向该 venv。Python 为 3.12，torch/torch_npu 均为 2.10.0，导入时提示 torch_npu 低于推荐的 2.10.0.post2；本次 C64 前向调用实际成功，但此环境警告需保留在精度验收记录中。两个新头文件尚未接入 wheel，不将这次 wheel 构建算作完整 C32 构建。

## 已有证据

- A5参考代码快照：gdn-cp-main b517e2cd。
- 历史V1静态生成器：outputs/c32-review-pipeline/build.py；其检查结果不覆盖V2。V2现有检查仅覆盖check_v2.py的静态容量与地址区间。
- 容量算术：L1 168KiB、每AIV UB164KiB候选；这些不是编译后的真实峰值。
- 无完整 C32 算子的目标设备运行日志、sanitizer、精度或 msprof 证据；两个局部 CCEC 编译探针不替代这些门禁。

## 测试矩阵与门禁

正式性能点为B1、N={4,8}、S={16384,131072}的四个组合，K=V128。另增加非2幂长度、31/32/33以及127/128/129附近的边界，只在接口允许时进入支持域，不用这些点替代用户模型case。

逐stage保存Qplus/Kplus/Kminus/Kres、B/Araw、M/A、D/Ccorr/Y、Delta、state、E/Z/O，和唯一CPU标杆比较；重点检查门控强衰减、零输入、极小范数、极端beta、非零initial_state、长序列累积及非有限值。

S2先验证完整逆矩阵、owner奇偶轮换和单生产者通知，S7验证FP32更新与BF16落盘的确切舍入位置。不得仅看最终O而漏掉state漂移。正式阈值引用产品既有precision policy；当前未取得，不能自行给出一个宽松阈值并判通过。

同步测试覆盖两个bank多次回绕、跨group、首chunk无state、尾chunk、AIV速度不一致、输出写回反压。metadata beta/gamma不覆盖、L0C E不被短结果或Delta覆盖、GM字段不会被下一代提前重写为必检项。

CP验收必须在原通信边界和真实数据布局下执行；本地无通信的单kernel精度不等价于CP闭环通过。

## 性能测量计划

目标配置：相同输入预热20次，采样100次，每个case重复3轮；用逐次调用聚合后的Task Duration中位数报告，并记录P10/P90及轮间波动。开发期首轮基线仅预热2次、测量3次，用来固定 kernel 集合和量级；不是最终验收统计。候选实现后基线与候选共同提高到目标配置，若 profiler 开销过大则共同调整并记录。

多kernel基线：列出实际kernel名称，按每次调用所含kernel时长求和；候选同样计入所有转换/适配kernel。不要比较基线全调用和候选某一个局部kernel。同步流水诊断使用MTE、Cube/Vector、等待等指标；端到端CP耗时单列。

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
- P0：gate值域/稳定性、精度合同与BF16 state长序列误差。
- P0：S2单owner前代算法的性能与精度、真实临时峰值及相应同步。
- P0：metadata两代驻留的FREE约束，重新生成带该依赖的最终流水。
- P0：逐stage物理地址及所有异步并发组合合法；目标实际可用容量与flag/event配额。
- P1：CG1仅4或8个AIC组的性能可达性；不得未测就引入多head或跨chunk递推并行。
- P1：初始化、final_state、V首次读取与tail事件完全纳入调度。

回退：保留现有C64和原CP三段式路径；任何精度、死锁、空间或性能门禁失败，不替换已验证路径。

## V2新增验证

旧build.py/旧图的检查结果仅属于V1。V2需覆盖metadata阻塞S0(j+2)、S2 owner单READY、L0C E/短结果/Delta不相交、L0B多消费者及从L1重载回退。检查S8b累加不清零E，验证Fixpipe最终布局。分别比较原E+Z和L0C累加的精度与性能。空间算术检查见check_v2.py；它不替代运行时同步验证。
