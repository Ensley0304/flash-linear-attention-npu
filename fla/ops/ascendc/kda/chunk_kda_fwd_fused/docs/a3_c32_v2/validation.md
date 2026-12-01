# C32开发期验证计划与证据

> **验收范围**：以[四个固定性能case](performance-cases.md)为准，不再使用历史1K范围。

状态：设计稿；未实施、未在设备上测量。对应方案见design.md，唯一接口事实见api.md。

本分支增量状态见[implementation-status.md](implementation-status.md)。本机使用 Python 3.12 标准库执行
`python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py -v`，2 个 CPU 数学用例通过；仅检查单 owner 前代的代数结果，不是 A3 指令或精度证据。A3 构建、安装、运行与四个性能 case 均未执行。

追加 `python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py tests/test_chunk_kda_fwd_c32_a3_gate_math.py -v`，共 4 个 CPU 数学用例通过；gate 用例仅检查[数值修订](design-errata.md)的实数代数与指数界限，不覆盖 BF16/Cube 精度。

原输出目录的 `python outputs/chunk-kda-c32-design/check_v2.py` 已运行，静态区间检查通过；它检查的是被 S0 指数溢出问题阻塞的原稿预算，不表示修改数值分解后的资源仍满足上限。当前本机无 CANN 编译器，也未指定已确认的 A3 测试入口。

## 已有证据

- A5参考代码快照：gdn-cp-main b517e2cd。
- 历史V1静态生成器：outputs/c32-review-pipeline/build.py；其检查结果不覆盖V2。V2现有检查仅覆盖check_v2.py的静态容量与地址区间。
- 容量算术：L1 168KiB、每AIV UB164KiB候选；这些不是编译后的真实峰值。
- 无目标910_93运行日志、sanitizer、精度或msprof证据。

## 测试矩阵与门禁

正式性能点为B1、N={4,8}、S={16384,131072}的四个组合，K=V128。另增加非2幂长度、31/32/33以及127/128/129附近的边界，只在接口允许时进入支持域，不用这些点替代用户模型case。

逐stage保存Qplus/Kplus/Kminus/Kres、B/Araw、M/A、D/Ccorr/Y、Delta、state、E/Z/O，和唯一CPU标杆比较；重点检查门控强衰减、零输入、极小范数、极端beta、非零initial_state、长序列累积及非有限值。

S2先验证完整逆矩阵、owner奇偶轮换和单生产者通知，S7验证FP32更新与BF16落盘的确切舍入位置。不得仅看最终O而漏掉state漂移。正式阈值引用产品既有precision policy；当前未取得，不能自行给出一个宽松阈值并判通过。

同步测试覆盖两个bank多次回绕、跨group、首chunk无state、尾chunk、AIV速度不一致、输出写回反压。metadata beta/gamma不覆盖、L0C E不被短结果或Delta覆盖、GM字段不会被下一代提前重写为必检项。

CP验收必须在原通信边界和真实数据布局下执行；本地无通信的单kernel精度不等价于CP闭环通过。

## 性能测量计划

建议配置（尚未执行）：相同输入预热20次，采样100次，每个case重复3轮；用逐次调用聚合后的Task Duration中位数报告，并记录P10/P90及轮间波动。若实际profiler采样开销过大，基线与候选共同调整，完整记录，不单独降低候选成本。

多kernel基线：列出实际kernel名称，按每次调用所含kernel时长求和；候选同样计入所有转换/适配kernel。不要比较基线全调用和候选某一个局部kernel。同步流水诊断使用MTE、Cube/Vector、等待等指标；端到端CP耗时单列。

命令模板（入口未冻结，不可直接运行）：

```text
msprof --application="python <实际同口径benchmark入口> <case参数>" --output=<输出目录>
```

具体参数必须以目标CANN安装的msprof --help校准。此模板不是测试证据，也没有在未知入口上执行。

|H|T|C64耗时|C32耗时|目标|
|---|---|---|---|---|
|4|16384|未测|未测|≤基线50%|
|4|131072|未测|未测|≤基线50%|
|8|16384|未测|未测|≤基线50%|
|8|131072|未测|未测|≤基线50%|

## 性能追踪表

|模型case|轮次/状态|触发证据或预计关键路径|结构决策/唯一变量|精度结果|性能前后值|瓶颈变化|依据/结论|
|---|---|---|---|---|---|---|---|
|全部|基线待测|未有同口径设备数据|固定C64实现及CP边界|未测|未测|未知|不能宣布可达|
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
