# 可调消费者 V14/V15 完整实测

V14/C6/P14 用两作业阻塞投影与真实BF16 GM跨组状态。H8 32/672/短原模型 FP64/mixed、
poison/finite、strict V10过；首次性能真foreign拒绝。初次编译的 GM_ADDR 多变量指针
声明首错已修复；该次编译log被后续构建覆盖，未声称保留这份失败源快照/原log。

V15只把额外提前投影变为HReady/factor/Gamma就绪时执行，当前作业可先完成。
H8/H4 V64短原模型及奇数cu=[0,32,96,224]原精度、poison/finite、strict驻留过。
四份保留的实际 compact NPU输出/状态/Gamma再次审计过。

| 短dense | 对照前 µs | V15 µs | 对照后 µs | 完整 C64 µs | C64/V15 |
|---|---:|---:|---:|---:|---:|
| H8，对照V10 | 1847.880 | 2697.940 | 1848.800 | 3012.540 | 1.116607 |
| H4 V64，对照V13 | 1533.980 | 2367.400 | 1532.460 | 2378.980 | 1.004891 |

两项task-only独立guard过，明显回退，不采用。原辅助FP32末态strict失败单列；
没有ATK/最终路由/长模型接受结论。状态传输、标量轮询和调度关键路径成本尚未单独分解。
全部 Prepare/Solve/Y/Gamma/H/O 在单raw14 MIX内在线执行，计入真实GM状态往返。

selector14近期被他人任务占用，先确认own等待进程未开NPU context后仅SIGINT该进程，
保留KeyboardInterrupt及外层日志；重查空闲selector0/card0/chip0继续，不终止外部任务。
有 -card0 后缀的是新独立目录，未覆盖旧采集。两芯片均Ascend910_9362，不是预留资源。

完整冻结源/对象、真实compact张量、最小上下文及raw profiler在本地
outputs/kda-c32-autonomous/round-pair-cu/native-dynamic-v14-v15-evidence.tar.gz，
79330045B，SHA256 de2758996f5b34f8e83491be763d2321a917e2a762971dfe2491419b0520c92a。
archive.json 映射原始路径及逐文件SHA，manifest.json覆盖本目录。八项1.8目标仍active。
