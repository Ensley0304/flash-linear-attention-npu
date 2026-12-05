# 完整 W/U+Gamma 的 V1/V2 原精度与计时

H4 32/672及完整16384 dense的V1原CPU FP64/mixed attention、poison/finite过，完整
NRMSE0.004170927739；真实betaK/V逐字节、W/U点积界及Gamma过。V2只提前独立QH/GammaH，
672/完整模型同原精度，输出/辅助态严格等V1。两份实际compact重新审计通过。
辅助FP32末态旧strict失败仍单列，没有完整接口/ATK/长或cu精度外推。

| 同context参考/候选/参考 | 三个Task中位µs | 完整C64 µs | 比率 |
|---|---|---:|---:|
| V13/V1/V13 | 1529.980/2126.480/1529.340 | 2422.860 | 1.139376 |
| V1/V2/V1 | 2128.660/2060.280/2130.500 | 2414.800 | 1.172074 |

task-time=l0、ai-core=off，两个独立PID guard均过，C64三task逐调用先求和再取中位。
V2改善本结构约3.3%，两者仍慢于V13，不采用。task-summary的保守占位不覆盖独立guard。
首轮等待失败见round-14；本轮按实时任意空闲芯片选择，实际有效采集selector0/card0/chip0。

另附下一M-beta V3的三份CPU可行性和编译快照，实际V3 NPU结果在round-16，不混作本轮结果。
完整源/对象、实际compact及raw profiler包在本地
outputs/kda-c32-autonomous/round-pair-cu/native-wu-actual-v1-v2-mbeta-cpu-v3-evidence.tar.gz，
32391796B，SHA256 8d3ee9cb87c546fc16e2ef79cff2ec2173e35f4ab03dc2a6bf7876a72d63db03。
V1对象和冻结源亦见round-14精确index包；首份V1实际audit对应的旧工具在frozen-v14-tools，
新工具重审回执另存。archive.json映射原始文件；manifest.json覆盖本目录。
