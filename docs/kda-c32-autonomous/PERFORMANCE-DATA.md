# 最新八项完整性能数据

来源：round53 fresh direct完整验收，A3 Ascend910_9362 / CANN9.3.0.P009 / 物理selector2（card1/chip0）。B1、K=V128，q/k/v BF16，原FP32 g/beta，None初态，output_final_state=false。varlen的cu=[0,T/8,3T/8,T]。

C32包含在线Prepare、全部H递推和输出，一次完整MIX launch。C64包含Prepare+H+Finalize三task，每次调用先求三项和，再对五次调用取median。msprof task-time=l0/ai-core=off、trace关闭、warmup2/repeat5。正向G5/C32/G5、反向C32/G5/C32；每个测量进程都在同chip/context/input测C64，原±2秒PID守卫全部通过。

下表单位μs。G5列使用本轮正向前括号median；完整正反三组及所有五次样本在后文/CSV中。倍率范围为本轮正向和两次反向C64/C32，未混入历史较好结果。

| case | 历史G5完整 | 新C32完整 | C64完整 | 正向C64/C32 | 正反倍率范围 | 正向G5/C32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 2010.259 | 847.736 | 2392.161 | 2.8218× | 2.8218–2.8568× | 2.3713× |
| h4-t16384-varlen | 1605.200 | 1101.910 | 2027.457 | 1.8399× | 1.8245–1.8399× | 1.4567× |
| h4-t131072-dense | 15397.240 | 6902.169 | 19709.168 | 2.8555× | 2.8555–2.8654× | 2.2308× |
| h4-t131072-varlen | 14556.344 | 8877.852 | 16812.759 | 1.8938× | 1.8807–1.9009× | 1.6396× |
| h8-t16384-dense | 2592.141 | 1653.434 | 3072.492 | 1.8582× | 1.8530–1.8636× | 1.5677× |
| h8-t16384-varlen | 2278.092 | 1517.608 | 2866.214 | 1.8886× | 1.8747–1.8886× | 1.5011× |
| h8-t131072-dense | 20556.464 | 13244.395 | 24235.096 | 1.8298× | 1.8298–1.8405× | 1.5521× |
| h8-t131072-varlen | 20575.722 | 12205.460 | 22668.633 | 1.8573× | 1.8573–1.8634× | 1.6858× |

八项均通过fresh原CPU FP64和原mixed attention，全部超过1.5×及1.8×。七个配置从当前源码重编，逐字节等各自已测对象。这里是直调完整候选数据，公开ACLNN/Stable路由和ATK交付仍在进行，goal尚未完成；辅助FP32末态原strict失败单列，未宣称全接口已通过。

## C64各阶段

以下各阶段median用于分析；最后一列始终是逐call求和后的median，不能用三个独立median相加替代。

| case | Prepare μs | H μs | Finalize μs | 完整 μs |
| --- | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 449.875 | 1860.174 | 82.392 | 2392.161 |
| h4-t16384-varlen | 450.475 | 1500.610 | 76.293 | 2027.457 |
| h4-t131072-dense | 3414.058 | 15450.954 | 845.815 | 19709.168 |
| h4-t131072-varlen | 3407.919 | 12553.205 | 850.655 | 16812.759 |
| h8-t16384-dense | 877.892 | 1976.182 | 218.478 | 3072.492 |
| h8-t16384-varlen | 875.933 | 1766.143 | 223.857 | 2866.214 |
| h8-t131072-dense | 6801.620 | 15798.099 | 1646.375 | 24235.096 |
| h8-t131072-varlen | 6800.299 | 14217.658 | 1645.156 | 22668.633 |

## Workspace和host wall

workspace为本次完整kernel显式分配量，不含输入/输出、CANN运行时及硬件同步资源；不是整个进程峰值显存。host wall是同步直调包装耗时，包含Python/launch/同步，不含一次性编译、对象加载、输入分配等setup；setup成本尚未独立测量，不用该列判定1.8×。

| case | kernel workspace bytes | MiB | 正向C32 host wall median μs |
| --- | ---: | ---: | ---: |
| h4-t16384-dense | 7,502,336 | 7.155 | 893.880 |
| h4-t16384-varlen | 10,453,760 | 9.969 | 1152.150 |
| h4-t131072-dense | 7,502,336 | 7.155 | 6952.410 |
| h4-t131072-varlen | 10,453,760 | 9.969 | 8938.470 |
| h8-t16384-dense | 7,471,616 | 7.125 | 1706.470 |
| h8-t16384-varlen | 20,880,896 | 19.914 | 1575.080 |
| h8-t131072-dense | 7,471,616 | 7.125 | 13297.460 |
| h8-t131072-varlen | 20,880,896 | 19.914 | 12252.170 |

## 原始样本与证据

[全部样本CSV](PERFORMANCE-SAMPLES.csv)包含正反Task Duration、C64三阶段逐call明细和正向host wall；[结构化JSON](PERFORMANCE-DATA.json)保留完整统计及实际入口/对象SHA。[原始验收目录](evidence/round-53-final-direct-fresh-eight/README.md)含全部CSV、精度报告、加载身份、测量守卫。原始包SHA256：7ebae1836cef94585dbfc162f0cdc24a4d39b5ada6fa2acdfb5bcfe6d1499144。

### h4-t16384-dense / forward

原始CSV：[op_summary_20261206103823.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t16384-dense-task/op_summary_20261206103823.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 846.556, 848.215, 847.736, 846.196, 848.375 | 847.736 |
| C64_complete | 2369.163, 2421.498, 2445.475, 2392.161, 2387.441 | 2392.161 |
| baseline_before | 2006.379, 2017.338, 2006.040, 2010.779, 2010.259 | 2010.259 |
| baseline_after | 2001.359, 2005.859, 2011.019, 2010.619, 2019.058 | 2010.619 |

### h4-t16384-dense / reverse

原始CSV：[op_summary_20261206103843.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t16384-dense-task-reverse/op_summary_20261206103843.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 845.015, 844.695, 847.616, 846.155, 843.696 | 845.015 |
| C32_after | 846.235, 845.856, 845.075, 844.876, 844.735 | 845.075 |
| C64_complete | 2414.058, 2395.341, 2452.875, 2459.014, 2400.282 | 2414.058 |
| baseline_middle | 2001.200, 2018.858, 2005.839, 2014.839, 2000.880 | 2005.839 |

### h4-t16384-varlen / forward

原始CSV：[op_summary_20261206104033.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t16384-varlen-task/op_summary_20261206104033.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1102.250, 1104.970, 1101.050, 1100.170, 1101.910 | 1101.910 |
| C64_complete | 1996.101, 2040.476, 2027.457, 2056.675, 2012.098 | 2027.457 |
| baseline_before | 1605.200, 1615.839, 1610.719, 1568.543, 1567.963 | 1605.200 |
| baseline_after | 1610.079, 1568.903, 1565.704, 1604.800, 1620.518 | 1604.800 |

### h4-t16384-varlen / reverse

原始CSV：[op_summary_20261206104100.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t16384-varlen-task-reverse/op_summary_20261206104100.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1106.329, 1108.049, 1110.688, 1107.349, 1107.589 | 1107.589 |
| C32_after | 1115.628, 1118.368, 1115.208, 1114.929, 1116.388 | 1115.628 |
| C64_complete | 2035.476, 2026.197, 2100.570, 2030.177, 2045.855 | 2035.476 |
| baseline_middle | 1570.623, 1600.800, 1613.958, 1616.118, 1563.384 | 1600.800 |

### h4-t131072-dense / forward

原始CSV：[op_summary_20261206103937.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t131072-dense-task/op_summary_20261206103937.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 6898.750, 6902.169, 6908.989, 6896.830, 6904.210 | 6902.169 |
| C64_complete | 20013.858, 20183.881, 19590.181, 19709.168, 19592.381 | 19709.168 |
| baseline_before | 15397.240, 15400.839, 15414.018, 15383.882, 15262.834 | 15397.240 |
| baseline_after | 15411.779, 15379.182, 15259.594, 15389.041, 15405.519 | 15389.041 |

### h4-t131072-dense / reverse

原始CSV：[op_summary_20261206104001.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t131072-dense-task-reverse/op_summary_20261206104001.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 6887.011, 6881.331, 6892.790, 6881.292, 6883.391 | 6883.391 |
| C32_after | 6888.051, 6882.152, 6894.631, 6889.190, 6880.472 | 6888.051 |
| C64_complete | 19592.561, 20012.678, 20188.800, 19598.001, 19724.007 | 19724.007 |
| baseline_middle | 15357.204, 15272.153, 15424.077, 15372.162, 15449.895 | 15372.162 |

### h4-t131072-varlen / forward

原始CSV：[op_summary_20261206104155.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t131072-varlen-task/op_summary_20261206104155.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 8888.971, 8877.592, 8885.951, 8877.852, 8870.532 | 8877.852 |
| C64_complete | 17133.426, 16640.695, 16640.136, 16973.102, 16812.759 | 16812.759 |
| baseline_before | 14469.193, 14542.145, 14580.762, 14601.640, 14556.344 | 14556.344 |
| baseline_after | 14576.702, 14608.599, 14543.605, 14472.452, 14537.146 | 14543.605 |

### h4-t131072-varlen / reverse

原始CSV：[op_summary_20261206104221.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h4-t131072-varlen-task-reverse/op_summary_20261206104221.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 8944.286, 8941.206, 8944.525, 8947.265, 8944.966 | 8944.525 |
| C32_after | 8847.815, 8857.714, 8856.934, 8844.275, 8849.214 | 8849.214 |
| C64_complete | 16659.233, 16635.076, 16992.140, 16821.837, 17133.066 | 16821.837 |
| baseline_middle | 14561.064, 14504.069, 14580.302, 14587.361, 14592.121 | 14580.302 |

### h8-t16384-dense / forward

原始CSV：[op_summary_20261206104257.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t16384-dense-task/op_summary_20261206104257.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1653.095, 1653.434, 1654.854, 1654.494, 1652.554 | 1653.434 |
| C64_complete | 3072.492, 3042.457, 3087.671, 3033.896, 3072.672 | 3072.492 |
| baseline_before | 2594.301, 2613.239, 2592.141, 2567.223, 2589.201 | 2592.141 |
| baseline_after | 2591.701, 2568.903, 2591.321, 2596.460, 2605.499 | 2591.701 |

### h8-t16384-dense / reverse

原始CSV：[op_summary_20261206104318.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t16384-dense-task-reverse/op_summary_20261206104318.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1647.455, 1644.856, 1646.135, 1647.775, 1645.715 | 1646.135 |
| C32_after | 1649.375, 1660.154, 1655.594, 1654.635, 1658.554 | 1655.594 |
| C64_complete | 3030.658, 3067.814, 3079.212, 3037.875, 3080.853 | 3067.814 |
| baseline_middle | 2612.518, 2594.621, 2570.243, 2592.321, 2588.381 | 2592.321 |

### h8-t16384-varlen / forward

原始CSV：[op_summary_20261206104535.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t16384-varlen-task/op_summary_20261206104535.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1520.008, 1517.308, 1516.168, 1518.588, 1517.608 | 1517.608 |
| C64_complete | 2867.233, 2866.214, 2862.254, 2867.933, 2865.594 | 2866.214 |
| baseline_before | 2280.372, 2284.792, 2273.332, 2274.772, 2278.092 | 2278.092 |
| baseline_after | 2290.531, 2278.112, 2285.292, 2275.093, 2283.212 | 2283.212 |

### h8-t16384-varlen / reverse

原始CSV：[op_summary_20261206104556.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t16384-varlen-task-reverse/op_summary_20261206104556.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 1529.907, 1528.807, 1535.546, 1529.507, 1532.267 | 1529.907 |
| C32_after | 1536.627, 1526.868, 1529.667, 1530.887, 1530.746 | 1530.746 |
| C64_complete | 2870.534, 2869.713, 2879.631, 2867.052, 2866.713 | 2869.713 |
| baseline_middle | 2293.371, 2288.791, 2290.470, 2288.331, 2287.731 | 2288.791 |

### h8-t131072-dense / forward

原始CSV：[op_summary_20261206104433.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t131072-dense-task/op_summary_20261206104433.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 13244.395, 13241.276, 13256.394, 13259.954, 13239.876 | 13244.395 |
| C64_complete | 24235.096, 24031.076, 24369.463, 23938.945, 24282.771 | 24235.096 |
| baseline_before | 20693.431, 20556.464, 20532.266, 20451.494, 20676.372 | 20556.464 |
| baseline_after | 20528.587, 20449.915, 20678.372, 20712.749, 20574.003 | 20574.003 |

### h8-t131072-dense / reverse

原始CSV：[op_summary_20261206104500.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t131072-dense-task-reverse/op_summary_20261206104500.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 13187.141, 13173.923, 13163.883, 13185.682, 13171.043 | 13173.923 |
| C32_after | 13176.762, 13165.983, 13189.321, 13170.163, 13167.583 | 13170.163 |
| C64_complete | 23929.926, 24240.215, 24264.214, 23991.720, 24366.222 | 24240.215 |
| baseline_middle | 20626.557, 20581.421, 20482.031, 20583.041, 20788.701 | 20583.041 |

### h8-t131072-varlen / forward

原始CSV：[op_summary_20261206104713.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t131072-varlen-task/op_summary_20261206104713.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 12205.460, 12198.840, 12206.079, 12211.739, 12197.900 | 12205.460 |
| C64_complete | 22674.371, 22655.175, 22675.472, 22668.633, 22668.512 | 22668.633 |
| baseline_before | 20570.282, 20586.301, 20575.722, 20568.103, 20579.042 | 20575.722 |
| baseline_after | 20572.202, 20569.183, 20569.803, 20590.120, 20577.561 | 20572.202 |

### h8-t131072-varlen / reverse

原始CSV：[op_summary_20261206104738.csv](evidence/round-53-final-direct-fresh-eight/profile-final-direct-v1-h8-t131072-varlen-task-reverse/op_summary_20261206104738.csv)

| 测量组 | 五次Task Duration样本（μs） | median（μs） |
| --- | --- | --- |
| C32 | 12186.441, 12205.259, 12200.400, 12191.261, 12193.920 | 12193.920 |
| C32_after | 12191.840, 12189.501, 12190.501, 12186.621, 12190.860 | 12190.501 |
| C64_complete | 22720.548, 22704.769, 22715.949, 22705.049, 22720.367 | 22715.949 |
| baseline_middle | 20571.763, 20568.142, 20578.522, 20574.922, 20578.761 | 20574.922 |
