# 去除重复就绪查询与完整Cube/L1 Y

| 候选 | 原精度 | 同context参考/候选/参考(us) | C64完整(us) | 完整C64/C32 |
|---|---|---|---:|---:|
| V5 prune-ready | H4 672/16384通过；strict V3输出/末态 | 2031.980/2032.860/2030.920 | 2376.560 | 1.169072 |
| V6 Cube Y | H4 32/672/16384通过；新舍入 | 2030.960/1777.340/2039.040 | 2385.740 | 1.342309 |

原精度指原CPU FP64/mixed attention、poison/finite；辅助FP32末态旧strict仍单列失败，
原模型计时export=false。所有计时explicit --task-time=l0 --ai-core=off，两个原±2秒PID
守卫均通过。C64每调用先加真实Prepare/H/Finalize再取median，保留五样本、min/max及rawCSV。
只有正向A/B/A，没有反向/八项fresh/正式集成/ATK完成，不是最终1.8验收。

V5仅移除被ProductsReady支配的Gamma/重复Solve查询，数学不变；没有可测净益。
V6完整在线生成负Wn、BF16 Ub、精确I32，Cube的WnH累加I32Ub，再BF16 Fix到L1 Y。
保留Gamma/Delta/完整输出历史；消费者AIV不做逐块D/U/Y往返。相对V5耗时下降约12.6%，
但1777us仍慢于已验V13约1530us，不替换当前最好，不外推其余七项。

V6实际正负Mb/rawV、负W/Ub BF16点积界、I32/零矩阵/Gamma审计全部通过。
CPU短/长/弱门控非零初态可行性均原mixed通过，属于CPU数学证据，不冒充长/弱NPU通过。
精确V6对象SHA256：2a1001229d2b353c9bb9ddff6f36efa47f347eb62e331001196822f76eb67d45。
本目录frozen-source是该次实际编译源，后续wrapper/bands扩展不能移植该对象验收。

完整归档69ffe3649a21398eab9a4291de4026a761e51c95a93557846b85a2932c17a6ba，43731547bytes。
首个归档因helper路径错误未完成，未作为有效证据；r2完整归档已核SHA并抽取。
完整包包含实际compact/small上下文；本目录保留原始JSON/CSV、校验器、日志与冻结源的逐文件哈希。
