# M-beta V3 的真实完整前向

改变位置的是beta列缩放，完整设计见NATIVE-WU-MBETA-DESIGN.md。原M/A保留，Mb2KiB与
rawV8KiB在producer完整生成，Cube产W/U后才发布，消费端仍完整Y/Gamma/Delta/H/O。
没有CPU产品、截断历史或额外launch。

H4 32/672及完整16384 dense原CPU FP64/mixed attention、poison/finite过，完整NRMSE
0.004078925036。实际Mb与rawV逐字节、BF16 W/FP32 U的FP64点积界、Gamma全部过，
每次最小检查之后先审计再继续，完整compact再次审计过。数学舍入改变，没有要求strict V1。
辅助FP32末态旧strict失败单列；未外推另外七个模型或正式ATK。

有效task-only V1/V3/V1=2137.240/2026.580/2132.760µs，完整C64=2402.460µs，倍率
1.185475，独立PID guard过。改善本结构约5%，仍慢于当前最好约1530µs，不采用。
所有参数、冻结validator、五样本、collection-config/guard源码和实际对象SHA均保留。

完整源/对象、实际最小/compact上下文和raw profiler包在本地
outputs/kda-c32-autonomous/round-pair-cu/native-wu-mbeta-actual-v3-evidence.tar.gz，16620649B，
SHA256 d9b3c0354b665c54e30aa06acb2c8ed6ebb45f4847005cf026d16c2d84fd8de9。
archive.json映射原始文件SHA，manifest.json覆盖本目录。八项各自1.8仍未完成。

current-source保存加入可选诊断后的重编回执/四个Python工具和index审计。关闭trace的
当前对象与这里实际原精度/Task使用的V3对象逐字节同SHA
2f0e0184556f28fd30cd05bd98fc03c1ca4e50b68f87aa2fd66ac8c4d649fd8a。
29个可达编译源及builder对齐Git index；插桩对象的计数器/Task均不作为此性能结果。
