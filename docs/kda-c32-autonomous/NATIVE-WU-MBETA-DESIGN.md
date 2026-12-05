# M 的列缩放与完整 W/U 前向

V3 在完整 V1 架构中只改变 beta 操作数的构造：

```
Mb = BF16(M * beta[None, :])
W  = BF16(Mb @ Kplus)
U  = Mb @ V
Y  = BF16(U - W @ H)
```

beta 作用于 M 的列，真实数运算与原 M@diag(beta) 等价；BF16舍入位置改变，必须重新
通过原精度。状态Gamma/Delta、原始Q/K/V/g/beta输入、全T递推和完整输出都保留。
新开关 --wu-m-beta 默认关闭，仅可与 --wu-gamma 一起使用。

原M/A保留在record48..52KiB，Mb在68..70KiB、raw V在52..60KiB，W180..188KiB、
FP32 U188..204KiB。四槽204KiB和consumer scratch180KiB布局不变。缩放元素数从
两个32×128（8192）降到一个32×32（1024）；这不是FULL加速比的推算。

owner在原Solve/M/A的MTE3_S之后计算Mb，FP32 Mul的mask32/repeat32、行步长4个32B
block、beta重复步长0。UB work0..4KiB、Mb8..10KiB、rawV12..20KiB均相对WorkUb，
原mo在WorkUb+60KiB。rawV的MTE2与矩阵Vector运算并行；Mb经V_MTE3、rawV经MTE2_MTE3
保护，两个实际GM输出均MTE3_S退休才发原WU input token。peer仍在future lease前预发。
Cube读Mb和原Kplus/rawV；消费者等待真实Cube W/U FIX_S ProductsReady，未提前读产品。

短/长/弱门控非零初态真实因子CPU组合均原mixed过，FP64 NRMSE分别
0.004078934255、0.004226519278、0.006190002359，只作CPU可行性。
实际H4 32/672/完整16384 dense原FP64/mixed、poison/finite均过，完整NRMSE
0.004078925036。每次实际resident Mb/rawV逐uint8和W/U点积界均过；完整compact再次审计过。
新数学不要求与V1逐字节，不能把它的原精度通过转给其他七项。

task-only同context V1/V3/V1=2137.240/2026.580/2132.760µs，完整C64=2402.460µs，
倍率1.185475，guard过；较V1约5%改善但仍慢于当前最好V13约1530µs，不采用。
证据round-16；长模型/三段cu还没有此组合的NPU接受结论。下一步以独立插桩判断生产
与消费等待；插桩耗时不计作性能。全部八项1.8目标仍active，公开G5不变。
