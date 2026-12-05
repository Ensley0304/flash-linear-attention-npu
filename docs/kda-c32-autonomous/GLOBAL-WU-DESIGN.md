# 全部40个AIV供给完整Cube Y

当前事实：V6完整Cube Y从2031降至1777us，原精度通过，但仍慢于H4最佳V13。
原结构的消费端AIV已不做逐块工作；H8仍仅24个生产AIV。新的可验证假设是将40个
AIV独立用于Prepare/Solve，扩大供给，在同一MIX内保持原Cube生产/消费分工。
尚无本路径NPU结果，不从静态核数或旧trace外推速度。

## 数学与职责

Wn/Ub/Y/Gamma/Delta的全部数学、BF16舍入、L1/L0区域与V6相同。
各AIV独立处理job=2*group+lane+40*n，不依赖同组另一AIV推进。每块先等所有band的
Free，再Prepare、在线Gamma、等待Score、Solve、在线正负Mb/rawV、发布OperandReady。
Cube生产核以job=group+P*n读取因子，写真实Score，等真实操作数后生成Wn/Ub。
消费者仍按原head/band顺序生成所有输出和状态；cu边界实际清零，不截断历史。

## 四槽生命周期

每head/slot的已有epoch空间重新分工，布局不扩大：FactorEpoch偶数位=因子退休，
SolveEpoch奇数位=Score的FIX_S退休，GammaEpoch=全部Gamma/M/A/正负Mb/V的MTE3_S退休，
SolveEpoch偶数位=Wn/Ub的FIX_S退休。消费者仅等最后的ProductsReady。
每band Free偶数位由消费者最后一次record MTE2_S后发布；新AIV等齐全部band。
绝不发没有读者的本地hardware flag；直接复用SignalScoreReady=false模板，因子数学不改。
GM slot代际=chunk/4+1；AV的本地bank=(job/40)%2，Cube的bank=(job/P)%2，二者独立。

静态等待链：Free->Factor->Score->Operand->Products->Free；前四chunk不等Free，
后续只能在前代最后读者释放后进入。AV/Cube工作编号均递增，首批真实job有独立AV覆盖，
不需要未来job反过来推动当前job。仍须用32/672/完整及奇数cu实测闭环。

## 初态与辅助导出

初始化前所有消费者对应的AV只写各自scratch[148..180KiB]初态，原SyncAll后才能读取。
随后这些AV也参加供给。Cube消费不再等待逐块/边界AV flag；每个cu直接从不变初态区
重载零状态。单seq非零初态保留，多seq非零继续由私有wrapper拒绝。
export=true时每seq末BF16态写scratch[seq*32KiB]，至多3seq，和初态区不重叠。
整个前向结束后全核SyncAll，再由AV转FP32到原final。export=false不写辅助态、不加尾barrier。
这些产品均本次FULL在线产生；原模型输出和计时属性不变。

## 验证与回退

私有独立header/entry，builder的--wu-global-vectors显式打开，公开默认G5不变。
先H4 bands2：32/672/完整原CPU FP64/mixed、poison/finite、strict已验V7 Cube Y、实际产品审计；
再Task-only V7/global/V7+C64。随后H8 bands1/2、长和真实cu。源码/对象SHA、原CSV和foreign守卫
完整保存。任意正确性失败定位修复；无净益保留证据但不替换当前最好。

## 后续单独的score前看候选

Global V1 H4 bands2已过32/672/完整原精度、strict V7与实际产品审计，Task1958.260us，
对照1788.820/1787.740us，完整倍率1.230899，无净益不采用。H8 V1仍在原runner中验证。
下一假设只针对Cube在Score后等待操作数的bubble，不从40 AIV数量推断收益。

独立global_wu_ahead.h/entry保持原数学：启动Score0，每次在当前WU前计算下个真实Score，
随后当前WU；尾部只排空最后WU。两套Score L1 bank与WU区域互不重叠，真实FIX_S后才发布。
只有ceil(P/H)<4才前看：所等下块Free最多依赖当前chunk之前的读者，避免P>=4H自等当前WU。
H4 bands1 P16等情况仍串行，不靠大于常驻资源的barrier。所有job真实，无填充或额外历史重放。
这可以把Solve/操作数往返藏在下一Score计算中，但额外GM查询/排队也可能抵消收益，需完整测量。

首次把helper加入原文件的V2虽然编译通过，默认关闭对象SHA变化，未移植V1验收、未运行NPU。
现V3改独立header并恢复V1源逐字节；关闭时重编与已用V1对象同SHA，保留V2负向编译证据。
先H8 bands2 32/672/完整原精度+strict V1，再同context V1/V3/V1 Task+C64，尚无速度结论。

V1的H8 bands1与2实际原精度均过，但Task2318.340/6450.080us回退，见round-21。
V3已完整通过32/672/16384原精度、strict V1与实际产品审计，原guard过，Task3224.560us，
对照6440.340/6442.960us，约一半；完整C64倍率0.933734，仍不采用。
这证明该完整路径中前看有真实净益，不把局部重叠当最终目标。

V4仅加大同一队列距离，D=min(请求distance,floor(3H/P))，先发Score[0,D)，
稳态Score[n+D]后WU[n]，尾部只排空真实WU。所有Score经FIX_S退休后复用两套Score L1，
不与WU区域重叠。ceil(DP/H)<=3严格小于4槽，未来Free最多等当前chunk之前的读者。
默认distance1重编与已用V3对象逐字节相同。H8 bands2可D6，bands1可D2，H4 bands2可D1。
此刻V4已过32/672/16384原精度、strict V3与实际审计，Task仍需核runner/guard，不能提前报速度。
