# 原Native完整流水的八槽信用

状态：完整实现、编译与A3实测已完成。H4 dense V64+batch+gate-input已原精度/strict过，约1.63–1.64×。在此几何，H4四槽只有16个真实head/chunk记录，而P12拥有24个交替owner AIV；门禁可能限制未来真实Prepare的可见窗口。由四槽变八槽实际净收益仅0.5–1.0%，没有由slot数静态宣称速度。

数学、32chunk、P12/C8、L1状态、所有真实T/head/value输出、Prepare/score/solve/Corr/Y/Gamma/Delta全不变。每head8个180KiB record和8个1KiB metadata；slot=chunk%8，epoch=chunk/8+1。Free仍最后record MTE2及两Corr AV join后发布，single-Free若启用只减少镜像通知，不改变最后读者。

用独立NativeSlots8 header及私有entry，复制原完整Native控制流。原pc.h维持四槽；新header自己的三种epoch地址与原PrepareOwnedFactors helper均使用共享Slots8Layout，避免只改消费者slot却让全局旧helper仍按四槽写flag。固定owner的常驻beta索引可独立保留。

三epoch数组沿旧布局但每类都8槽：A=2*H*Bands，FreeBase=2*8*A*32，FactorBase=FreeBase+8*A*128+A*32，SolveBase=FactorBase+8*A*128。总flags=A*(448*8+32)，每head/band7232B；Gamma每head8*128=1024B。全flag字段128B隔离、不重叠，最后字段末端等于flags总范围。共享纯偏移头文件同时供实际kernel和CPU覆盖审计。

H4 V64 workspace=4*8*181KiB+8*180KiB+8*7232+4*1024+32KiB=7500288bytes。两UB metadata bank仍仅当前/下一job，无需8份UB；增加的是GM信用。初始8槽epoch0在原全局start barrier前写齐。原模型export=false无新增barrier，无CPU产品或预处理。

先共享epoch范围CPU证明、完整CANN编译，再32/672（至少跨8槽多代）/原16384原FP64/mixed、poison/finite、strict四槽同数学参考和实际每head末8槽Gamma；随后完整同chip Task/C64正反。默认四槽、四个cu获益路径和当前最快都保留。若不益，采本路径真实Free/Factor等待再改，不把半套供给当FULL结论。

实际门禁全部通过：CPU1728独立128B字段无别名/越界，32/672/16384原FP64/mixed、poison/finite、strict四槽与实际末8槽Gamma过；原正反guard过。正向1452.800us，对照1467.840/1463.500us；反向1479.660/1480.060us，对照1488.280us。完整倍率1.627–1.653，配对净益0.5–1.0%，workspace增加至7500288bytes。未达到1.8，不覆盖更快的其他配置。
