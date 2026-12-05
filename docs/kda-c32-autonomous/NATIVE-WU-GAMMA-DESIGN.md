# W/U 与片上 Gamma 状态组合

本组合已完整NPU实测：H4 32/672/原短dense原FP64/mixed、poison/finite、实际W/U审计过，
但V1 Task2126.480µs慢于V13约1530µs，完整倍率1.139376。提前独立投影V2严格等V1，
Task2060.280µs、1.172074；M列缩放V3原精度过、Task2026.580µs、1.185475，均不采用。
见round-15/16及NATIVE-WU-MBETA-DESIGN.md。原先三组CPU可行性不是这些NPU结果的替代。
当前正用独立guarded插桩定位生产/消费等待，不将插桩Task作为加速比。
私有文件 native_wu_resident.h 和 raw14 wrapper保留在线Prepare/WU/Y/Gamma/Delta/H/O，
原驻留/G5不变。builder使用 --wu-gamma，严格只允许单head/band、packed Gamma、Y-full
及score-order0/1；强制W@H为FP32，原精度待验，不以CPU可行性替代。

旧 W/U FULL 回归不作
本组合的结论：这里保留已经实测的 Gamma/Delta Cube 累加及 BF16 L1 状态驻留，
移除消费链上的 beta correction 和 M×Corr/Y-local-Fix。优先 H4，因为当前 H4 的
完整 C64/C32 较低：统一版两cu约1.119/1.148，短dense新V13为1.565。
减少 consumer 往返比继续小通知更值得作为下一项实测假设。

## 数学与已有证据

```
W = BF16(M BF16(beta Kplus))       # producer Cube
U = M BF16(beta V)                # producer Cube, FP32 output
Y = BF16(U - W H)                 # consumer Cube + Vector
O = BF16(Qplus H + A Y)
Hnext = BF16(diag(BF16(gamma)) H + Kres^T Y)
```

Y 的舍入位置改变，不要求对旧 G5 逐字节，但必须原 CPU FP64/mixed。真实 NPU 因子的
CPU 组合模拟 `analyze_wu.py --variants wu_gamma_diag` 已通过 H4 短、长及弱门控非零初态，
NRMSE分别0.004170956769、0.004304021849、0.006233221793。弱非零不能与零初态 NPU
baseline 比，报告 baseline_nrmse=null。这些不是 NPU FULL 或速度证据。

## 完整 producer

P16/C4 H4、P12/C8 H8，先保留单 head / V128 consumer。四槽 record204KiB：原180K
字段不变，W180..188K BF16、U188..204K FP32；metadata4×1K放四槽后，head820KiB。
每head另有180K consumer scratch，flags布局3648H+512H，32K公共零矩阵。

沿用已验证 owned Prepare/Score/Solve 协议和 packed Gamma。owner 在 M/A 真正写回后
用现有 `WuPoolBetaOperands` 的 batch 实现生成 betaKplus 到 record.D、betaV 到
record.Ccorr；这些都是在线计算。另一AIV在任何 future-slot lease 阻塞之前预发 W/U
input token。Cube 等两个 input token，再用已有 SmallProduct32 计算 W、U，不生成
F/B/negative-K、不做未使用的 U→BF16 额外转换。

Cube 的 W/U FIX 真退休后，才发布独立 ProductsReady（可复用本族的 SolveEpoch even
位置；不能仍由 Vector 提前发布）。Gamma/M/A此前已写完，所以 ProductsReady 也保护
这些字段。保留 producer W/U-done token排空协议，避免下一轮覆盖正在使用的 L0/L1。
不能让 peer 先卡 future lease，Cube 又等 peer 当前 input token。

## 完整 consumer

第一版直接等 ProductsReady，再读W/Qplus/Kres/A/Gamma。W×H产生 FP32 D并通知Vector；
同一份H L0B供E=Qplus×H、Gamma×H复用。Vector读当前record.U和D，执行FP32减法、
BF16 Cast、写私有Y scratch并发布Y-ready；不再计算beta correction。

Cube读Y GM→L1→L0B，直接做Delta和O累加，没有M×Corr和Y L0C→L1 Fix。
状态仍从L0C直接BF16 Fix到另一代L1。L1可复用现有144KiB划分，L0A64/L0B56/L0C128K；
Vector现有80K足够，U FP32和D FP32必须分离。不要为了省空间让U覆盖仍活跃的D。

Free只能在Y-ready证明两AIV U读者已完成、且AIC所有W/Q/Kres/A/Gamma GM读取经MTE2_S
真退休后发布。producer自己的WU读者在ProductsReady前已退休。state-FIX后的全局
FIX_MTE1/FIX_MTE2排斥仍保留；去掉Y-local-FIX不代表可以删掉state的L1排斥。
初态和每个cu边界重置、可选每seq辅助末态导出沿用统一驻留版，完整T不切成多个launch。

## 实测门槛

先CPU可行性报告留档；实现必须覆盖全部 Prepare/WU/Y/H/O，单raw14 MIX。
先32/672、H4短原CPU/mixed、poison/finite、实际W/U dot界，再与当前统一驻留/C64
同context Task-only配对。成本包括新增producer beta操作、WU读写、等待与发布，
不能只数 consumer 少了一个MMAD就宣称收益。H8和长/三段cu分别验证；快case可独立采用，
慢case保留当前最好。最终八项各≥1.8、正式适配/ATK与正确fallback仍未完成。
