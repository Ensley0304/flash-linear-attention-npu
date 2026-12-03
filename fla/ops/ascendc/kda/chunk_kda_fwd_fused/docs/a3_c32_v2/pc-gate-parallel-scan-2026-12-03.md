# S0 gate 前缀并行扫描候选

基线 `a16c8d70` 的 `ActivateSafeGatePrefix32` 对每个 key 通道分别
计算 32 token 的 FP32 inclusive prefix。gate 是 `[32,128]`，
所以每个元素的指数不同；不能把因子 Exp 简化为每行一个标量。
现实现按 token 顺序做 31 次 128 元素 Add，每步有一次
`PIPE_V` 屏障。这条递推在单个 producer AIV 的 S0 中串行。

候选只替换 prefix scan：步长依次为 1、2、4、8、16；每步将
前 `step` 行复制到目标缓冲，并对后续行计算
`dst[t,k]=src[t,k]+src[t-step,k]`。输入和输出在现有
`gate` 与 `gateScratch` 两个互不别名的 16 KiB UB 区之间交替，
五步后从 scratch 复制 16 KiB 回 gate。每步的所有 Add 输入
来自另一缓冲，因此不存在同一向量指令内部读写重叠。五步只需
五个阶段屏障；算术约 `31+30+28+24+16=129` 行 Add，
多于旧 31 行，但可减少约 26 次串行发射/屏障。没有新 GM、
UB、事件、launch 或 head 路由。

FP32 加法结合顺序改变，后续 `Exp` 和 BF16 因子可能变化，
不能使用逐位一致作为唯一门禁；须跑原 Python/FP64 阈值的
八项，并确认无非有限值及单 fused launch。先在隔离 Arch22
P/C opt-in 编译、测 H4/T16K 直接精度，再测八项；精度通过后
在同物理设备比较 candidate/a16/C64 V2 完整 Task Duration。
默认 RunFixed、C64 和 CP 不改。若并行 scan 因更多 Add 或
数值重排无收益，撤回实验，保留本设计和原始结果。

历史核对：`validation.md` 已记录同一五级 scan 在早期单组
RunFixed 路径的八项 FP64 与完整 msprof，性能仅小幅波动，
未进入稳定分支；源码 patch 为
`outputs/chunk-kda-c32-design/gate-scan-experiment-20261202.patch`。
本次仅隔离测试现行 P/C chunk-owner producer 的 S0，
因为生产/消费服务率和 S0 所在依赖链已变。只有与当前 a16
同卡配对出现可信收益才保留；不把旧单组结果重报为新收益。

## A2 隔离实验结果

2026-12-03 在 `chenlinxin@179.166.1.3` 的 Ascend910B3、
CANN 9.2.0、`ASCEND_RT_VISIBLE_DEVICES=2`（`npu-smi` NPU 2 / Chip 0）
完成八项 Python/FP64 检查。归一化 RMSE 按 H4T16/H4T128/H8T16/H8T128
顺序，定长为 `0.00413612/0.00422867/0.00420949/0.00414047`，
三段变长 `cu=[0,T/8,3T/8,T]` 为
`0.00413570/0.00422854/0.00420879/0.00414044`；无非有限值。
测试脚本只报告 FP64 指标，不含独立 ATK 阈值断言，故这里只记录
与已接受 a16 数值水平一致，不把脚本退出码写成新的精度阈值。

候选正式私有 wheel SHA256 为
`25e77e31e72262d285d09433e05809b2c9d333b8f14d6a062149d17aa8b4d0eb`。
两个 fused `.o` SHA256 为 `8a570e2b...` / `014f2db0...`，
host tiling 库为 `022fc0e5...`；均与八项精度所用的手工安装产物
逐文件哈希相同。a16 固定 wheel 的 fused `.o` 为
`f3fa7834...` / `04d7033b...`。两轮性能使用同卡、同输入 seed，
均为 warmup 2、采样 5 次的 `msprof` Task Duration 中位数；
候选每次一条 fused kernel，C64 每次 Prepare+FwdH+Finalize 三条。
原始 `op_summary_*.csv`、占用日志及脚本留在服务器私有目录
`/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/pc-gate-scan-20261203/`；
工作区 `flan` 根目录下的本地摘要为
`outputs/chunk-kda-c32-design/pc-gate-scan-a2-card2-candidate-c64-summary.json`
与 `pc-gate-scan-a2-card2-a16-summary.json`。

| 路径 | H/T | scan μs | a16 μs | C64 μs | scan/a16 | scan/C64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4/16K | 2172.28 | 2160.74 | 2215.38 | 1.0053 | 0.9805 |
| 定长 | 4/128K | 17138.76 | 17082.16 | 18962.60 | 1.0033 | 0.9038 |
| 定长 | 8/16K | 2713.56 | 2711.06 | 2862.90 | 1.0009 | 0.9478 |
| 定长 | 8/128K | 21599.80 | 21506.08 | 23170.00 | 1.0044 | 0.9322 |
| 变长 | 4/16K | 1686.36 | 1681.52 | 1890.00 | 1.0029 | 0.8923 |
| 变长 | 4/128K | 13231.04 | 13261.46 | 16161.68 | 0.9977 | 0.8187 |
| 变长 | 8/16K | 2417.66 | 2450.38 | 2696.60 | 0.9866 | 0.8966 |
| 变长 | 8/128K | 19134.18 | 19688.90 | 21665.60 | 0.9718 | 0.8832 |

五级 scan 在五项上无收益或稍退，H8 变长两项有 1.3%/2.8%
改善，仍远低于每项相对 C64 ≥1.8× 的目标。小样本差异尚未做
A/B/A 复核，因此本候选只保留隔离 opt-in 与原始证据，**不进入
默认路由**。它减少约 26 次 prefix 屏障，但增加约 98 行 Add，
对完整 producer/consumer 服务率没有结构性改善；后续优化应
针对已验证的 S4/M/A 汇合与 state 递推交接，而非继续微调
gate scan。
