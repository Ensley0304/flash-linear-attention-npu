# H4 quartet 的不破坏输出关键链诊断

基线为从 `24620a1f` 精确集成的 2P:2C V64 quartet（本分支 `da35e67b`），仅 H4、T16K/T128K 定长启用；其余六项不启用 quartet。设备为 A2 Ascend910B3、CANN 9.2.0、物理 card 2。生产 wheel SHA256 `c9eab20052ecbb4448d084c77e651819ecdc64404681536a5988c675ed8ccd6a`，fused 对象 `3d773c6b931e9ea93db95d6ee4543530ca21914d66a139a395bc225fb61311c8`。从只读来源安装到本路线独立 venv，H4/T16K 对既有 FP64 已验 checkpoint 再次逐位相等。

## 采集方法与可靠性

`KDA_PC_TRACE_SAFE` 只用于私有诊断构建：它允许 quartet 在 `output_final_state=True` 时运行，但把可选 `final_state` 张量的前 12 KiB 用作独立 GM trace，**该张量不是有效 final state**。每个 MIX group 的 AIC 与两个 AIV 分别写独占的 256 B 记录；正常 attention 输出地址不变。生产构建没有定义此宏，仍拒绝 quartet 的 final-state 请求。诊断 wheel SHA256 `af411d8df53cf35f991a032e2147cdac0e637c4174c756e22150b7651c42b60e`，内嵌 fused 对象 `98792ce8fde6160590ddd529635410b87d315b610fbdd4ed8f2cf4cff9f62a41`。T16K/T128K 均读回 16×3=48 条有效记录；同输入 attention 输出对生产 checkpoint 逐位相等且无非有限值。原始记录在 `outputs/chunk-kda-c32-design/quartet-trace-h4t{16,128}.json`，远端亦保留。没有跨 group 相减 `GetSystemCycle` 时钟。

同机 H4/T128K 的生产完整融合任务预热1/采样2中位数 `18638.86 µs`；诊断构建的一次任务 `18817.12 µs`，约高 `0.96%`，只能证明这一次插桩的整体扰动较小，不能将诊断各段直接当作生产忙碌时间。T16K 的未插桩 `PipeUtilization` 两次采样任务 `2310.38/2347.76 µs`：AIV Scalar `1007.82/1013.70 µs`、Vector `475.35/475.36 µs`，AIC Fixpipe `217.92/217.77 µs`；这些是混合 16 个 group 的 op 聚合指标，不能判断单个角色的严格下界。原始 CSV 在 `outputs/chunk-kda-c32-design/quartet-s4-pipe-h4t16-card2.csv`。

## 角色自身的分段时间

下表取四个 head 的同角色中位数，以 T128K 稳态、`GetSystemCycle` tick 表示。P-even/P-odd 各处理 2048 个 chunk，C-V0/C-V1 各处理 4096 个 chunk；P 的数值除其**活跃** chunk 数，C 的数值除总 chunk 数。`FREE` 已包含在 P AIV 的 lookahead 内，不能重复相加；不同 group 的阶段可重叠，不能将它们横向相加。

| 角色与阶段 | tick / 对应活跃 chunk |
|---|---:|
| P AIC 等因子 / S1 score | 402 / 46–47 |
| P AIV lookahead（含 FREE）/ 其中 FREE 等待 / S2 | 375 / 197–199 / 63 |
| C AIC S3 / S8a / 等 M-A / S5 到 S8b / 等 state | 42 / 12 / 50–52 / 58 / 62 |
| C AIV 等 D / S4（含逐行 V 搬运）/ 等 Delta / S7 | 72–78 / 23 / 78–79 / 16 |

各 C AIC 的本地段相加约 `225 tick/chunk`，与本 group 记录的约 `225 tick/chunk` 一致；P AIC 每活跃 chunk约 `450 tick`，由于每 P 只处理隔块，相当于全局 `225 tick/chunk`。P AIV 约 `198 tick` 的 FREE 等待说明生产侧受四槽信用背压，但它是消费者完成后的表现，**不是可直接删去的 producer 纯空泡**。消费者自身仍有 S3/S8a、S4→S5→S6、Delta/state 递推与 M-A 等待；其 `state` 等待约 62 tick 与 `M-A` 等待约 51 tick 均在本地关键链上，但分别受另一 lane 和 producer 的真实工作约束。T16K 同结构量约 C `245 tick/chunk`，P `488 tick/活跃chunk`，方向相同。

## 单变量候选

quartet C AIV 的 S4 每个 16×64 V 半片当前发起 **16 次逐 token** 的 GM→UB `DataCopy`，而其地址是规则 BSND stride。H4 时每行 128 B、相邻行起点相距 1024 B，可用 `DataCopyParams{16,4,28,0}` 一次描述；源 gap `(1024−128)/32=28` 个 32 B，目的连续。它不改变 D、beta、Ccorr 的读写或 BF16 舍入，也不改变 flag/record 所有权。先只替换 quartet V64 分支的这 16 次搬运，保持其它六项原代码，先逐位精度后同机完整八项对比。该改动的可省上限只是约 23 tick 的 S4 **整个区间**，不能承诺由它独自填平当前约 18.6 ms 与 1.8×目标约 10.6 ms 的差距；若无实测收益便撤回。

### V strided DMA 的八项实测与撤回

候选 wheel SHA256 `e204e386ed64979fb920606ae5c3caf4cfe3fe14f4c72d04c81aa7b69fa16744`，融合 `.o` `6b969378619a145935595a7e744254ac5873f2abc46b7a49b7f01c78a966ffe0`。八项使用同一 seed `20261201` 与 FP64 已验 checkpoint 逐位相等，mismatch/nonfinite 均 0。A2 card2/CANN9.2.0 上 `msprof --task-time=l0 --ai-core=off`，预热 1、计时 2，中位 Task Duration；C64 是三次 launch 之和，C32 均一次 launch，H4 dense quartet BlockNum16。旧 quartet 安装于独立 venv，只在两项发生代码改变的 H4 dense 做同卡旧/新 A/B。设备占用在 26 次命令前后检查，52 条记录均为 idle。

| case | C64 µs | 固定稳定 C32 µs | 旧 quartet µs | V stride 候选 µs | C64/候选 |
|---|---:|---:|---:|---:|---:|
| H4 T16K dense | 2232.50 | 3695.11 | 2330.59 | 2328.29 | 0.959 |
| H4 T128K dense | 18913.54 | 30427.67 | 18372.42 | 18413.81 | 1.027 |
| H8 T16K dense | 2954.71 | 3750.80 | — | 2890.81 | 1.022 |
| H8 T128K dense | 23354.59 | 30417.58 | — | 22985.53 | 1.016 |
| H4 T16K varlen | 1891.49 | 2297.70 | — | 1807.34 | 1.047 |
| H4 T128K varlen | 16193.90 | 18838.45 | — | 14205.73 | 1.140 |
| H8 T16K varlen | 2738.59 | 2829.81 | — | 2507.93 | 1.092 |
| H8 T128K varlen | 22173.29 | 22606.19 | — | 20017.87 | 1.108 |

原始 `summary.json`、26 个 op_summary CSV 压缩包和 52 次占用检查在 `outputs/chunk-kda-c32-design/vstride-card2-{summary.json,csv.tgz,occupancy.jsonl}`；CSV 包 SHA256 `4116a572bcdd5968237a72e301b176bbd6b8eeadfad00aab7f381c162ff302d2`。八项精度原始日志同目录 `vstride-checkpoint-all8.log`。H4 dense 旧/新比为 `0.9990/1.0023`，均在采样波动内，未达到 1.8×。因此源码撤回 strided V 改动，保留这份失败实验依据，不将微探针收益外推。

## 下一单变量：quartet 消费者提前装载下一 chunk 投影因子

原 quartet 的 consumer AIC 在 `S8b(j)` 之后立即等 `StateReady(j)`，而 `Qplus/Kplus/Kres(j+1)` 的 GM→L1 装载延至下一轮 `S3(j+1)`。候选把三份投影因子在 `S8b(j)` 之后、等 state 之前装到**另一** L1 因子 bank；先等 producer 的 `factor_epoch(j+1)`，再读完整 P。这样只尝试把 GM→L1 搬运藏进已测约 62 tick/chunk 的同组 state 等待，不搬 S3、不改变 state 递推和 BF16 断点。若 factor 未及时准备，此等待会反向拖慢 state，因此仍须整核实测。

quartet 的 producer **group** 随 chunk 奇偶轮换，组内 AIV owner 每两个 chunk 轮换，所以生产者 AIV index 是 `8*head+4*((j+1)&1)+(((j+1)/2)&1)`；旧单 P/C 才是 `4*pair+((j+1)&1)`。现有 L1 的相邻 chunk 因子位于奇偶两 bank，S8b(j) 结束后当前 bank 的三个矩阵不再被读取；下轮 `S3(j+1)` 原位置跳过 Load，仍使用同样 NZ 表示。producer 槽的 FREE 要等消费者后续 S4 完成才释放，早装载读取在 FREE 之前完成；没有新增 GM record、UB/L1 容量、事件 ID 或 launch。其余六项继续原路由，默认回退与 CP/C64 不变。构建必须核对 staged kernel 与源码相等及 wheel 中嵌入 `.o` 变化，避免只改 Host 的假候选。第一次编译只改了 Host、staged kernel 未更新，生成的 wheel 已标无效；第一次实际启用新 kernel 的 H4T16 探针因误将下一 chunk 当成当前 `pair` 的 producer 而停滞，已仅停止自己的进程并修正上述地址。

修正后的私有 A2 wheel SHA256 `1d7126d2df5a6be5b060efa046b676299a8783645dba7c9bc0eb0eee67420d50`，两份 fused `.o` SHA256 `2aa541b59984ed925d05196156f9fdb29eaa3677d7884de718c72b34012fc4e7` / `64664c9742cae99cf32624c43e26ea819bb650a767cd152c04d86ac3e55b698e`，与无预取旧 quartet 不同。八项 Python checkpoint 在同输入 seed `20261201` 下逐位一致，mismatch/nonfinite 全0；H4/T16K 单独 smoke 正常返回并同步。原始精度日志在 `outputs/chunk-kda-c32-design/quartet-prefetch-all8-checkpoint.log`。

### 完整八项性能

A2 Ascend910B3 card2/CANN9.2.0，`msprof --task-time=l0 --ai-core=off`，每项预热 1、计时 2，表中是 Task Duration 中位数。C64 每次完整调用的 3 个 kernel 求和；新候选与固定稳定 C32 各只有 1 个 kernel。新候选 H4 dense BlockNum16，其他六项仍用原 P/C 的 16 或 20；旧 quartet 只在两项变化的 H4 dense 同卡同输入采样。26 份 op_summary 和 52 条采样前后 idle 检查已归档。

| case | C64 µs | 固定稳定 C32 µs | 旧 quartet µs | 预取候选 µs | C64/候选 |
|---|---:|---:|---:|---:|---:|
| H4 T16K dense | 2214.27 | 3600.84 | 2293.60 | 2203.28 | 1.005 |
| H4 T128K dense | 18896.28 | 30003.57 | 18236.47 | 17520.42 | 1.079 |
| H8 T16K dense | 2914.68 | 3726.60 | — | 2828.54 | 1.030 |
| H8 T128K dense | 23226.43 | 30147.12 | — | 22363.41 | 1.039 |
| H4 T16K varlen | 1889.52 | 2275.37 | — | 1717.30 | 1.100 |
| H4 T128K varlen | 16108.83 | 18776.13 | — | 13779.01 | 1.169 |
| H8 T16K varlen | 2678.26 | 2788.48 | — | 2449.09 | 1.094 |
| H8 T128K varlen | 21681.85 | 22560.85 | — | 19851.99 | 1.092 |

H4 dense 新/旧 `0.9606/0.9607`，证明这项下一代 L1 因子预取在两项上约省 3.9%。八项仍均未达到 C64/候选 `1.8`；该预取只作为显式实验路由保留，默认稳定路由及 C64/CP 均不变。原始 `outputs/chunk-kda-c32-design/prefetch-card2-{summary.json,csv.tgz,occupancy.jsonl}`，CSV 包 SHA256 `b542e4020951d3352ef7e580d3c1032967575526d7ab0b747f7b20d749d0002c`，八项精度日志同目录 `quartet-prefetch-all8-checkpoint.log`。注意其他六项代码未改，它们的数值是本轮同机比较，不能与上轮 V-stride 数据作因果比较。

### 预取版安全 trace 复核

私有诊断 wheel `3892f9113e089ed451d81a008331532653ed2733751cd71dc3df48b63e718dfb`，`KDA_PC_TRACE_SAFE` 宏使输出独立于 trace GM 地址。H4/T128K 同输入 attention 输出对 FP64 已验 checkpoint mismatch/nonfinite 皆 0，48/48 记录齐全。诊断单次任务 `18080.94 µs`，生产同卡该轮两次任务 `17556.28/17484.56 µs`、中位 `17520.42 µs`，诊断约慢 `3.2%`；仅把分段计时用于相对定位，不作为无扰动生产 busy 或理论下界。原始 `outputs/chunk-kda-c32-design/quartet-prefetch-trace-h4t128.json` 和 `quartet-prefetch-trace-msprof-h4t128.csv`。

以下均为各物理 group 本地 `GetSystemCycle` 累计后除本 group 的 chunk 数，未跨 group 相减。生产前的旧 quartet trace 与预取版 trace 是两个不同私有编译，比较仍受插桩扰动影响。

| 本地阶段 | 旧 quartet tick | 预取版 tick |
|---|---:|---:|
| producer AIC 全程 / 等因子 / S1，每活跃 chunk | 450.17 / 402.28 / 46.57 | 423.64 / 376.07 / 46.53 |
| producer AIV 全程 / FREE 等待 / S2，每活跃 chunk | 450.24 / 197.39 / 62.79 | 423.63 / 171.69 / 63.03 |
| consumer AIC 全程 / S3 / S8a，每全局 chunk | 225.20 / 41.46 / 11.70 | 211.94 / 31.29 / 11.69 |
| consumer AIC 等 M-A / S5 到 S8b / 等 state | 50.79 / 57.79 / 61.74 | 51.26 / 68.10 / 47.86 |
| consumer AIV 等 D / S4 / 等 Delta / S7 | 77.87 / 23.15 / 78.45 / 15.58 | 61.40 / 23.23 / 78.29 / 14.52 |

预取让下一代三因子从 S3 约 10 tick 移到被记录为 S5–S8b 的区间，后者增加约 10 tick，state 等待缩短约 14 tick；这与整核约 3.9% 提升方向一致。producer FREE 也随消费者变快而缩短约 26 tick/活跃 chunk，不能再把它解释为独立可删除开销。剩余 `M/A` 等待约 51、`Delta` 等待约 78、`S5–S8b` 含预取约 68 tick 都在依赖链上；单靠再搬一次 L1 装载、或再次提前通知，无法有证据地填平 H4/T128K 从 `17.52 ms` 到 C64/1.8 的约 `10.50 ms` 差距。下一结构应先改变消费者递推服务率或 producer/consumer 工作边界，并重新测当前生产关键链。
