# H4 dense quartet：producer W/U 预制、consumer L0C 初值候选

## 新确认的 DAV2201 API

此前 `pc-wu-transform-feasibility-2026-12-03.md` 假定 producer 的任意
FP32 U 不能合法预装 L0C，因此将完整 W/U 路线按额外 GM Z/Y 往返
否决。此假定需修正：A2 CANN 9.2.0 与 A3 CANN 9.3.0.P009 的
`asc/impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h:401–419`
都实现公开 `DataCopy` 的 **L1→L0C FP32→FP32**，目的 L0C 要
1024B 对齐。GM 中的 U 可先以 `Nd2Nz` 载入 L1，再以 `DataCopy`
载入 L0C，`Mmad(cmatrixInitVal=false)` 在其上累加。相反，两版的
`FixpipeL0C2UBImpl` 明确不支持，L0C→L1 Fixpipe 也不允许
FP32→FP32；S6 的 FP32 Delta 仍需 GM 交给 AIV，不能混同这两条
能力。

## 数学与精度

原消费链：`D=Kplus·S`（FP32），`C=BF16(β⊙(V−D))`，
`Y=BF16(M·C)`。候选 producer 预制
`U=FP32(M·BF16(β⊙V))` 和
`W=BF16(M·BF16(−β⊙Kplus))`，consumer 用
`Y=BF16(U+W·S)`。这里的负号在 producer 的 βKplus 输入形成；
MMAD 使用 BF16 W 和 BF16 S，累加到预装 FP32 U 的 L0C。
实数域是同一式，但 βV/βKplus 与 W 提前舍入、原 C 的
`V−D` 舍入时点消失，**不承诺逐位等价**。仍须直接以原八项
Python/FP64 阈值验证，尤其 T131072 递推 state；不能用旧 checkpoint
逐位门禁否决数值允许的重排，也不能自行放宽阈值。

仅 H4、B1、K=V128、定长 T16384/T131072、2P:2C quartet 设内部
opt-in。两个 producer 交替负责偶/奇 chunk，共享一个 `(head,slot)`
ring；每个负责 chunk 的 producer 必须生成给两个 V64 consumer 的
完整 W 和 U。H4 变长及 H8 的六项继续精确 a16 路由，公开接口、
默认 RunFixed、C64/CP 回退和一次 launch 不变。

## 每 slot 与片上驻留

原 180 KiB record 中六因子、M/A、Score、D、Ccorr、Delta、State
的旧偏移不动。H4 dense opt-in 在后部追加：

| 字段 | 偏移 KiB | 大小 KiB | 写者→最后读者 |
| --- | ---: | ---: | --- |
| W，BF16 32×128 | 180 | 8 | producer AIC→两个 consumer AIC 的 W GM→L1 |
| U，FP32 32×128 | 188 | 16 | producer AIC→两个 consumer AIC 的各 V64 GM→L1 |
| βKplus，BF16 32×128 | 204 | 8 | producer 两 AIV 各 16 token 行→producer AIC |
| βV，BF16 32×128 | 212 | 8 | producer 两 AIV 各 16 token 行→producer AIC |

新 record stride 220 KiB，四槽/head 新增160 KiB/head；host
workspace、kernel ring/head stride 必须按同一个 opt-in bit 同步增加，
metadata 仍每槽 1 KiB。producer AIC 可复用其不做 state 投影的
`ML1/KplusL1/CcorrL1` 区存 M/βKplus/βV，L0A M 2 KiB、L0B
βKplus/βV 最大 8 KiB、L0C Short 16 KiB 依次生成 W、U，
每次 Fixpipe 真完成再复用。consumer 新增 U 的两代 L1 FP32
各 8 KiB，总 L1 从 200 到 216 KiB；W 可占旧 KplusL1，
S3 已被替换而不再读旧 Kplus。consumer 以 `Nd2Nz` 将 U 的
64 列从 128 列 row-major GM 分段送 L1，随后 L1→L0C Short；
只有 U 装载完成后才能执行 W@S 的 `cmatrixInitVal=false` MMAD。
保留 S8a E、S6 Delta 和 S8b 输出原 BF16 边界。

## 发布与释放

1. producer 两 AIV 写完整 βKplus/βV 半行并以各自 MTE3 完成后，
   各发本组独立 `VecReadyWUInput`；owner S2 写 M/A GM 完成并发布
   solve epoch 后发自己的 W/U 输入 ready。不能让 AIC 因等 W/U
   阻住生成这次 S2 所需的 S1 score。
2. producer AIC 已完成当前 S1 score，等两个 W/U 输入 ready，
   搬入 M/βKplus/βV，依次生成 W/U；两次 Fixpipe 和 GM 写都完成
   才向两 consumer 的各自 AIV 发布独立递增 `WU-ready` epoch。
   consumer AIV 观察后通知本组 AIC。不能把旧 M/A-ready 当 W/U-ready。
3. consumer AIC 的当前 state GM→L1 与 W/U ready 可并发等待；
   只在 W/U 完整 ready 后加载 W/U，做一次 W@S+U 得 Y，再
   依次保持原 S8a、S6、S8b；两个 consumer 各读完 W/U GM 后
   才能允许 producer 重写 slot。旧 FREE 已证明 projection 因子
   最后读完成后发布，新增 W/U 的最后读必须纳入 FREE 证明。
4. 四槽代际、同 launch 初始化、两 producer chunk 奇偶所有权、
   每组 AIC+2AIV 的 CrossCore flag 计数均保持无环；任何 flag
   均不能在 DMA 真完成前发布。变长不进入新路径。

本文件是实现前的受控候选，不是已编译、精度或性能结论。完成后先
两项 H4 dense 直接 FP64，再八项路由核查与单 launch，最后同卡
`a16c8d70`/C64 V2 完整调用 A/B。若 H4 两项精度失败或未加速，
撤回 opt-in kernel，保留上述 API 事实与失败证据。

## 2026-12-03 A2 实机诊断与结论

隔离编译和测试目录：`/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/pc-wu-l0c-20261203`。
目标为 Ascend910B3/CANN 9.2.0，物理设备 2；仅在私有 venv 启用
`KDA_A2_C32_DEV=1` 直通 Arch22 路由，没有修改公共默认门禁。
H4/T16384 dense 的完整调用能返回，但原 Python/FP64 精度不通过，
因此没有做性能结论，也没有把它提升为默认路径。

对同一输入，单独跳过首块 L0C 预装与 W@S，直接用 producer 生成的
BF16 U，首块与已验 a16 路径的 RMSE 为 `3.77e-5`、相关系数
`0.99868`。保留 L0C 预装、仅跳过首块 W@S 时，首块 RMSE 升为
`4.83e-3`。所以这次的首要错误在 U 的 L0C 预装链，不能归咎于
W@S 的数值重排。

目标 CANN 的 `kernel_operator_data_copy_impl.h:401–419` 列出的
L1→L0C 类型包含 FP32→FP32，却不包含 BF16→FP32；前一轮
BF16 U→FP32 L0C 的调用与搬运字节数均错误。改用 FP32 U NZ、
FP32 GM→L1→L0C 后，仍然在跳过 W@S 的首块得到 `9.60e-3`
RMSE；额外加入 MTE1→FIX 完成事件后为 `2.48e-2`。这排除了
“只缺一条事件就能修复”的简单解释，但**尚未证明** FP32 GM NZ
与 L0C 16×16 NZ 的实际排布等价，也未排除 producer FP32
Fixpipe 输出布局错误。诊断版本输出并非生产正确性或性能证据。

FP32 后两轮对应私有 wheel SHA256
`ceaff4628d1c93081a61bec0a0d488a119b6cf901b1e4f77910ac42f88aa4621`
和手工替换的 OPP `.o` SHA256
`8bc3b4ee9032c536a3c9294b6e20943dad897fc8996a1e6abe4a1e61644b03d2`、
`c1617d2aa833965ff572f96a521831a54275e73dddb09e7953beef63cb1e69ca`。
原始 `baseline.pt`、`wu-bypass-first.pt`、`wu-skip-mmad-first.pt`、
`wu-fp32-nz-skip-first.pt`、`wu-fp32-nz-event-skip-first.pt`、
编译和 Python 日志均留在上述目录。隔离实验分支保留源码；
主路线不启用这条不正确的 opt-in。

进一步用与上述同一 seed、同一量化输入的仓内 `_reference_impl`
仅计算首个 32-token chunk，直接比较了保存的 BF16 U 绕过 L0C
结果，而非只和 a16 输出比较。a16 首块相对 FP64 的归一化
RMSE 为 `0.00393648`；直接 U 为 `0.07260068`，约为前者
`18.44` 倍。这个诊断说明当前 βV 预制和提前 BF16 舍入本身也
显著偏离原数值路径；即使修复 L0C 搬运，**当前 BF16 U 公式/舍入
顺序仍不能作为精度已通过的候选**。该判断只针对首块和当前
BF16 U 实现，不把它外推为所有可能的 FP32 W/U 重排都失败。
复现脚本保留在
`outputs/chunk-kda-c32-design/pc-wu-firstchunk-fp64.py`。
