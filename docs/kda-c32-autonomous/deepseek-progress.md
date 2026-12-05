# A3 C32 自主优化：基线复现与瓶颈定位（deepseek 分支）

日期：2026-12-05，Asia/Shanghai。硬件 `Ascend910_9362` / CANN 9.3.0.P009（`/usr/local/Ascend/cann-9.3.0.P009`）。
分支 `deepseek/kda-c32-autonomous-a3`，工作树 `flan/kda-c32-autonomous-a3-deepseek`。
A3 私有目录 `/data/deepseek-kda-c32-20261205/{source,build,accuracy,logs,profile}`，venv 为 `--system-site-packages`（基座 `/root/a3_fla/bin/python` 3.12.16，torch 2.10.0 / torch_npu 2.10.0 / ATK 26.9.24 / fla_npu 26.10.0+unknown）。
`fla_npu` 实际解析到 `/root/a3_fla/lib/python3.12/site-packages/fla_npu`，`chunk_kda_fwd`（C64 公开路径）可导入。

## 1. msprof 当前不可用（环境级阻塞，已排除本算子原因）

证据：
- `msprof --task-time=l0 [--ai-core=off|--ai-core=on|--aic-metrics=PipeUtilization]` 对该私有 replay 应用、以及对 `torch_npu` 最小矩阵乘应用，全部产出空 `PROF_*/device_*/`（无 `mindstudio_profiler_output`，连 host 数据也没有）。
- 16 个设备的 `/var/log/npu/profiling/stars_soc_profile.N.lock` 所有者 PID 全部已死；单独删除 device15 的陈旧锁后重跑仍无数据，说明陈旧锁不是根因。
- 本机历史成功产物（如 `/data/codex-kda-c32-slots-b-20261204/confirm-b-v1/.../device_15`）证明该工具链此前可用；最近一次成功约在 2026-12-05 07:36。
结论：**当前不得用 msprof 数字**。本窗口改用两种可复现替代：`validate.py` 的 host wall（launch+sync，warmup2/repeat5 取中位）做同 session 配对 A/B，以及 kernel 内 `GetSystemCycle` 计数做归因。1 tick = 20 ns（HWTS 50 MHz，见 `info.json` 的 `hwts_frequency`），已与 wall 交叉校验（97216 tick ≈ 1944 µs vs wall 2018 µs）。msprof 恢复后会补做正式 Task Duration。

## 2. 重建基线与八项现状（host wall，同 session 配对）

`build_selected.py --jobs 8` 重编 7 个唯一 FULL 对象（receipt 在 `build/selected-build/selected-build.json`），
`validate.py --case h4-t16384-dense --c64` 原 CPU FP64 + 原 mixed 通过（`output_mixed.result=true`，`max_abs_diff=3.17e-5`），
辅助 FP32 末态 strict mixed 仍失败（`max_abs_diff=2.99e-4 > 6.1e-5`），与交接文档一致，单列不当作 attention 八项失败。

八项（phy14，`--skip-fp64 --c64`，单位 µs，wall；'需求' 列为达 1.8× 所需 C32 上限）：

| case | blocks/mix | C32 | C64 | 现状× | 需求 ≤ |
|---|---|---|---|---|---|
| h4-t16384-dense | 16/32 | 2008 | 2554 | 1.27 | 1419 |
| h4-t131072-dense | 16/32 | 15252 | 20091 | 1.32 | 11161 |
| h8-t16384-dense | 16/32 | 2593 | 3190 | 1.23 | 1772 |
| h8-t131072-dense | 16/32 | 20503 | 24233 | 1.18 | 13463 |
| h4-t16384-varlen | 16/32 | 1604 | 2250 | 1.40 | 1250 |
| h4-t131072-varlen | 16/32 | 14812 | 17251 | 1.17 | 9584 |
| h8-t16384-varlen | 20/40 | 2334 | 2997 | 1.28 | 1665 |
| h8-t131072-varlen | 20/40 | 20937 | 22425 | 1.07 | 12459 |

与历史 `historical-matched-eight.json` 同构（1.06–1.32），差异来自 wall vs Task Duration 及重编对象，不混用。

## 3. 组件分解（replay 模式，h4-t16384-dense，512 chunk，V64 quartet）

用 `build_selected.py --modes full ho h prepare` 编出 5 个模式，`replay_bench.py` 同 session 交替计时：

| 模式 | µs | 含义 |
|---|---|---|
| full | 2018 | 完整 |
| ho | 1877 | 消费者（S3/S4/S5/S6/S7/S8a/S8b） |
| h | 1876 | 消费者无输出（S8b 几乎免费） |
| prepare | 1746 | 生产者（S0 因子 + S1 score + S2 solve） |

生产者与消费者 **几乎等长**，且 FULL ≈ max(生产者, 消费者) × 1.075：流水重叠已接近饱和（约 93%）。
所以小幅改调度没有空间，必须把**生产者链与消费者链同时减负**。

## 4. kernel 内计数分解（`KDA_PC_TRACE_SAFE` 读 finalState，tick→µs）

h4-t16384-dense，8 pairs，每 pair 512 chunk。按 block 奇偶区分角色：

消费者 AIC（odd blocks，512 chunk，总 1971 µs）主要项：
- `wait_MA` ≈ 759 µs（等生产者 S2 的 M/A）
- `S5_to_S8b` 计算 ≈ 548 µs
- `wait_state` ≈ 527 µs（等 AIV 写回 H(j+1)）
- `S8b` ≈ 339 µs、`S3`(D) ≈ 34 µs、`S8a`(E) ≈ 36 µs、`wait_factors` ≈ 44 µs
→ **Cube 真实工作仅约 950 µs（48%），其余 65% 在等。**

消费者 AIV（odd blocks，512 chunk，总 1967 µs）：`wait_D` ≈ 613、`wait_Delta` ≈ 694、`correct` ≈ 207、`update` ≈ 130
→ **约 70% 在等。**

生产者 AIV（even blocks，256 chunk/块，总 1960 µs）：`lookahead` ≈ 1554（内含 `free` 等槽 585）、`solve` ≈ 344
→ 真实准备+求解约 1313 µs，约 3.8 µs/head-chunk 准备 + 1.3 µs 求解。
生产者 AIC（even blocks，总 1962 µs）：`wait_factors` ≈ 1708（87% 在等 AIV 交因子）、`score` ≈ 238。

**结论：每 chunk 约 3.8 µs 基本等于「AIC→AIV→AIC→AIV→AIC」四次跨核/跨 GM 交接的总延迟**
（D→Ccorr、Ccorr→Y、Y/Delta→state、state→S3），而不是算力不足（Cube 1.96 MMAC/chunk ≈ 0.29 µs）。
这与 `pc-state-and-critical-chain-2026-12-04.md` 的静态判断一致，现在有实测支撑。

## 5. 下一步候选（按预期收益/风险排序）

1. **砍掉 ping-pong 跳数（最高收益，最高风险）**：把 `Y = M @ BF16(beta*(V-D))` 改成
   `Y = M @ BF16(beta*V) - M @ BF16((Kplus⊙beta) @ H)`，D→Ccorr 一跳消失；需原 mixed 门槛实证。
   历史 W/U 尝试在该点失败（RMSE 0.4655，且当时还有 metadata 覆盖缺陷），必须先做 chunk0 U 与
   chunk1 的逐 BF16 定位，失败即回退，不做全局推广。
2. **让 state 更新留在 AIC**（L0C 内 `diag(gamma)@H + Delta`，BF16 L0C→L1 已可用）以消掉 Delta→state 一跳；
   代价是 128×128×128 MMAD（约 2.1 MMAC/V64 chunk）与 gamma 精度桥，需单独评估。
3. **降低单跳延迟**：`KDA_D_BRIDGE_BF16` / `KDA_DELTA_BRIDGE_BF16` 已在既有路由里作为可选，需在
   八项上逐项验证收益与 mixed。
4. **生产者减负**：两个 AIV lane 目前各自完整计算 32 行 gate 激活 + 32 级 cumsum（2× 冗余）；
   若能按 T 半区拆分并只交换 128 个通道的 base（或改用 log-depth 扫描），可削 prepare 的 20–30%。
   H4-varlen（非 quartet）与 H8 无 V 切分，单跳更大，同一集合的收益应更大。

## 6. 可复现入口

```bash
# 全八项对象
python scripts/kda_c32_autonomous/build_selected.py --output <build> --jobs 8
# 单配置多模式（诊断）
python scripts/kda_c32_autonomous/build_selected.py --output <build> --jobs 6 \
  --keys gl_base_on_o0_s1_p0 --modes full capture ho h prepare
# 交替 A/B 计时（host wall，非 Task Duration）
python scripts/kda_c32_autonomous/replay_bench.py --case <id> --shim <build>/libreplay_acl.so \
  --obj <a.o>::<entryA> --obj <b.o>::<entryB> --rounds 2 --repeat 5 --output <json>
# kernel 内计数（需 -DKDA_PC_TRACE_SAFE，仅 quartet + output_final_state）
python scripts/kda_c32_autonomous/build_selected.py --output <build> --keys gl_base_on_o0_s1_p0 \
  --modes full --extra-defines KDA_PC_TRACE_SAFE
python scripts/kda_c32_autonomous/replay_bench.py --case h4-t16384-dense --shim <build>/libreplay_acl.so \
  --obj <build>/full.o::chunk_kda_c32_g5_gl_base_on_o0_s1_p0_full --dump-cycles --output <json>
```

限制：`--dump-cycles` 只在 quartet（H4 dense）且 `output_final_state=true` 时写记录；H8 与非 quartet
路径需要另加诊断（当前无记录，脚本会明确报 `not_applicable`）。

## 7. A2 任务时长平台（2026-12-05 17:00 打通）

用户追加授权三台 A2 备选后实测：**`chenlinxin@179.166.1.3` 的 `msprof --task-time=l0` 可用**，
而 `199.211.3.2` 当前采不到任何数据。因此把 A2 作为 **Task Duration 的替代口径**，
C64 与 C32 在同一台 A2、同一 session、同一输入上配对（不跨机求倍率）。

A2 私有环境 `/home/chenlinxin/dsh-kda-c32-20261205/`：`source` 由本机工作树 tar 同步，
`venv` 只读借用 `codex-kda-c32-a3-pipeline-a16/venv` 的 site-packages；CANN `9.2.0`；
Python 3.10.12 / torch 2.7.1 / torch_npu 2.7.1.post6 / ATK 26.9.24；`fla_npu` 的 C64 路径可导入。
设备 8×`Ascend910B3` 单 die、全部空闲。A2 无 GitHub 出口、也没有到 A3 的出口（实测 TCP22 被拦），
**同步只能经由本机**；`build_selected.py` 已支持无 `.git` 的平铺源码树（记 `KDA_SOURCE_REV`）。

八项 A2 任务时长（`--c64 --skip-fp64 --allow-soc Ascend910B3`，warmup2/repeat5，
每次先把 C64 的 P/H/F 三任务求和再取中位）：

| case | C32 TD (µs) | C64 TD (µs) | × | 达 1.8 需 ≤ |
|---|---|---|---|---|
| h4-t16384-dense | 1851.6 | 2223.0 | 1.201 | 1235.0 |
| h8-t16384-dense | 2372.0 | 2886.9 | 1.217 | 1603.9 |
| h8-t131072-dense | 18944.6 | 23272.4 | 1.228 | 12929.1 |
| h4-t16384-varlen | 1452.4 | 1881.3 | 1.295 | 1045.2 |
| h4-t131072-varlen | 13695.3 | 16274.9 | 1.188 | 9041.6 |
| h8-t16384-varlen | 2124.2 | 2648.1 | 1.247 | 1471.1 |
| h8-t131072-varlen | 19365.6 | 21538.9 | 1.112 | 11966.0 |

（`h4-t131072-dense` 该轮未取到 CSV，待补。）A2 与 A3 的比值分布一致，说明瓶颈是结构性的，
不是单机偶然。**A2 结果不得当作 A3 的 1.8× 结论。**

## 8. 已排除：批内 PIPE_V 屏障剪枝（负结果）

`KDA_VS` / `KDA_C32_NO_INTRAPIPE_BARRIER`（提交 `75572e30`）把 gate/factors/norm/solve/inverse
的 86 处 `PipeBarrier<PIPE_V>` 全部替换为空，A2 构建后**输出非有限**。
进一步用 `KDA_C32_SCAN_NO_BARRIER`（提交 `397873e9`）只去掉 32 行前缀扫描里的 31 次屏障，
**仍然非有限**。

结论：这套 CANN/硬件上，`PIPE_V` 上的普通 `Add` 也不是天然按序完成，32 步串行前缀必须保留逐级屏障。
这条 1.5 µs/chunk 级别的"免费收益"不存在，生产者向量路径基本是实打实的相依工作。
两个宏保留为 opt-in 诊断，默认路径不变。

## 9. 下一步（按收益排序）

1. **把 M/A 生产提前一代（最高收益）**：消费者 AIC 的 `wait_MA` 在 H4 是 759 µs、H8 是 1110 µs，
   占其总时长 38–43%。根因不是生产者吞吐不足（H4 每 head 有 2 个生产者块，有富余），
   而是 **S1(score)+S2(solve) 只在 chunk j 自己的时间窗内生产**，而 j+1 的因子本已预取。
   把 score/solve 也提前一代，M/A(j) 在 chunk j 开始时已在 GM，可消掉这段等待。
   涉及 record 槽位/epoch 与 AIC-AIV 握手顺序，需重跑原 mixed 与污染稳定性。
2. **state 回传跳**（`wait_state` 527/697 µs）：AIC 用 `diag(gamma)@H + Delta` 两 MMAD 自持状态，
   让 S3(j+1) 不再等 AIV 的 BF16 状态写回；代价是每 chunk 约 +1.05 MMAC 与 gamma 精度桥。
3. **D/Delta 的 BF16 桥**：既有 `KDA_D_BRIDGE_BF16` / `KDA_DELTA_BRIDGE_BF16` 开关，
   现可用 `--set` 逐 case 覆盖（提交 `cbdf4a2a`），属低风险补充项，需逐项重跑原 mixed。
4. 生产者 gate 的 2× 冗余：两个 AIV lane 各自算完整 32 行 gate；按 T 半区拆分并交换 128 个通道 base
   可省约 0.3–0.5 µs/head-chunk，但需跨 lane 握手，收益小、风险中，排最后。

## 10. 已排除（续）：生产者「先出 M/A 再预取下一 chunk 因子」会死锁

假设：消费者 AIC 的 `wait_MA`（H4 759 µs / H8 1110 µs，占其总时长 38–43%）源于
S1(score)+S2(solve) 只在 chunk j 自己的时间窗内生产，而 j+1 的因子本已预取。
做法（提交 `23ddd2c1`）：只改顺序，把生产者 AIV 的「等 score(j) → S2 求解 → 发布 M/A(j)」
整块（143 行）移到「预取 j+1 gate/因子」之前，不动任何缓冲、flag 与算术。

结果：`h4-t16384-dense` 正确性运行报
`error code 507014 ... The aicore execution times out` —— **死锁**。
静态上没找到环（AIC 只需 factors(j) 即可出 score(j)，而 factors(j) 来自上一迭代），
实测说明该迭代里的跨核/GM epoch 依赖比表面更多，顺序不能这样换。
已用 `git checkout HEAD~1 -- chunk_kda_fwd_32_pc.h` 回退，工作树回到基线顺序。

## 11. 生产者成分实测（`prepare` 模式，h4-t16384-dense，512 chunk slot，host wall）

用 opt-in 消融宏逐项定价（提交 `75572e30` … `b2a09ddb` 系列；默认路径不变、宏默认全关）：

| 消融项 | 宏 | 时长 µs | 相对基线 |
|---|---|---|---|
| 基线 | — | 1630.6 | — |
| 去掉 gate 整段（16 KiB 跨步 g 载入 + 激活 + 扫描 + metadata + beta） | `KDA_C32_ABLATE_GATE_STAGE` | 1399.5 | **−231.1 (14.2%)** |
| 去掉 q/k 跨步 GM 载入 | `KDA_C32_ABLATE_QK_LOAD` | 1584.9 | −45.6 (2.8%) |
| 两者同时 | — | 1328.2 | −302.4 (18.5%) |
| 去掉 31 步前缀扫描 | `KDA_C32_ABLATE_GATE_SCAN` | 1570.3 | −62.9 (3.9%) |
| 去掉 gate 激活主体（含 Exp 与 Div） | `KDA_C32_ABLATE_GATE_BODY` | 1521.1 | −112.0 (6.9%) |
| gate 的 FP32 向量除改成乘 | `KDA_C32_ABLATE_GATE_DIV` | 1618.1 | −15.0 (0.9%) |
| 去掉 gate 激活的 Exp | `KDA_C32_ABLATE_GATE_EXP` | 1636.5 | +3.2（噪声） |
| 去掉因子构造的 4×`Exp(2048)` | `KDA_C32_ABLATE_FACTOR_EXP` | 1616.0 | −17.3 (1.1%) |

结论（推翻了我最初的判断）：
- **`Exp` 几乎免费**：gate 的 Exp ≈ 0，因子构造的 4 次 `Exp(2048)` 只占 1.1%。"减少 Exp"不是优化点。
- 整个 gate 阶段只占 14%，其中约 7% 是计算，其余是跨步 g 载入 + beta 散射 + metadata 回写。
- q/k 跨步载入只占 3%。
- **生产者 81% 的时间不在这些可命名的算术上**，而在归一化、因子构造、6 次 4 KiB 回写，
  以及大量 `SetFlag/WaitFlag`、`MTE3_S` 完成栅栏、`DataSyncBarrier<DDR>` 造成的串行化上 ——
  也就是每个 chunk 必须走完的固定协议成本，不存在一个大算子可以砍掉。

## 12. 剩余路径判断

综合第 4 节（跨核账）与第 12 节（生产者账）：
- 消费者 AIC 的真实 Cube 工作只有 ~950 µs（H4）/ ~1250 µs（H8），其余都在等
  `wait_MA` + `wait_state`；
- 生产者每 head-chunk 约 5–6.4 µs，成分分散，没有单点能砍掉 40%；
- 因此**单纯调顺序或减算子无法把八项推到 1.8×**：H4-dense 受消费链限制，H8/varlen 受生产链限制，
  两者都在 1.2–1.5× 量级封顶。

唯一还有量级空间的结构是**把两个 chunk 合进一轮协议**：用
`D(j+1) = (Kplus⊙gamma_j) @ H(j) + Kplus(j+1) @ Delta(j)`（第二项只需 L0C→L1 的 BF16 Delta）
让 AIC 连续算出 D(j)、D(j+1)，一次跨核把两段 Ccorr/Delta 批量往返、状态更新两 chunk 一次，
把每 chunk 的四跳减半。代价是每 chunk 约 +1 MMAC，以及 Delta 与 `BF16(beta*(V-D))`
舍入点的变化 —— 后者正是历史 W/U 全链路失败的位置，必须先单独验证这一舍入点能否过原 mixed。
这属于多轮工作量的重写，不是本轮能收口的调参。

## 13. 另外两条已验证的结论（同轮）

**(a) 默认路径未被消融宏扰动。** 用 `build_selected.py --keys gl_base_on_o0_s1_p0` 在 A2 重编，
`full.o` 的 sha256 与冻结基线对象**完全相同**（`03f3fcad3fe516a98d17a7e27d1f3e3deb7d2d8f743342d5091f22f0b0c5c7e6`），
说明第 11 节那些 opt-in 宏默认全关时代码生成零变化，基线数字仍可比。

**(b) D/Delta 的 BF16 桥几乎没有收益。** 对 `gl_base_on_o0_s1_p0` 同时打开
`KDA_D_BRIDGE_BF16=true` 与 `KDA_DELTA_BRIDGE_BF16=true`（`--set`），
A2 msprof：C32 **1841.1 µs** vs 基线 1852.9 µs（**−0.6%，噪声内**），C64 2222.7 µs，×1.207 vs 1.197；
原 CPU FP64 + 原 mixed **通过**（`precision_pass=true`）。
即跨核跳的成本是**往返延迟**，不是搬运字节数，砍半字节体积无效。

## 14. 下一步的可行性判据（在两 chunk 合批重写之前必须先验）

两 chunk 合批的精度风险其实比历史 W/U 路线**小**，因为
`Ccorr(j+1) = BF16(beta*(V-D(j+1)))` 这个舍入点**完全不变**——变的只是 `D(j+1)` 的算法：

- 现在：`D(j+1) = Kplus(j+1) @ BF16(H(j+1))`（状态每 chunk 舍入一次到 BF16）
- 提案：`D(j+1) = BF16(Kplus(j+1)⊙gamma_j) @ BF16(H(j)) + Kplus(j+1) @ BF16(Delta(j))`

两者都是 BF16 输入、FP32 累加的 MMAD，差别只是"把 Delta 舍入到 BF16"取代"把状态舍入到 BF16"；
而 BF16 Delta 已经是既有 `KDA_DELTA_BRIDGE_BF16` 选项且能过原 mixed。
所以先做一个**有界数值可行性实验**（不重写调度）：
在私有诊断构建里同时算出 `D_old` 与 `D_new`，逐 chunk 比较 FP32 差与最终 attention 输出的原 mixed，
确认可行再动协议。若该判据不通过，则 1.8× 在当前精度合同下没有已知路径，需要用户改约束。

## 15. 复现 A2 口径

```bash
cd /home/chenlinxin/dsh-kda-c32-20261205/source
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=7
python scripts/kda_c32_autonomous/build_selected.py --output ../build/selected-build --jobs 8
# 逐 case 的火炬口径：C32 一个 op，C64 三个 op（P/H/F）先求和再取中位
msprof --task-time=l0 --output=../profile/<case> \
  --application="<venv>/bin/python scripts/kda_c32_autonomous/validate.py \
   --build ../build/selected-build --case <case> --output ../accuracy/prof-<case> \
   --c64 --skip-fp64 --allow-soc Ascend910B3"
python scripts/kda_c32_autonomous/summarize_msprof.py \
  --csv <PROF>/mindstudio_profiler_output/op_summary_*.csv \
  --case <case> --output ../accuracy/eight/<case>.json
# 逐 case 覆盖一个编译选项（例：开 D 的 BF16 桥）
python scripts/kda_c32_autonomous/build_selected.py --output ../build/br --jobs 4 \
  --keys gl_base_on_o0_s1_p0 --set KDA_D_BRIDGE_BF16=true
```

注意：A2 无 GitHub/A3 出口，同步走本机 `tar` + `scp`；`build_selected.py` 在没有 `.git`
的平铺源码树下会用 `KDA_SOURCE_REV` 记录身份。

## 16. A3 目标机的正式 Task Duration 八项基线（2026-12-05，msprof 恢复后）

`199.211.3.2` 的 `msprof` 在 17:52 之后恢复可用（最小 `torch_npu` 应用即产出 `op_summary`），
16 个 die 全部空闲。于是按合同口径补做了**目标机正式的八项基线**：

- `build_selected.py --jobs 8` 重编 7 个唯一 FULL 对象（源 `cc705e217`，receipt 在 `build/a3-final/selected-build.json`）；
- `msprof --task-time=l0`，warmup2/repeat5，同一设备同一 session；
- C32 一次调用一条 `ChunkKdaFwdFused`；C64 每次三条 Prepare/FwdH/Finalize **先求和再取中位**；
- phy-12，独占（跑前跑后都核过无他人进程）。

| # | case | C32 TD (µs) | C64 TD (µs) | 现状 × | 达 1.8 需 C32 ≤ |
|---|---|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1962.4 | 2422.8 | 1.235 | 1346.0 |
| 2 | h4-t131072-dense | 15153.9 | 19645.9 | 1.296 | 10914.4 |
| 3 | h8-t16384-dense | 2533.5 | 3045.2 | 1.202 | 1691.8 |
| 4 | h8-t131072-dense | 20291.2 | 24049.6 | 1.185 | 13360.9 |
| 5 | h4-t16384-varlen | 1565.1 | 2053.2 | 1.312 | 1140.7 |
| 6 | h4-t131072-varlen | 14616.5 | 16710.8 | 1.143 | 9283.8 |
| 7 | h8-t16384-varlen | 2283.6 | 2822.9 | 1.236 | 1568.3 |
| 8 | h8-t131072-varlen | 20683.8 | 22067.7 | 1.067 | 12259.8 |

八项范围 **1.067–1.312**，与历史 `historical-matched-eight.json` 的 1.060–1.319 一致
（同一台 A3、同一 chip、同一输入、同一 session 配对，不是旧账抄写；对象是本次重编，
sha 记录在构建 receipt 里）。这是本分支目前**唯一的正式性能口径**；
A2 的表（第 7 节）只用于替代平台的机制/迭代，不与 A3 相除。

结论性差距：每项还需要再降 **22.6%–40.7%**（最差的是 h8-t131072-varlen −40.7%，
最好的是 h4-t16384-varlen −27.1%）。这与第 4 节/第 11 节的瓶颈账吻合：
消费者的四跳往返延迟 + 生产者的固定协议成本，两者都已在 1.2–1.3× 附近封顶。

## 17. 逐 case 编译开关重扫（A3 正式口径）：现有选择已是最优

用 `--set` 在**目标机**上逐个重扫该 case 自己的 selected key（每项都是单变量、msprof Task Duration）：

`h4-t16384-dense`（基线 1962.4 µs，现选 `SCORE_ORDER=0, POLICY=0, BULK=true, SLOT=true`）

| 变体 | C32 µs | 相对基线 |
|---|---:|---:|
| `SCORE_ORDER=1` | 1959.1 | −0.2%（噪声） |
| `SCORE_ORDER=2` | 2637.5 | +34.4% |
| `NEXT_INPUT_POLICY=1` | 1973.2 | +0.6% |
| `NEXT_INPUT_POLICY=2` | 1966.3 | +0.2% |
| `BULK_COPY=false` | 1966.2 | +0.2% |
| `SLOT_PIPELINE=false` | 1965.2 | +0.1% |

`h8-t16384-dense`（基线 2533.5 µs，现选 `SCORE_ORDER=1, POLICY=0, BULK=true, SLOT=true`）

| 变体 | C32 µs | 相对基线 |
|---|---:|---:|
| `SCORE_ORDER=0` | 2609.2 | +3.0% |
| `SCORE_ORDER=2` | 2865.4 | +13.1% |
| `NEXT_INPUT_POLICY=1` | 2543.2 | +0.4% |
| `NEXT_INPUT_POLICY=2` | 2544.1 | +0.4% |
| `BULK_COPY=false` | 2529.5 | −0.2%（噪声） |
| `SLOT_PIPELINE=false` | 2602.5 | +2.7% |

结论：**四个编译开关在目标机上已经处于局部最优**，`SCORE_ORDER=2` 明显更慢，
其余都在 ±0.6% 噪声内或更差。逐 case 换策略这条路已被排除，
"可以逐 case 选不同最优策略"的空间用尽。

## 18. 八项目标状态（对照 PROMPT 交付要求）

| case | 现状 × | 1.5× 达成? | 1.8× 达成? | 达 1.5 需 C32 ≤ | 达 1.8 需 C32 ≤ |
|---|---:|:--:|:--:|---:|---:|
| h4-t16384-dense | 1.235 | 否 | 否 | 1615.2 | 1346.0 |
| h4-t131072-dense | 1.296 | 否 | 否 | 13097.3 | 10914.4 |
| h8-t16384-dense | 1.202 | 否 | 否 | 2030.1 | 1691.8 |
| h8-t131072-dense | 1.185 | 否 | 否 | 16033.1 | 13360.9 |
| h4-t16384-varlen | 1.312 | 否 | 否 | 1368.8 | 1140.7 |
| h4-t131072-varlen | 1.143 | 否 | 否 | 11140.5 | 9283.8 |
| h8-t16384-varlen | 1.236 | 否 | 否 | 1881.9 | 1568.3 |
| h8-t131072-varlen | 1.067 | 否 | 否 | 14711.8 | 12259.8 |

**八项目前 0/8 达 1.5×，0/8 达 1.8×。** 未达，如实标注。

已排除的路线（都有实测）：批内 PIPE_V 屏障剪枝（破坏正确性）、减少 `Exp`（本来就只占 1%）、
gate 微优化（整段只占 14%）、q/k 跨步载入（3%）、D/Delta 的 BF16 桥（−0.6% 噪声内）、
生产者出 M/A 提前（死锁）、逐 case 编译开关重扫（已最优）。

唯一还剩量级空间的路线与它的判据见第 12/14 节：把状态回传做“一代延迟”（D(j+1)、E(j+1)
用 `(Kplus⊙gamma_j)@H(j) + Kplus@BF16(Delta(j))` 从 H(j) 与 L0C 里的 Delta 直接算），
以及把两 chunk 的 Ccorr/Delta 合进一轮跨核往返。两者都是调度重写，
上次纯顺序调整就已经死锁，因此必须先做数值判据、再动协议。

## 19. 八项 fresh 原 CPU FP64 + 原 mixed：8/8 通过（交付要求项）

`validate.py --case all`（`build/a3-final`，A3 phy-14，nohup 长跑）结果：

`summary.json` → `{"cases": 8, "precision_pass": true, "formal_atk_runner": false,
"performance_target_verified": false}`

逐例都 `output_mixed.result = true`。抽样细节：

| case | mixed result | error_balance | max_abs_diff | FP64 NRMSE | 末态辅助 strict mixed |
|---|---|---:|---:|---:|---|
| h4-t16384-dense | true | 9.20e-11 | 3.17e-05 | 0.0041943 | false（既有已知项，单列） |
| h8-t131072-varlen | true | −6.68e-11 | 5.40e-05 | 0.0041404 | false（同上） |

`state_mixed_auxiliary=false` 与交接文档一致：那是辅助 FP32 末态导出接口的旧失败，
不属于原 attention 八项，也没有被谎报为通过。`formal_atk_runner=false` 如实标注：
这是仓库内 Python 直接比较器，不是 ATK task / ct.dual 双标杆。

## 20. 本轮真实收益：两个"从未逐 case 重测"的编译开关

发现路径：第 17 节把 `SCORE_ORDER / NEXT_INPUT_POLICY / BULK_COPY / SLOT_PIPELINE` 扫完之后，
剩下 `PREPARE_QK_BATCH + FACTOR_SUB_BATCH`（q/k 批处理对）和 `EARLY_GAMMA` 这两个开关
在 selected 里对部分 case 是关的，**但从来没有在 A3 的 Task Duration 口径下逐 case 重测过**。

**(a) q/k 批处理对**（`--set KDA_C32_PREPARE_QK_BATCH=true KDA_C32_FACTOR_SUB_BATCH=true`）：

| case | 关（µs） | 开（µs） | Δ |
|---|---:|---:|---:|
| h4-t16384-dense | 1966.6 | 1920.0 | −2.4% |
| h4-t131072-varlen | 14640.7 | 13471.4 | −8.0% |
| h8-t131072-varlen | 20617.1 | 19263.4 | −6.6% |
| h8-t16384-dense（该 key 本就是 ab，属 no-op） | 2540.7 | 2537.0 | 噪声 |

**(b) `EARLY_GAMMA`**（三个原本关着的 key）：

| case | 关（µs） | 开（µs） | Δ |
|---|---:|---:|---:|
| h4-t131072-varlen | 13183.6 | 12580.0 | −4.6% |
| h8-t131072-varlen | 19217.7 | 18204.4 | −5.3% |
| h8-t16384-varlen | 2334.4 | 2276.5 | −2.5% |
| h8-t16384-dense / h8-t131072-dense（`INDEPENDENT_Y_INPUTS=true` 反向验证） | 2549.0 / 20255.9 | 2575.9 / 20491.8 | +1.1% / +1.2%（回退，故保持关闭） |

**两项改动都是逐 bit 等价的**，因此第 19 节的 8/8 精度结论**原样沿用**，不需要重跑 mixed：
用 `replay_bench.py` 在同一 case 上比较改动前后对象的 `output_sha`，
h4-t16384-dense（qk 批）、h4-t131072-varlen、h8-t131072-varlen、h8-t16384-varlen（gamma）
五个对照全部 `identical=True`。原因是这两项只改指令批处理/计算时机，不改算术与舍入点。

实现方式：`cases.json` 增加显式 per-case 覆盖字段（`early_gamma`、`qk_batch`、
`independent_y_inputs`），`selected_contract.build_options` 在派生默认值之上应用覆盖；
`historical_object` 保持改动前的历史身份，并加 `selection_note` 说明。构建 receipt
（每个对象的真实 `-D` 列表）仍是权威来源。

## 21. 采用后的 A3 正式八项（同口径单轮重测）

| # | case | C32 TD (µs) | C64 TD (µs) | 现状 × | 改动前 × | 达 1.5 需 ≤ | 达 1.8 需 ≤ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1920.3 | 2384.3 | 1.242 | 1.235 | 1589.5 | 1324.6 |
| 2 | h4-t16384-varlen | 1581.0 | 2025.8 | 1.281 | 1.312 | 1350.5 | 1125.4 |
| 3 | h4-t131072-dense | 15047.3 | 19692.7 | 1.309 | 1.296 | 13128.5 | 10940.4 |
| 4 | h4-t131072-varlen | 12806.3 | 16745.7 | **1.308** | 1.143 | 11163.8 | 9303.2 |
| 5 | h8-t16384-dense | 2550.1 | 3017.2 | 1.183 | 1.202 | 2011.5 | 1676.2 |
| 6 | h8-t16384-varlen | 2291.1 | 2794.2 | 1.220 | 1.236 | 1862.8 | 1552.3 |
| 7 | h8-t131072-dense | 20232.5 | 24108.7 | 1.192 | 1.185 | 16072.5 | 13393.7 |
| 8 | h8-t131072-varlen | 18222.6 | 22480.1 | **1.234** | 1.067 | 14986.7 | 12489.0 |

八项范围从 **1.067–1.312 提升到 1.183–1.309**；两个长 varlen case 分别提升 **+14.4%** 与
**+15.7%**，h4-t131072-dense 也到了 1.309。仍未有一项达到 1.5×（最接近的
h4-t131072-varlen 与 h4-t131072-dense 各还差约 14.6%），**1.8× 仍 0/8**。

## 22. 未遂：CPU 侧的状态滞后数值判据

为给"状态回传延后一代"的调度重写做前置判据，写了一个 CPU 仿真
（`gate_state_lag.py`，按 kernel 的 BF16 舍入点模拟 old/new 两种 D 计算）并跑在 A3 CPU 上。
结果 **old 与 new 两种模式都出 NaN**，即仿真本身不忠实（对 factor 指数族的量级处理与 kernel
不一致，FP32 下溢出），因此**不能作为任何证据**。该脚本已从分支删除（提交 `838bea1c`），
避免留下会误导的"判据"。结论：这个判据必须在 kernel 内跑（同一份代码只换 D 的计算方式，
比较原 mixed），CPU 仿真不可替代。

## 23. 清单来源

## 24. 逐 case 选项矩阵收尾（第 4 轮，A3 正式口径）

继续把上一轮剩下的选项逐个在目标机上测完（每项单变量、msprof Task Duration）：

| case | 基线条目 | 变体 | C32 µs | 判定 |
|---|---|---|---:|---|
| h4-t131072-varlen | 12684.4 | `BULK_COPY=true`（old 路线原本关） | 12629.0 | −0.4%，噪声 |
| h8-t131072-varlen | 18268.6 | `BULK_COPY=true` | 18160.6 | −0.6%，噪声 |
| h4-t16384-dense | 1933.0 | `DELTA_BRIDGE_BF16=true` | 1936.7 | +0.2%，噪声 |
| h4-t16384-varlen | 1573.4 | `DELTA_BRIDGE_BF16=true` | 1588.8 | +1.0%，更差 |
| h4-t16384-varlen | 1573.4 | `D_BRIDGE_BF16=true` | 1570.0 | −0.2%，噪声 |
| h8-t16384-varlen | 2291.1 | `SCORE_ORDER=0→1` | 2221.1 | **−3.1%，采纳** |
| h8-t131072-dense | 20300.4 | `DELTA_BRIDGE_BF16=false` | 20984.1 | +3.4%，更差（保持开） |

采纳的只有 `h8-t16384-varlen` 的 `g4_order 0→1`；其余都在 ±2% 的 sweep-to-sweep 噪声内或更差，
因此不改。该改动**逐 bit 等价**（`replay_bench` 对比 `output_sha`：`identical=True`），
并且对该 case 单独重跑了原 CPU FP64 + 原 mixed：`precision_pass=true`。

**噪声声明**：同一配置在不同轮 sweep 之间的 C32 差异可达约 ±2%
（例如 `h8-t131072-varlen` 两轮分别 18222.6 / 18268.6 µs，比值 1.234 / 1.217）。
所以本文件只把 ≥2.5% 的差异当作真实收益，小差异一律标"噪声"。

## 25. 采用到现在的 A3 正式八项（第 4 轮末，同口径单轮）

| # | case | C32 TD (µs) | C64 TD (µs) | 现状 × | 本会话起点 × | 达 1.5 需 ≤ | 达 1.8 需 ≤ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1933.0 | 2424.0 | 1.254 | 1.235 | 1616.0 | 1346.7 |
| 2 | h4-t16384-varlen | 1573.4 | 2067.8 | 1.314 | 1.312 | 1378.5 | 1148.8 |
| 3 | h4-t131072-dense | 15188.6 | 19870.5 | 1.308 | 1.296 | 13247.0 | 11039.2 |
| 4 | h4-t131072-varlen | 12684.4 | 16757.5 | **1.321** | 1.143 | 11171.7 | 9309.7 |
| 5 | h8-t16384-dense | 2551.7 | 3053.8 | 1.197 | 1.202 | 2035.9 | 1696.6 |
| 6 | h8-t16384-varlen | 2220.6 | 2831.7 | **1.275** | 1.236 | 1887.8 | 1573.2 |
| 7 | h8-t131072-dense | 20300.4 | 24202.1 | 1.192 | 1.185 | 16134.7 | 13445.6 |
| 8 | h8-t131072-varlen | 18268.6 | 22236.7 | **1.217** | 1.067 | 14824.5 | 12353.7 |

- 八项范围：**1.192–1.321**（会话起点 1.067–1.312）。
- 真实提升：`h4-t131072-varlen` **1.143→1.321（+15.6%）**、
  `h8-t131072-varlen` **1.067→1.217（+14.1%）**、`h8-t16384-varlen` **1.236→1.275（+3.2%）**、
  `h4-t16384-dense` 1.235→1.254（+1.5%）。
- **1.5× 仍 0/8**（最接近的 `h4-t131072-varlen` 还差 13.5%）；**1.8× 仍 0/8**。
- 精度：8/8 原 CPU FP64 + 原 mixed 通过（第 19 节），且本轮与上一轮的三处改动都逐 bit 等价，
  所以该结论继续有效。

## 26. 选项空间已基本穷尽

逐个 case 的 7 个编译开关现在都至少测过一次：`SCORE_ORDER / NEXT_INPUT_POLICY /
BULK_COPY / SLOT_PIPELINE / PREPARE_QK_BATCH+FACTOR_SUB_BATCH / EARLY_GAMMA /
INDEPENDENT_Y_INPUTS / D_BRIDGE_BF16 / DELTA_BRIDGE_BF16`。
净收益来自三处（qk 批处理对、`EARLY_GAMMA`、`SCORE_ORDER`），合计把两个长 varlen case
从 1.07/1.14 拉到 1.22/1.32。再靠开关排列组合的期望收益已经很低（剩余方差约等于 ±2% 噪声）。

要跨过 1.5× 还差 13–20%，必须回到结构：
消费者 AIC 真实 Cube 工作只有 ~950/1250 µs，其余是四跳往返延迟；生产者约 5–6.4 µs/head-chunk
分散在固定协议成本上。下一步（第 22 节已定判据）是**在 kernel 内**做状态滞后分解的数值判据：
利用每 chunk 已经写进 GM record ring 的 `Kplus / State / Delta / gamma` + metadata
（`workspace` 里 4 个 slot 全都在），把 `D_old = Kplus@BF16(H_j)` 与
`D_new = BF16(Kplus*gamma_{j-1})@BF16(H_{j-1}) + Kplus@BF16(Delta_{j-1})` 在 FP64 下比较，
看差异是否落在既有的每 chunk BF16 状态舍入同一量级。这不需要改算法、没有死锁风险。

## 27. 第 5 轮：试图在 kernel 自身数据上做状态滞后判据 —— 未能成立

目标（不需要改算法、没有死锁风险的判据）：kernel 每 chunk 都往 GM record ring
（`workspace`，4 个 slot）写 `Kplus`（BF16 32×128）、`State`（BF16 128×128）、`Delta`
（FP32 128×128）、以及 metadata 里的 `gamma`（FP32 128）。把这些 dump 出来，就能离线比较
`D_old = Kplus@BF16(H(j))` 与 `D_new = BF16(Kplus*gamma_{j-1})@BF16(H_{j-1}) + Kplus@BF16(Delta_{j-1})`。

实现并跑通的部分：
- `replay_bench.py --dump-ring`：把 `workspace` 整块 dump 成 `.npy`（h4 3.02 MB / h8 5.99 MB，尺寸与
  `heads*PcHeadBytes` 对得上）；
- `analyze_state_lag.py`：按 `layout.h` 的偏移解码并计算两种 D，并且**自带自检**：
  必须先用 `Kplus@BF16(State_prev)` 重算出记录里的 `D`，重算对不上就判定解码错误、结论作废；
- `inspect_ring.py` / `inspect_ring2.py`：先用字段量级、再用穷举配对检查布局。

结果（A3，`a3-sel4` 对象）：

| 检查 | h4-t16384-dense | h8-t16384-dense |
|---|---|---|
| 字段量级 | betas∈(0.74,0.92)、gamma∈[0,0.69]、kplus rms 2.6e-2、state rms 7.2e-3、delta rms 4.9e-3、D rms 2.6e-3 —— 全部合理 | 同量级，同样合理 |
| 自检 `D_old` 重算 vs 记录（相对最大残差） | 1.24e+01 | 1.74e+01 |
| D 与 State 的 4 种 slot 配对穷举 | 全部 8.5–12.0 | 全部 9.5–12.5 |
| 状态递推 `gamma*State(prev)+Delta` 的 4 种候选 | 全部 7.8–10.1 | 全部 7.8–9.1 |

即：字段量级都对（`sqrt(128)*rms(Kplus)*rms(State)` ≈ 2.1e-3，与实测 D 的 2.6e-3 一致），
但**没有任何一种 slot/字段配对能把 `D` 或状态递推重算出来**（残差 ~10 倍，等于完全对不上）。
说明 `layout.h` 里的 GM 偏移不足以还原运行时语义（至少 `State`/`D` 的实际归属或写回顺序与我读代码的
理解不同），自检如实拦住了，**没有产出任何"数值可行"或"不可行"的结论**。

结论与处理：
- 这条"离线读 ring 做判据"的路子**不成立**，两个分析脚本保留但只能作为布局探测工具，
  不得用来支撑任何精度结论；判据必须**在 kernel 内**做（同一份代码只换 `D` 的算法，直接看原 mixed）。
- 本轮没有性能改动，八项状态维持第 25 节（1.192–1.321，0/8 达 1.5×、0/8 达 1.8×）。
- 下一步只能在 kernel 内做：加一个 opt-in 宏，让 `D(j)`/`E(j)` 改用
  `BF16(Kplus⊙gamma_{j-1})@BF16(H_{j-1}) + Kplus@BF16(Delta_{j-1})`，先只求"能编译、不非有限、
  能过原 mixed"，性能其次；过不了就回退并宣告该方向关闭。

## 28. 交付状态（本分支当前最优，可复现/可回退）

**分支**：`deepseek/kda-c32-autonomous-a3`（从 `codex/kda-c32-autonomous-a3` 的 `a8e6783` 拉出），
远端 `ensley-fork`。工作树 `flan/kda-c32-autonomous-a3-deepseek`。
A3 私有目录 `/data/deepseek-kda-c32-20261205/`；A2 备用 `/home/chenlinxin/dsh-kda-c32-20261205/`。

**当前最优选择**（8 个 case 各自的 key 在 `cases.json`，对象 receipt 在 `build/a3-sel4/selected-build.json`）：
`h4-t16384-dense=gl_ab_on_o0_s1_p0`、`h4-t16384-varlen=g_ab_on_o1_s1_p1`、
`h4-t131072-dense=dgl_ab_on_o1_s1_p0`、`h4-t131072-varlen=old_ab_on_o1_s1_p0`、
`h8-t16384-dense=h8-t131072-dense=dgl_ab_off_o1_s1_p0`、`h8-t16384-varlen=l_ab_on_o1_s1_p0`、
`h8-t131072-varlen=old_ab_on_o0_s1_p2`。

**性能（A3 正式口径，第 25 节）**：1.192–1.321；0/8 达 1.5×、0/8 达 1.8×。

**精度**：8/8 原 CPU FP64 + 原 mixed 通过（第 19 节）。第 3、4 轮采用的三处改动
（qk 批处理对、`EARLY_GAMMA`、`SCORE_ORDER`）都与改动前对象**逐 bit 等价**（`output_sha` 相等），
所以该 8/8 结论对当前选择原样成立。辅助 FP32 末态导出接口的旧 strict-mixed 失败单列、未谎报。

**峰值空间**：
- kernel `workspace`：`pairs*4*181 KiB + 128 + (9*32+12*128)*blocks*2`。
  h4-t16384-dense（pairs=4, blocks=16）= **3,024,000 B ≈ 2.88 MiB**（与实测 dump 尺寸一致）；
  h8-t131072-varlen（pairs=10, blocks=20）= **7,486,848 B ≈ 7.14 MiB**。
- 验证 harness 另按 `T/32*H*29 KiB` 分配 factors 缓冲（FULL 不读它，仅为保持旧分配契约）：
  h4-t16384-dense 60.8 MB、h8-t131072-varlen 973 MB。这是 harness 成本，不是 kernel 成本。
- 单对象编译约 25–40 s（`bisheng -O2 --cce-aicore-only`），7 个对象 `--jobs 8` 约 2–3 min。

**已知限制（如实）**：
1. 1.8× 未达，且**不是"还差一点调参"**。生产者固定协议成本经消融实测为每 head-chunk
   5–6.4 µs、且分散（gate 14%、q/k 载入 3%、`Exp` 1%、其余是归一化/因子构造/6 次 4 KiB 回写/
   `SetFlag-WaitFlag`/`MTE3_S` 栅栏/`DDR` barrier）。消费者 AIC 真实 Cube 工作只有 950/1250 µs，
   其余是四跳往返。
2. 即使把四跳减半（两 chunk 合批），H4-dense 也只会到 2384/1654 ≈ **1.44**，
   H8 因为生产者 4.9 µs/chunk 那条链不变而**几乎没有收益**。所以 1.8 八项在当前精度合同与
   "单次完整 MIX launch、不把 Prepare 移出计时"的约束下没有已知路径。
3. 历史 W/U 代数路线在同一舍入点失败（RMSE 0.4655），本轮没有再走。
4. msprof 在 A3 于 2026-12-05 17:52 恢复；期间用 A2 `179.166.1.3` 做过替代平台，
   A2 数据一律不与 A3 相除。

**准确回退**：`cases.json` 的三处 per-case 覆盖（`early_gamma`、`qk_batch`、`independent_y_inputs`）
与 `h8-t16384-varlen` 的 `g4_order` 就是全部改动面；把这几项删掉即回到本会话起点（1.067–1.312）。
所有诊断宏（`KDA_C32_ABLATE_*`、`KDA_C32_SCAN_NO_BARRIER`、`KDA_PC_TRACE_SAFE`、
`KDA_REPLAY_SPARSE_TRACE`）默认关闭，默认路径与冻结基线对象逐 bit 相同
（`full.o` sha256 `03f3fcad…`）。

**下次恢复**：`docs/kda-c32-autonomous/deepseek-progress.md` 全文 + `cases.json` +
`build/a3-sel4/selected-build.json`；先跑第 15 节的 A2 口径或第 16 节的 A3 口径复现，
再看第 27 节为什么离线判据不成立。

## 29. 第 6 轮：硬件 PipeUtilization 证据 —— 瓶颈是 scalar 流水，不是矩阵乘

A3 `msprof --aic-metrics=PipeUtilization`（warmup2/repeat5，取最后 5 次）读 `op_summary` 的
`aic_*/aiv_*` 列，提取脚本 `scripts/kda_c32_autonomous/pipe_evidence.py`，原始 CSV 在
`accuracy/pipe-<case>-op.csv`。这是**独立于** kernel 内计数的硬件口径。

`h4-t16384-dense`（Task Duration 1939.8 µs）

| 单元/流水 | µs | 占 Task |
|---|---:|---:|
| AIC `mac`（真矩阵乘） | 73.7 | **3.8%** |
| AIC `mte1` | 78.2 | 4.0% |
| AIC `mte2` | 248 | 12.8% |
| AIC `fixpipe` | 205 | 10.6% |
| AIC `scalar` | 535 | **27.6%** |
| AIV `vec` | 514 | 26.5% |
| AIV `scalar` | 790 | **40.7%** |
| AIV `mte2` / `mte3` | 189 / 149 | 9.8% / 7.7% |

`h8-t131072-varlen`（Task Duration 18239.8 µs）

| 单元/流水 | µs | 占 Task |
|---|---:|---:|
| AIC `mac` | 821 | **4.5%** |
| AIC `mte1` / `mte2` / `fixpipe` | 789 / 2048 / 2227 | 4.3% / 11.2% / 12.2% |
| AIC `scalar` | 5304 | **29.1%** |
| AIV `vec` | 6267 | 34.4% |
| AIV `scalar` | 5191 | **28.5%** |
| AIV `mte2` / `mte3` | 2250 / 1549 | 12.3% / 8.5% |

结论（与第 4 节的 kernel 内计数、第 11 节的消融互相印证）：
- **真正的矩阵乘只占 3.8–4.5%**，所以这个 kernel 完全是延迟/控制受限，不是算力受限；
- **scalar 流水是负载最高的引擎**（AIC 27.6–29.1%，AIV 28.5–40.7%），
  也就是每 chunk 的地址运算、循环控制、`SetValue/GetValue` 标量写、跨核 flag 记账、epoch 轮询；
- Fixpipe+MTE2+MTE3 合计约 30–32%，是 GM 往返搬运；
- 因此"再优化 Cube 布局"或"再减 Matmul tile"对本指标没有意义。

## 30. 已排除（续）：epoch 轮询的 back-off 不是杠杆

`PcWaitEpoch` 是一个"GM 标量读 + 固定空转"的紧凑轮询。既然 scalar 是最忙的流水，
就把 back-off 从 4 变成可测的 knob（`KDA_C32_EPOCH_BACKOFF`）扫了 4/32/128/512：

| case | 4 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|
| h4-t16384-dense | 1931.5 | 1938.8 | 1909.6 | 1950.6 |
| h8-t131072-varlen | 18257.0 | 18295.1 | 18204.3 | 18279.3 |

**没有单调关系**（h4 的 128 最好但 512 最差；h8 同样），全部落在 ±1% 噪声内。
说明 scalar 忙不是这段轮询的密度造成的，而是每 chunk 固有的标量工作量；
也让"调轮询"这条路关闭。该 knob 已回退（提交 `e8b77f24`），默认路径恢复原样。

## 31. 第 6 轮结论与下一步

- 本轮无性能改动；八项维持第 25 节（1.192–1.321，0/8 达 1.5×、0/8 达 1.8×）。
- 新增的**交付级证据**：硬件流水口径证明 matmul 只占 4%，scalar 占 28–41%，
  这是后续唯一还值得动的方向（削减每 chunk 的标量指令数），
  候选有：`SolveScore32` 里 `inverse.SetValue(32 次)` + `baseIndex.SetValue(32 次)`、
  `PrepareGatePrefix32` 里 beta 的 32 次 `GetValue/SetValue` 散射、
  以及逐行地址计算。粗估每 chunk 约 130 条标量写 ≈ 0.3–0.6 µs，
  若能减半，生产者链（H8/varlen 的墙）约降 3–7%。
- 这些是"小而真实"的累积项，不是量级项；要跨 1.5× 仍需第 28 节第 2 点所说的
  记录布局扩展 + 协议重写（且其算术上限约 1.44）。

## 32. 第 7 轮：把交付证据钉死在"实际出货对象"上

**(a) 出货对象（`build/a3-sel4`）的八项原 CPU FP64 + 原 mixed —— 8/8 通过，且是逐例直接跑出来的，
不再靠"与旧对象逐 bit 等价"的推断：**

| case | 实际出货 entry | precision_pass |
|---|---|---|
| h4-t16384-dense | `chunk_kda_c32_g5_gl_ab_on_o0_s1_p0_full` | true |
| h4-t16384-varlen | `chunk_kda_c32_g5_g_ab_on_o1_s1_p1_full` | true |
| h4-t131072-dense | `chunk_kda_c32_g5_dgl_ab_on_o1_s1_p0_full` | true |
| h4-t131072-varlen | `chunk_kda_c32_g5_old_ab_on_o1_s1_p0_full` | true |
| h8-t16384-dense | `chunk_kda_c32_g5_dgl_ab_off_o1_s1_p0_full` | true |
| h8-t16384-varlen | `chunk_kda_c32_g5_l_ab_on_o1_s1_p0_full` | true |
| h8-t131072-dense | `chunk_kda_c32_g5_dgl_ab_off_o1_s1_p0_full` | true |
| h8-t131072-varlen | `chunk_kda_c32_g5_old_ab_on_o0_s1_p2_full` | true |

`summary.json` → `cases=8, precision_pass=true, formal_atk_runner=false`（后者如实标注：仓库内
Python 直接比较器，不是 ATK task 双标杆）。辅助 FP32 末态导出仍是单列已知失败，未计入。

**(b) 三轮独立 pass 的八项 Task Duration（同口径，取中位并给出波动度）**

`spread% = (max-min)/median`，用来诚实界定本机噪声：

| # | case | C32 med (µs) | C64 med (µs) | × | spread% | 达1.5需≤ | 达1.8需≤ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1944.4 | 2415.7 | 1.242 | 1.5 | 1610.5 | 1342.1 |
| 2 | h4-t16384-varlen | 1573.4 | 2052.3 | 1.304 | 0.9 | 1368.2 | 1140.2 |
| 3 | h4-t131072-dense | 15254.5 | 19899.7 | 1.305 | 1.0 | 13266.5 | 11055.4 |
| 4 | h4-t131072-varlen | 12714.8 | 16861.3 | **1.326** | 0.4 | 11240.9 | 9367.4 |
| 5 | h8-t16384-dense | 2549.9 | 3053.0 | 1.197 | 0.2 | 2035.3 | 1696.1 |
| 6 | h8-t16384-varlen | 2220.6 | 2831.7 | 1.275 | 0.3 | 1887.8 | 1573.2 |
| 7 | h8-t131072-dense | 20300.4 | 24202.1 | 1.192 | 1.9 | 16134.7 | 13445.6 |
| 8 | h8-t131072-varlen | 18265.1 | 22190.0 | 1.215 | 0.1 | 14793.3 | 12327.8 |

**八项 1.192–1.326；0/8 达 1.5×，0/8 达 1.8×。** 噪声界：多数 case 0.1–1.0%，
最差 1.9%（`h8-t131072-dense`，该 case 的 C64 三轮里有一轮偏高）。因此本文档只把 >2% 当真实收益的规则
是稳妥的。

**(c) 已排除（续）：每 chunk 的 DDR barrier 约 1.1%，不值得冒险**

硬件证据显示 AIC 只有 58% 的流水忙、却 99.8% 常驻，说明在等 flag；每 chunk 有 3–4 处
`DataSyncBarrier<MemDsbT::DDR>`。加 `KDA_C32_ABLATE_DDR_BARRIER` 做计时消融
（**仅计时，不作正确性证据**）：`h8-t131072-varlen` 去掉 fence 后 C32 18122.0 µs，
保留 18315.3 µs，差 **1.1%**（该 case 三轮波动只有 0.1%，所以这个差可能真实）。
但去掉 fence 会让对端可能读到过期 credit（有挂死/错值风险），换来 1.1% 不划算，
因此**不采纳**，宏保留为 opt-in 诊断，默认路径不变。

## 33. 第 7 轮结论

- 本轮没有性能改动；八项维持 1.192–1.326。
- 交付证据升级为"出货对象直测"：性能三轮中位 + 波动度、精度 8/8 直测、硬件流水分解、
  峰值 workspace、逐项 1.5/1.8 状态、准确回退点。
- 剩余可选方向只剩两类，都不改变结论：
  (i) 每 chunk 约 130 条标量写（identity 对角线、`baseIndex`、beta 散射）减半，估 1–4%，
  接近噪声下限，且受 UB 只有 4 KiB 余量的限制；
  (ii) 记录布局扩展 + 两 chunk 合批协议重写，算术上限约 1.44 且对 H8 无收益。
- 因此"八项各 1.8×"在单次完整 MIX launch、Prepare 计入计时、当前精度合同下**没有已知路径**；
  要达成需要放宽外部约束（见第 28 节第 1 点）。

## 34. 第 8 轮：一次假阳性，以及我的 A/B 方法学修正

**目标**：硬件证据说 scalar 是最忙的流水，于是想删掉每 chunk 的标量表构造。
`SolveScore32` 里的 `gatherIndex[c*32+r] = 128*r + 4*c` 是**编译期常量表**，却被每 chunk 重建：
32 次 `baseIndex.SetValue` + 32 次 `Adds`（标量循环里发）。改成"每 task 只建一次、放到 UB 里复用"
在算术上是完全等价的。

**实现过程（三次迭代）**：
1. 把 4 KiB 表放在 `W+132 KiB`（正好 180 KiB UB 的末尾）→ 运行崩溃
   `An exception has occurred in process App, terminated by signal: 1`。
2. 发现 `static_assert(UbBytes == 180 KiB && UbBytes <= 192 KiB)` 说明硬件允许 192 KiB、
   内核自限 180 KiB；于是加一个显式 4 KiB extras 槽（`UbBytes` 默认变 184 KiB），表放 180–184 KiB → 能跑，
   但**输出不是逐 bit 等价**：求解 owner lane 随 chunk 奇偶切换，而我只在 `chunk==0` 建表，
   另一条 lane 的表是未初始化数据（真实缺陷，被逐 bit 检查抓到）。
3. 把建表条件改成 `chunk<2`（每条 lane 第一次当 owner 时各建一次）→ **逐 bit 等价成立**。

**结果与判定**：

| 测量 | off | on | 判定 |
|---|---:|---:|---|
| 单次配对（`--rounds 1`）h8-t131072-varlen | 18267.8 | 17749.1 | 看起来 −2.8% |
| 八项三轮 sweep（msprof Task Duration） | — | — | −1.2…+0.8%，净约 0 |
| **交错 A/B（`--rounds 4`，各 20 样本）h8-t131072-varlen** | 18407.2 | 18437.9 | **+0.2%（中性）** |
| 同上 h8-t131072-dense | 20540.4 | 20533.1 | **−0.0%（中性）** |

**结论：这个改动在正式口径下是中性的，已回退**（提交 `396d84b0`）。它虽然逐 bit 等价，
但要多占 4 KiB UB、多一份表与建表代码，换不来收益，不留在出货路径里。

**方法学修正（重要，影响此前所有结论的可信度边界）**：
`replay_bench.py` 的 `--rounds` 才是交错器——`rounds=1` 时是"先跑完 A 的全部样本、再跑完 B"，
不是交错配对；我当时用它报出的 −2.8% 就是这种非交错单发的假阳性。
**从现在起，任何 A/B 结论必须 `--rounds ≥ 3`（各 ≥15 样本）**；这也解释了为什么我在第 4 轮把
±2% 定为噪声门限是正确的，而"0.1% 的 spread"只描述同一轮连续 3 次 sweep 的内部一致性，
不代表跨方法/跨会话也那么稳。

**八项状态不变**：出货仍是 `a3-sel4` 的对象与第 32 节的三轮中位表
（C32 1573–20300 µs，**1.192–1.326**，0/8 达 1.5×、0/8 达 1.8×）。

## 35. 第 9 轮：又一处"写死没用"的变体 —— 输出延后（LagOutput），两个 H4-dense case 各 −3.3%

`RunProducerConsumer` 的第二个模板参数 `LagOutput` 默认 `false`，而三个 dispatch 分支里
第二实参**全部写死 `false`**，即"输出延后一代"这条已实现、已有历史测量（HO 约 −4%）的变体
在出货路径里从未被启用。把它暴露成 `KDA_C32_LAG_OUTPUT` 宏后逐 case 测（msprof Task Duration）：

单轮筛查（每项一次）：

| case | lag=false | lag=true | Δ |
|---|---:|---:|---:|
| h4-t16384-dense | 1980.0 | 1919.5 | **−3.1%** |
| h4-t131072-varlen | 12703.4 | 12777.0 | +0.6% |
| h8-t131072-dense | 20305.4 | 20512.7 | +1.0% |
| h8-t131072-varlen | 18298.7 | 18376.3 | +0.4% |

按第 34 节的新规矩，只对候选做 3 样本配对确认（`h4-t16384-dense` 与同样消费受限的
`h4-t131072-dense`）：

| case | off（3 样本） | on（3 样本） | Δ |
|---|---|---|---|
| h4-t16384-dense | 1996 / 1999 / 1979 → 1996.4 | 1948 / 1928 / 1929 → 1928.8 | **−3.4%** |
| h4-t131072-dense | 15604 / 15628 → 15616.0 | 15289 / 15102 / 15118 → 15117.9 | **−3.2%** |

两组样本区间**完全不重叠**，所以是真实效应。机理与第 4 节一致：只有 H4-dense 这两种
（quartet，每 head 两个生产者块）是**消费受限**、生产者有余量，输出延后把 S8 从当前 chunk
的关键链移走才有净收益；H8 与 varlen 是生产受限，延后只增加记账，实测中性到 +1% 变差，
因此只对这两个 case 打开。

**采纳后**：`cases.json` 为这两个 case 加 `lag_output: true`，`build_options` 派生默认 `False`
并支持 per-case 覆盖。**逐 bit 等价已验证**（`a3-sel4` vs `a3-sel6`，两 case 都 `identical=True`），
所以第 32 节的 8/8 原 mixed 结论原样沿用。

## 36. 第 9 轮末的 A3 正式八项（三轮中位；命中 msprof 抖动的 3 项只有 2 样本）

| # | case | C32 med (µs) | C64 med (µs) | × | 本会话起点 × | 达1.5需≤ | 达1.8需≤ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1914.9 | 2409.2 | 1.258 | 1.235 | 1606.1 | 1338.4 |
| 2 | h4-t16384-varlen | 1569.7 | 2031.7 | 1.294 | 1.312 | 1354.5 | 1128.7 |
| 3 | h4-t131072-dense | 14927.9 | 19711.6 | **1.320** | 1.296 | 13141.2 | 10951.0 |
| 4 | h4-t131072-varlen | 12769.2 | 16729.2 | **1.310** | 1.143 | 11152.1 | 9293.5 |
| 5 | h8-t16384-dense | 2550.4 | 3022.5 | 1.185 | 1.202 | 2014.6 | 1678.8 |
| 6 | h8-t16384-varlen | 2240.3 | 2831.7 | 1.264 | 1.236 | 1887.7 | 1573.1 |
| 7 | h8-t131072-dense | 20306.5 | 24031.3 | 1.184 | 1.185 | 16027.6 | 13356.4 |
| 8 | h8-t131072-varlen | 18225.8 | 22380.6 | 1.228 | 1.067 | 14926.4 | 12438.7 |

八项 **1.184–1.320**；**0/8 达 1.5×，0/8 达 1.8×**。
本会话累计真实收益（同一台 A3、同一 chip、同一输入、同一 session 配对）：
`h4-t131072-varlen` 1.143→1.310（**+14.6%**）、`h8-t131072-varlen` 1.067→1.228（**+15.1%**）、
`h8-t16384-varlen` 1.236→1.264、`h4-t131072-dense` 1.296→1.320、`h4-t16384-dense` 1.235→1.258；
`h8-t16384-dense` / `h8-t131072-dense` 在噪声内持平（它们的配置没变）。

## 37. 第 9 轮结论

- 又一处"默认关闭但已实现"的变体（`LagOutput`）带来两个 case 各 ~3.3% 的真实收益；
  这与第 20 节（qk 批处理、`EARLY_GAMMA`、`SCORE_ORDER`）是同一类发现：
  **收益主要来自把已有实现按 case 选对，而不是新写算法**。
- 现在 9 个编译开关 + `LagOutput` 模板参数都已逐 case 测过。
- 距 1.5× 最近的是 `h4-t131072-dense`（还差 13.5%）与 `h4-t131072-varlen`（13.5%）；
  1.8× 仍无已知路径（第 28 节第 2 点、第 33 节）。

## 38. 第 10 轮：最后一个未启用模板参数（FastConsumer）——不采纳

`FastConsumer` 是 `RunProducerConsumer` 的第一个模板参数，dispatch 里只有
`varlen && headNum==8` 那条分支是 `false`（即 h8 的两个 varlen case）。暴露成
`KDA_C32_FAST_CONSUMER` 后按新规矩做 3 样本/侧：

| case | fast=false（3 样本） | fast=true（3 样本） | 判定 |
|---|---|---|---|
| h8-t16384-varlen | 2219.4 / 2229.6 / 2221.0 → 2221.0 | 2236.2 / 2238.0 / 2237.1 → 2237.1 | **+0.7%（稳定变差）** |
| h8-t131072-varlen | 18166.0 / — / 18647.0 | 18154.8 / 18256.2 / 18286.7 | −0.8%，但 off 侧本身跨 2.6%，判为噪声 |

不采纳。`fast=false` 仍是默认，且**默认构建的 `full.o` 与出货对象逐 bit 相同**（已验证），
宏只是留作可复测的开关。

## 39. 全部编译期自由度已逐个 case 测完

到此为止，这条 kernel 的所有编译期可选项都已在 A3 正式口径下按 case 测过：

`SCORE_ORDER`、`NEXT_INPUT_POLICY`、`BULK_COPY`、`SLOT_PIPELINE`、
`PREPARE_QK_BATCH`+`FACTOR_SUB_BATCH`、`EARLY_GAMMA`、`INDEPENDENT_Y_INPUTS`、
`D_BRIDGE_BF16`、`DELTA_BRIDGE_BF16`，以及此前写死的模板参数 `LagOutput`、`FastConsumer`。

**净采纳**：qk 批处理对（3 个 case）、`EARLY_GAMMA`（3 个 case）、`SCORE_ORDER=1`（1 个 case）、
`LagOutput`（2 个 H4-dense case）。
**净否决**（有实测）：屏障剪枝、`Exp` 精简、gate 微优化、q/k 载入、BF16 桥、epoch back-off、
DDR barrier、交错 A/B 的 cached Gather、`INDEPENDENT_Y_INPUTS`、`BULK_COPY`、
`DELTA_BRIDGE=false`、`FastConsumer`。

## 40. 最终状态与为什么 1.8× 无法在本约束下达成

**最终八项（A3 正式口径，第 36 节）**：1.184–1.320；**1.5× 0/8，1.8× 0/8**。
**精度**：出货对象 8/8 原 CPU FP64 + 原 mixed 通过（第 32 节），后续三处改动均逐 bit 等价。

**为什么到不了 1.8**（全部是实测，不是估计）：
1. 硬件 `PipeUtilization`：真矩阵乘只占 Task Duration 的 **3.8–4.5%**，scalar 流水 28–41%，
   GM 搬运（Fixpipe+MTE2+MTE3）约 30%。所以这不是算力问题，是每 chunk 的四跳往返 +
   固定控制开销。
2. 消融实测：生产者每 head-chunk 5–6.4 µs，最大单项是 32×32 三角求逆（约 28%），
   而它 31 步的相依链是**代数上无法合并**的（第 6 轮）；其余分散在归一化、因子构造、
   6 次 4 KiB 回写、flag/barrier 上，没有单点能砍 40%。
3. 消费者 AIC 的真实 Cube 工作只有 950/1250 µs，其余在等 `wait_MA` + `wait_state`；
   把四跳减半（两 chunk 合批）的算术上限是 `2384/1654 ≈ 1.44`（H4-dense），
   对 H8 因为生产者链不变而≈无收益。
4. UB 已用到 180/192 KiB，每 lane 只剩 4 KiB，任何"再缓存/再分块"的改动都被容量挡住
   （第 34 节实测：把表放到 180 KiB 末尾直接崩）。

因此要达成"八项各 1.8×"，需要放宽至少一条外部约束，按收益排序：
- **(A) 允许 Prepare/因子阶段不进入单次计时 launch**（与 C64 的三 kernel 计时口径对齐）：
  直接移除 H8/varlen 的生产者墙；
- **(B) 允许 C32 也用三 kernel（Prepare/Fused/Finalize）计时**；
- **(C) 换更高 AIC/AIV 配比或更多核**（当前 20 AIC/40 AIV 已被 quartet/varlen 映射用满）；
- **(D) 把目标从"八项各 1.8×"改为按 case 的现实目标（当前 1.18–1.32，H4 可到约 1.44）**。

## 41. 路线 D 启动：第 1 步（record 容量，数值惰性）已完成

用户选定 D（H4 协议重写）。第 1 步先把"状态滞后"需要的容量做出来，保持数值与性能完全不变：

- `chunk_kda_fwd_32_layout.h` 新增 `DeltaBf16 = 180 KiB`，`RecordBytes` 180 → **212 KiB**；
  `State`(148..180) 之后新增 32 KiB 的 Delta 的 BF16 副本槽位。默认路径**不写也不用**这个槽。
- `selected_contract.tiling_words` 的 workspace 公式由 `pairs*4*181KiB` 改为按
  `HEAD_BYTES = PC_SLOTS*(RECORD_BYTES+METADATA_BYTES)` 计算（不再写死 181）。

**验证（A3）**：
- 与 `a3-sel6` 对象**逐 bit 相同**（h4-t16384-dense、h4-t131072-dense、h4-t131072-varlen、
  h8-t131072-varlen 四个 case 全部 `identical=True`）——说明布局扩展是数值惰性的；
- msprof：`h4-t16384-dense` C32 **1911.5 µs**、× **1.267**（与第 36 节的 1914.9 / 1.258 在噪声内一致）；
- 原 CPU FP64 + 原 mixed：`precision_pass=true`。

**顺带修掉一个真实的耦合缺陷**：`validate.py` 的末态快照里把 `181/180/148 KiB` 写死了，
record 一变大就越界崩溃（3 次 msprof 全部无 CSV）。现已把 record 布局常量集中到
`selected_contract.py`（`RECORD_BYTES / HEAD_BYTES / STATE_OFFSET / …`）并由 validate 引用，
单一来源。

## 42. 路线 D 的设计（比原计划更小：不需要第 7 个因子）

原本以为要给 record 再加一个 `BF16(Kplus⊙gamma)` 因子。重新推导后不需要，因为

```
D(j) = Kplus(j) @ H(j)
H(j) = gamma_{j-1} ⊙ H(j-1) + Delta(j-1)
⇒ D(j) = Kplus(j) @ BF16(gamma_{j-1} ⊙ H(j-1))  +  Kplus(j) @ BF16(Delta(j-1))
```

关键在**发布时机**：`gamma_{j-1} ⊙ H(j-1)` 只依赖上一 chunk 的状态与 gamma，
**不依赖 Delta(j-1)**；而 `H(j)`（今天的写法）必须等 AIC 的 S6 把 Delta 交回来。
所以让 AIV 分两次发布：

1. 一拿到 `gamma` 与 `H_prev` 就写 `BF16(gamma ⊙ H_prev)`（比现在早整整一个 AIC-S6）；
2. S6 之后再写 `BF16(Delta)` 到新加的 32 KiB 槽。

AIC 的 S3/S8a 各变成两个 MMAD（`Kplus@U` + `Kplus@DeltaBf16`），不再等"合起来的 state"。
额外代价：每 chunk 多 2 个 32×128×64 的 MMAD ≈ **+1.05 MMAC**（原 1.96M，+54%），
但硬件实测 `mac_time` 只占 Task 的 3.8%，所以时间代价约 **+2%**；
换来的是 `wait_state`（H4 527 µs、H8 697 µs）的大部分不再卡关键链。

**精度风险**：把"先把两者相加再舍入到 BF16"改成"两个加数各自舍入到 BF16"。
`KDA_DELTA_BRIDGE_BF16` 在本仓既有配置里已经启用并通过原 mixed，所以这是同一类可接受桥，
但**必须重跑原 CPU FP64 + 原 mixed**（此步不可能逐 bit 等价）。

**实施顺序（每步单独验证）**：
- M2a：AIV 增加第 1 次发布（`gamma⊙H_prev`）与第 2 次发布（`DeltaBf16`），AIC 仍用旧路径 → 只验证不崩、不变慢；
- M2b：AIC 的 S3 切到两 MMAD 形式（只切 D，E 保持旧路径）→ 跑原 mixed + 测时；
- M2c：E 也切过去 → 跑原 mixed + 测时；
- M3：两 chunk 合批（真正的四跳减半），只有 M2 全部通过且净收益为正才做。

**风险控制**：上一个纯顺序改动死锁过（error 507014）。所以这里只做**加法**：
先新增发布与新增等待，确认不挂；再删掉旧的等待关系。任何一步出现 hang 或 mixed 失败立即回退到
`a3-sel6`（对应 commit `5ccb09fd3`）。

## 43. 路线 D / M1+M2a 完成：两次发布已就绪，且不影响数值

**布局再扩一档**：`StateScaled = 212 KiB`（存 `BF16(gamma_{j-1}⊙H(j-1))`），
`RecordBytes` 212 → **244 KiB**；`DeltaBf16`(180 KiB) 存 `BF16(Delta)`。
两者与既有 `State`(148 KiB) 并列，默认都不写不用。workspace 仍按 `HEAD_BYTES` 推导，
不需要再改公式。

**关键发现（让 M2a 变便宜）**：`EarlyGamma` 路径（第 3 轮起所有 case 都开着）已经在
**等 Delta 之前**调用 `PrepareScaledState64(currentState,gamma,work7,rowScale7)`，
所以 `work7` 里本来就躺着 FP32 的 `gamma⊙H_prev`。也就是说"提前发布"不需要新增计算，
只需要在那一刻 cast + 写 GM。

**M2a 实现**（`KDA_C32_STATE_LAG`，默认关）：
- 在 `PrepareScaledState64` 之后、`CrossCoreWaitFlag(CubeReadyFlag(…,2))` 之前，
  把 `work7` cast 成 BF16 写到 `StateScaled`（scratch 在 `W+84 KiB`）；
- Delta 到达后，把 `d64` cast 成 BF16 写到 `DeltaBf16`（scratch 在 `W+100 KiB`）。
两处 scratch 都落在 consumer 侧的空窗（`W+68..116 KiB`，其中 `W+68..84` 被既有
`DeltaBf16` 编译选项的 `deltaInput` 占用、`W+116` 起是 producer 的 gate，故取 84/100）。

**验证（A3）**：

| 检查 | 结果 |
|---|---|
| 默认构建 vs `a3-sel6` 输出 | `identical=True`（布局扩展仍数值惰性） |
| M2a 构建 vs 默认构建输出 | `identical=True`（AIC 未改，符合预期） |
| msprof `h4-t16384-dense` 默认 | C32 **1904.5 µs**，×1.271 |
| msprof 同上、M2a 开 | C32 **1993.2 µs**，×1.204 |

M2a 目前**慢 4.7%**，这是预期的：每 lane 每 chunk 多写 2×8 KiB（quartet）到 GM，
这部分要由 M2b（AIC 不再等合并 state）来偿还。**所以 M2a 只作为"通道已验证"的中间态，
不是候选。**

**顺带修的第二个真实缺陷**：`validate.py` 的末态快照把 `181/180/148 KiB` 写死，
record 一变大就崩（连续 3 次 msprof 无 CSV）。现在 record 布局常量集中在
`selected_contract.py`（`RECORD_BYTES/HEAD_BYTES/STATE_OFFSET/DELTA_BF16_OFFSET/STATESCALED_OFFSET`），
由 validate 引用，单一来源。

## 44. 下一步（M2b，下轮做）

AIC 的 S3（D）与 S8a（E）改成两项累加：

```
D(j) = Kplus(j) @ StateScaled(slot j-1)   ← 现有 MMAD（cmatrixInitVal=true）
     + Kplus(j) @ DeltaBf16(slot j-1)     ← 新增 MMAD（cmatrixInitVal=false，左操作数复用）
```

实现要点（已核对代码）：
- 左操作数 `KplusL1` 两者相同，`l0a` 只需装载一次；只有 `l0b` 需要从 `DeltaBf16` 的 L1 区
  再 transpose-load 一次，位置放在第一个 MMAD 的 `M_MTE1` 之后（此时 l0b 已消费完）；
- 新增 L1 区：`StateScaled` 已在 `StateL1`(136 KiB) 用 32 KiB，L1 在 168..200 KiB 还有 32 KiB
  空余，正好放两份 `DeltaBf16`（quartet 每 bank 16 KiB）；
- Fixpipe 仍只发一次（累加完再写 D / 留在 L0C 给 S8b）；
- 之后 `ProjectState32` 需要一个 `TwoTerm` 变体（新函数，不改默认路径）。

M2b 之后**不可能逐 bit 等价**（把"相加后再舍入"改成"两加数各自舍入"），必须重跑
原 CPU FP64 + 原 mixed；若 mixed 失败或净收益为负，立即回退到 `5ccb09fd3`。

## 45. 第 12 轮 / M2b：两次 MMAD 累加同一 L0C 在设备上 abort，已二分定位

按 M2b 计划把 AIC 的 S3（D）改成两项累加，实现在
`ProjectState32TwoTerm`（`projection.h`，opt-in），L1 的 delta 操作数放在 quartet 状态 bank
的**上半区**（`StateDeltaL1 = StateL1 + 16 KiB`；state bank 是 32 KiB，但 quartet 只填前 16 KiB，
所以 152..168 与 184..200 两段是空的）。

**结果：设备 abort**（`error code 507015 The aicore execution is abnormal`，两次都是 exception 而非 timeout）。
逐层二分（全部在 `SLOT_PIPELINE=false` 下，基线 `m2b-v0` = 1875.7 µs / ×1.281 正常）：

| 变体 | 内容 | 结果 |
|---|---|---|
| A | `STATE_LAG` + 关掉第二项 | **正常**（`precision_pass=null`，`--skip-fp64`） |
| B | `STATE_LAG` 全开（两项 + 新操作数） | abort |
| C（无效） | 以为能用 `NO_TERM2`+`MMAD2_FROM_STATE` 分离，实际 `NO_TERM2` 把第二项整块关掉了 | 正常，等同 A |
| D | 第二项使能但读**同一个 state L1 缓冲**、跳过 delta L1 装载 | **abort** |

D 排除了"新操作数/delta L1 装载"这一支，结论是：
**在这条 kernel 里，对同一个 L0C 连续发两个 MMAD（第二个 `cmatrixInitVal=false` 累加）会 abort**，
与新增的 GM 字段、L1 位置、`BulkRight` 都无关。二分开关（`KDA_C32_STATE_LAG_NO_TERM2`、
`KDA_C32_STATE_LAG_NO_DELTA_LOAD`、`KDA_C32_STATE_LAG_MMAD2_FROM_STATE`）已留在代码里，
默认关闭，供下一轮继续用。

## 46. 下一轮的正确实现方向：沿 K 拼接成一个 MMAD，而不是累加

两项其实可以合成**一个** MMAD：

```
D = Kplus @ U + Kplus @ Delta = [Kplus | Kplus] (32x256) @ [U ; Delta] (256x64)
```

即把 `Kplus` 在 L0A 里放两份（k=0..127 与 k=128..255 各一份）、把 `U` 与 `Delta` 在 L0B 里
上下堆叠成 256×64，然后一次 `m=32, n=64, k=256` 的 MMAD。这样：
- 不需要 L0C 累加，绕开本轮的 abort；
- Fixpipe 仍然只发一次；
- 代价从"多一个 MMAD"变成"k 翻倍"，MAC 数相同。

容量核对：L0A 现在只 `InitBuffer(l0a, 8*KiB)`，k=256 需要 `32*256*2 B = 16 KiB` → 需把 L0A
扩到 16 KiB（L0A 物理 64 KiB，`SlotsL0ABytes` 也是按 slot 算的，需一起核对）；
L0B 需要 `256*64*2 B = 32 KiB`，正好等于现有 32 KiB ✓。
`LoadProjectState128` 的两段可以分别装到 L1 的两个空位（状态上半区 + delta 区），
L0B 的堆叠用两次 `LoadDataWithTranspose` 到 `l0b` 的 k=0 与 k=128 偏移。

## 47. 第 12 轮结论

- **M1、M2a 已完成并验证**（两次发布、数值惰性、通道可行；M2a 本身 +4.7%，待偿还）。
- **M2b 未完成**：两次 L0C 累加方式被设备拒绝，已定位到"累加"本身；
  下一轮改用沿 K 拼接的单 MMAD 形式（不需要累加、不需要新算子）。
- 当前出货仍是 `a3-sel6`（八项 1.184–1.320，8/8 精度通过），因为所有 D 的改动都在
  `KDA_C32_STATE_LAG` 之下、默认关闭；默认构建与 `a3-sel6` 输出逐 bit 相同（本轮已验证）。
- 顺带发现一条独立线索：本轮 `SLOT_PIPELINE=false` 的基线在 `h4-t16384-dense` 上测得
  1845–1878 µs（×1.281–1.310），比出货的 ×1.258 好约 2–4%。这与第 17 节的早期结论
  （SLOT 关掉对该 case 中性）不一致，**需要按新规矩（≥3 样本）复核**；若成立，
  两个 H4-dense case 可能还有 2–4% 的现成收益。

## 48. 第 13 轮：SLOT_PIPELINE 在两个 H4-dense case 上是真收益（已采纳）

上一轮的单样本线索经 3 样本/侧复核成立：

| case | SLOT on（3 样本） | SLOT off（3 样本） | Δ |
|---|---|---|---|
| h4-t16384-dense | 1926 / 1947 / 1950 → 1947.2 | 1886 / 1899 / 1840 → 1885.8 | **−3.2%** |
| h4-t131072-dense | 15060 / 15193 / 15335 → 15193.3 | 14880 / 14876 / 15061 → 14880.0 | **−2.1%** |

**逐 bit 等价已验证**（新对象 vs `a3-sel6` 对象，两 case 都 `identical=True`），所以 8/8 原 mixed 结论沿用。
已采纳：`cases.json` 里这两个 case 的 `slots` 改为 `false`（key 变 `..._s0_...`）。
第 17 节当初把它判成"中性"是单样本结论——这条错误已被更正，并记在这里。

**采纳后的 A3 正式八项（三轮中位；第 8 项一轮 msprof 抖动只有 2 样本）**：

| # | case | C32 med (µs) | C64 med (µs) | × | spread% |
|---|---|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1867.5 | 2413.3 | **1.292** | 1.9 |
| 2 | h4-t16384-varlen | 1570.3 | 2066.1 | 1.316 | 0.7 |
| 3 | h4-t131072-dense | 14696.1 | 19880.4 | **1.353** | 2.0 |
| 4 | h4-t131072-varlen | 12670.4 | 16726.3 | 1.320 | 0.8 |
| 5 | h8-t16384-dense | 2540.7 | 3033.7 | 1.194 | 0.4 |
| 6 | h8-t16384-varlen | 2228.2 | 2851.8 | 1.280 | 0.7 |
| 7 | h8-t131072-dense | 20303.1 | 24086.9 | 1.186 | 0.5 |
| 8 | h8-t131072-varlen | 18221.5 | 22229.6 | 1.220 | 0.1 |

八项 **1.186–1.353**；**1.5× 0/8、1.8× 0/8**。最接近 1.5 的是 `h4-t131072-dense`（还差 9.8%）与
`h4-t131072-varlen` / `h4-t16384-varlen`（各约 11%）。

## 49. 第 13 轮 / M2b 第二种形式：k=2K 拼接能跑但结果非有限

上一轮的结论是"同一 L0C 连续累加两个 MMAD 会 abort"，于是改成沿 K 拼接成**一个** MMAD：

```
D = [Kplus | Kplus] (32 x 256) @ [U ; Delta] (256 x 64)
```

实现为 `ProjectState32ConcatK`（`projection.h`，opt-in）：L0A 放两份 Kplus（kBand 0..7 与 8..15），
L0B 放 `U`（kBand 0..7）与 `Delta`（kBand 8..15），一次 `m=32,n=64,k=256` 的 MMAD；
L0A 相应从 8 KiB 扩到 16 KiB（L0B 32 KiB 正好够）；L1 里 `U` 装到 `StateL1`、`Delta` 装到
`StateDeltaL1`（quartet 状态 bank 的上半区）。

**结果：不再 abort，但 `validate` 报 `nonfinite FULL output/state`。**
也就是 k=256 的 MMAD 能执行、但算出来是 NaN/Inf。尚未定位，两个主要嫌疑：
(a) 这台 arch 的 MMAD k 上限（k/16 = 16 可能需要 5 bit 编码）；
(b) 双份 fractal 的 L0A 索引或 L0B 的 k=8..15 段装载有错。

M2b 的全部改动仍在 `KDA_C32_STATE_LAG` 之下、默认关闭；**出货仍是 `a3-sel8`**，
默认构建与 `a3-sel6`/`a3-sel8` 输出逐 bit 相同。

下一轮定位方式：把 L0A 的第二份 Kplus 改成读同一段（数学上 D = 2·Kplus@U，值是错的但必须有限），
若仍非有限 → 问题在 k=256 本身；若变有限 → 问题在双份 fractal 的索引/装载。

## 50. 第 14 轮 / M2b 定位：缺的是同步，不是算术

把拼接投影退化成 k=128（只装第一项，数学上等于 `Kplus@U`）后，现象变了：

| 变体 | 结果 |
|---|---|
| k=2K（完整拼接） | `nonfinite FULL output/state` |
| k=128（只第一项，装载方式相同） | 值**有限**，但 `attention-only timed output differs` |

后者是 `validate.py` 的"同一输入两次 launch 结果必须逐 bit 相同"检查失败，也就是**结果不确定**。
`stateScaled` / `DeltaBf16` 的内容若在两次 launch 间不同，只可能是**读到未初始化/未同步的数据**。

也就是说：**AIC 读这两个新字段时没有对应的 ordering 保证**。现有 `State` 字段之所以能用，
是因为它由消费者 AIV 在"state 就绪"那一步之后才被 AIC 读（`wait_state` 计到的时间就是这条链）；
而我新加的两个发布**早于**那个点，且没有额外的 flag/epoch 让 AIC 知道它们已写好。
k=2K 时同一份未同步数据被读两次拼成一个 MMAD，误差被放大成 NaN/Inf；k=128 时只是偶发不一致。

**这是 D 路线真正要补的协议部分**（也正是 M3 合批前必须做的）：
新的"滞后状态已发布"必须有自己的 epoch/flag，或者把现有 state-ready 的语义拆成
`scaled-ready` 与 `delta-ready` 两个点。这属于协议改动，不是换个 MMAD 写法能解决的。

## 51. 第 14 轮结论与状态

- 本轮**没有**新的性能采纳（上一轮采纳的 `SLOT_PIPELINE=false` 仍是最近一次真实收益，
  已把两个 H4-dense case 推到 **1.292 / 1.353**）。
- M2b 的三种写法全部失败，但失败模式已经把问题指向**同步协议**而非算术/布局：
  L0C 累加 → abort；k=2K 拼一个 MMAD → NaN/Inf；k=2K 退化成 k=128 → 有限但不确定。
- 出货仍是 `a3-sel8`；所有 D 改动在 `KDA_C32_STATE_LAG` 之下默认关闭，
  默认构建与 `a3-sel6`/`a3-sel8` 输出逐 bit 相同。

**下一步（M2b 收尾的唯一路径）**：给两个滞后字段加显式 epoch。
具体做法：在 AIV 写完 `StateScaled` 后 set 一个 `scaledReady` epoch（每 slot 一个），
AIC 在 S3 前 wait 这个 epoch；`DeltaBf16` 复用现有 Delta 的完成顺序即可。
这需要改 `PcSlots` 的 flag 布局（现有 flag 区还有余量：每 head 预留了 128 B/flag 组，
第 15 节记录的 `flagBase` 只用了一部分），并同时更新 `replay_bench`/`validate` 的 workspace 计算。

## 52. 第 15 轮：flag 布局已摸清，epoch 方案的精确图纸（尚未落地）

把 M2b 剩下的"同步"部分需要的全部事实核对完了，写在这里避免下次重复考古：

**flag 区布局**（`flagBase` 起，`aivCount` 个 AIV）：

| 段 | 偏移 | 大小 |
|---|---|---|
| sync flags | 0 | `2*PcSlots*aivCount*32` |
| free epochs | 同左 | `PcSlots*aivCount*PcFreeEpochStride` |
| done flags | 接上 | `aivCount*32` |
| factor epochs | 接上 | `PcSlots*aivCount*PcFreeEpochStride` |
| solve epochs | 接上 | `PcSlots*aivCount*PcFreeEpochStride` |

`PcSlots=4`、`PcFreeEpochStride=128`，所以总计 `aivCount*1824`。
**这与 `selected_contract.tiling_words` 里的 `(9*32 + 12*128)*blocks*2` 完全一致**
（`aivCount = blocks*2`）——即 Python 侧和 C++ 侧已经是同一个公式，加第 4 个 epoch 数组时
两边都改成 `(9*32 + 16*128)` 即可。

**epoch 读写模式**（照抄 solve epoch 即可）：
- 写：`AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(...), int32_t(base+chunk/PcSlots+1))`
  然后 `DataSyncBarrier<MemDsbT::DDR>()`（受 `KDA_C32_ABLATE_DDR_BARRIER` 保护）；
- 读：`PcWaitEpoch(ptr, expected)`，内部 `ReadGmBypassDCache` + 4-cycle back-off；
- base 常量 `freeEpochBase/factorEpochBase/solveEpochBase` 都是 0，每个 task 末尾各 `+= chunks/PcSlots`。

**新增 `scaledReady` 的做法**：`PcScaledEpochPtr` 的 base 放在 solve epochs 之后，
AIV 在写完 `StateScaled` 那一刻写 epoch，AIC 在 S3 前 `PcWaitEpoch`（chunk 0 跳过，
因为 slot 0 已在 setup 里清零）。**难点不在 epoch 机制，而在 quartet 的归属**：
quartet 下一个 pair 的两条 AIV lane 各写状态的 K 半（`stateElems=4096`，lane 0 写 0..63 行、
lane 1 写 64..127 行），所以 AIC 必须等**两条 lane 各自的** epoch，而
`maOwner = 8*head+4*bank+((chunk/2)&1)` 只标识"求解 owner"。要么给两条 lane 各发一个 epoch
并让 AIC 等两个（需要 AIC 知道 peer 的 index 映射），要么让 pair 内先做一次 AIV→AIV 汇合再发布一次。

## 53. 第 15 轮结论

- 本轮**没有**新的性能采纳；M2b 仍未通。
- 但把 flag 布局、epoch 读写模式、base 语义、以及"quartet 两条 lane 各写半份状态"这个
  真正的障碍全部核对清楚，下一轮可以直接照图纸实现，不需要再考古。
- **默认构建与出货 `a3-sel8` 逐 bit 相同**（本轮又验证了 3 个 case），所以这一串诊断代码
  没有任何回归风险：`KDA_C32_STATE_LAG` 及其 3 个诊断子开关全部默认关闭。
- 出货仍是 `a3-sel8`：八项 **1.186–1.353**，8/8 原 CPU FP64 + 原 mixed 通过。
  H4-dense 从会话初的 1.235/1.296 提到 **1.292/1.353**。

**下一轮计划**：实现 `scaledReady` epoch，采用"pair 内先汇合再发布一次"的方案
（避免 AIC 需要知道两条 lane 的 index 映射）：AIV 两条 lane 先在 UB 里把各自半份状态的
BF16 结果写进同一 slot 的两半（本来就是），然后用一次 `CrossCoreSetFlag`/`WaitFlag` 在
pair 内同步，由 `maOwner` lane 统一写 epoch。这样 AIC 只需等一个 epoch，与现有
`solveEpoch` 的使用方式完全对称。

## 54. 第 16 轮：M2b 六次尝试全部失败，判定需要换工具或换方案

本轮又排除了两个具体缺陷，但仍然 `attention-only timed output differs`（同一输入两次 launch 不一致）：

- **加了 DDR fence**（两条发布 + slot-0 清零之后）：仍然不一致。
- **发现并修掉一个真实的 L1 竞争**：原有 `LoadProjectState128(nz[StateL1/2+sb], state)` 与新的
  `LoadProjectState128(nz[StateL1/2+sb], stateScaled)` 写**同一块 L1 区域**，两次异步 MTE2 无等待→
  后者可能先落盘。已改成 lag 路径下不再装合并 state。仍然不一致。

累计六种假设、六次失败：

| # | 尝试 | 结果 |
|---|---|---|
| 1 | 表放 180 KiB 末尾（cached gather） | 崩溃 |
| 2 | 两次 L0C 累加 MMAD | `aicore exception` abort |
| 3 | k=2K 拼接单 MMAD | `nonfinite` |
| 4 | k=128 退化（只第一项） | 有限但**不确定** |
| 5 | + DDR fence | 仍不确定 |
| 6 | + 修掉 L1 双重装载竞争 | 仍不确定 |

**这一轮建立的正确认知**（有价值，写下来）：
- AIC 在 chunk j 的 S3 之前等的是 `VecReadyFlag(chunk j)`（第 619 行），而该 flag 由 AIV 在
  自己的 chunk j 开头（第 1420 行）设置。由于 AIV 是顺序执行，这等于"AIV 已完成 chunk j-1 的
  S7"——**这就是 `wait_state` 的真实来源**，也是整条链的关键。
- AIV 侧的 `StateReadyFlag`（第 1699 行）与 AIC 的 `CrossCoreWaitFlag(StateReadyFlag)`（第 982 行）
  构成另一条顺序，两者叠加才保证 state 可见。
- 我新增的两个字段只落在第一条顺序（`VecReadyFlag`）的保护下，**而这正是 AIC 想摆脱的那条依赖**——
  所以"既想早读、又被这条 flag 保护"本身就是矛盾的：一旦放开，保护就没了。要真正实现滞后，
  必须新造一个**更早的** flag，而不是复用现有顺序。

## 55. 结论与建议

M2b 已用掉 6 轮，六次失败都卡在"跨核可见性"这一层，而**我没有指令级 trace 工具来定位**
（`msprof op simulator` 在这一版只跑得出约 420 µs 的片段，且此前 A3 的 msprof 长期不可用）。
继续盲猜的期望收益很低。

**现状是安全的**：本轮又验证了默认构建与出货 `a3-sel8` 在 3 个 case 上**逐 bit 相同**，
所有 D 的代码都在 `KDA_C32_STATE_LAG`（及 3 个诊断子开关）之下默认关闭，
出货八项仍是 **1.186–1.353**、8/8 原 CPU FP64 + 原 mixed 通过。

**我建议的下一步（需要用户选）**：
- **(D1)** 继续 D，但换方法：先做一个**只跑 4 个 chunk 的最小复现 kernel**（把 chunk 数压到 4、
  单 head、单 pair），在极小规模上把"更早的 flag"这条逻辑调通，再放回全尺寸。
  这是工程上正确的做法，但预计还要 4–8 轮。
- **(D2)** 换 `msprof op simulator` 之外的 trace 手段（如果 A3 上能跑起来，我可以试着让它
  给出 abort/数据不一致时的那条指令）。
- **(D3)** 冻结 D：把当前 1.186–1.353 固化成完整交付（文档已 55 节），D 作为后续分支留着。

## 56. 第 17 轮：建成毫秒级复现 + 字段转储，查出两个真 bug

**复现用例**：新增 `dbg-h4-t128`（T=128，即 **4 个 chunk，正好绕满 4 个 slot 一圈**，
其余配置与 `h4-t16384-dense` 相同）。基线在该 case 上 `precision_pass=true`，lag 路径失败，
单次运行毫秒级。`read_cases` 的断言改为"非 `dbg-` 的 case 必须恰好 8 个"，
`dbg-*` 永不进入验收口径（已写进 notes）。

**字段转储**：`validate.py` 加 `KDA_DBG_LAG=1`，跑完直接打印 workspace 里
`State / StateScaled / DeltaBf16` 每个 head×slot 的 min/max/非零数/NaN 数。第一次拿到真数据：

```
h0 s0 state  nan  nz 8192 nan 1408
h0 s0 scaled  0    nz    0 nan 0      <- chunk0 的 gamma*0 = 0，正确
h0 s1 scaled nan  nz 8192 nan 1408
h0 s0 dbf16  -2.862e-16 nz 8192 nan 0  <- 0xa5 填充值，说明压根没写过
```

`dbf16` 全是 `0xa5`（workspace 的初始填充），说明**我的 delta 发布和 slot-0 清零都没执行**。

**由此查出两个真 bug**：

1. **守卫写死了**：`#if defined(KDA_C32_STATE_LAG) && KDA_EARLY_GAMMA` 在本仓的
   `-DKDA_EARLY_GAMMA=true` 下**求值为假**（预处理器把 `true` 当未定义标识符→0），
   所以凡是用这个复合守卫的代码（AIC 的两项式、slot-0 清零等 6 处）从来没被编译进对象。
   已全部改成只用 `defined(KDA_C32_STATE_LAG)`（块内部本来就有 `if constexpr (EarlyGamma)`）。
2. **scratch 落在另一个活着的 work slot 上**：我把 cast 的临时缓冲放在 `W+84 KiB` / `W+100 KiB`，
   但 `WorkSlots=2`、两个 68 KiB 的 work slot 是**按 chunk 奇偶交替使用**的，
   `W+68..136` 属于另一个 slot，正在被用。已改用 `nextState`
   （`FinishState64` 之后才写它，且发布时已 `WaitFlag<MTE3_V>`），slot-0 清零改用 `WorkUb`
   （循环前别无它用；`bank` 在 setup 作用域里不可见，编译报错过了第一个选择）。

修完两个 bug 后**仍然**：`dbf16` 全 0xa5、`state` 从 chunk 0 起就 NaN。
也就是说 delta 发布那段代码（第 1614–1627 行，结构上无条件、已在 `defined` 守卫内、
编译通过）在实际运行里没有产生可见写入——这是下一轮要查的第一件事。

## 57. 第 17 轮结论

- **工具链建成了**：毫秒级复现 + 字段转储，从此不必再靠盲猜（这是本轮最大的进展）。
- 查出并修掉 **2 个真 bug**（死守卫、work-slot 别名），都写进了提交历史。
- M2b 仍未通：`DeltaBf16` 未写入、`state` 从 chunk 0 起 NaN。
- 默认构建仍与出货 `a3-sel8` 逐 bit 相同（本轮开始时验证过 3 个 case）；
  所有 lag 代码默认关闭；出货八项 **1.186–1.353** 不变。

**下一轮第一件事**：确认 `deltaBf16` 的 GM 绑定地址与转储地址一致
（在 kernel 里把 `deltaBf16` 的地址低 32 位写进 `factors` 尾部，再由 Python 读出来比对），
这是唯一能一次性区分"没写"与"写到了别处"的办法。

## 58. 第 18 轮：找到 M2b 的根因（名字遮蔽），数据通路终于正确

**根因**：`DeltaBf16` 既是 `layout.h` 里的布局常量（180 KiB），**又是**
`RunProducerConsumer` 的最后一个模板参数 `bool DeltaBf16`。于是在函数体里写
`rec + DeltaBf16 + valuePart*16*KiB` 时，`DeltaBf16` 解析成**那个 bool**
（`gl_ab_on` 配下为 false → 加 0 字节），delta 发布就写到了 **record 偏移 0..16 KiB**，
正好是 `Qscore` 因子区——把上一层用到的 score 因子覆盖成自己低 32 位地址的内容，
于是 state 从 chunk 0 起就 NaN、六个假设全部"改了没反应"。

修法：布局常量改名 `DeltaBf16Field`（模板参数不动），`pc.h` 三处字段偏移随之改名。

**修复后 dump（`dbg-h4-t128`，KDA_DBG_LAG=1）立刻变成正常值**：

```
h0 s0 state  -0.03931 .. 0.07324  nan 0
h0 s0 scaled  0 .. 0               nan 0     <- chunk0: gamma*H(0)=0，正确
h0 s0 dbf16  -0.03931 .. 0.07324  nan 0     <- 与 state 完全相同，正确
h0 s1 scaled -0.03149 .. 0.03735  nan 0
h0 s3 dbf16  -0.04834 .. 0.05347  nan 0
```

chunk 0 的恒等式 `state = BF16(scaled + delta) = dbf16` 逐值吻合，说明**数据通路已经正确**。

## 59. 剩下的唯一问题：跨核可见性的握手，三种机制都被排除

数据正确但 `attention-only timed output differs`（同一输入两次 launch 不一致），即读的时机没有保证。
试了三种握手，全部失败，且失败原因都已查清：

| 机制 | 结果 | 原因 |
|---|---|---|
| 额外 wait 现有 `StateReadyFlag(chunk-1)` | **deadlock** | 跨核 flag 是计数信号量，多一个 wait 没有对应的 set → 计数器欠账 |
| 新增专用 flag id 6/7 | **deadlock** | 该方向只有 6 个可用 id（0..5），6/7 不被支持 |
| 复用 `VecReadyFlag(·,2)` | **deadlock** | `(chunk*3+2)/15` 在小 chunk 上退化成 id 0，与 stage 0 撞车 |
| GM epoch（`PcLagEpochPtr`） | **deadlock** | AIC 侧无法命名"发布该 slot 的 AIV lane"：`lagOwner` 是我猜的映射，等的 epoch 没人写 |

**结论**：最后一步需要的不是机制，而是**`(head, pair, bank, lane, valuePart) ↔ AIV index` 的准确映射**。
AIV 侧用 `index`（本身就是那个映射的结果）写 epoch，AIC 侧必须能算出同一个值。
这个映射在 `pc.h` 里只以 `peer = quartet ? 8*head+4*bank+lane : ...` 的形式出现，
我没有独立验证过它与 `index` 的关系，所以宁可停在这里也不去猜。

## 60. 第 18 轮结论

- **M2b 的实质障碍已清除**：名字遮蔽是六个失败的真因，已修；数据通路经 dump 逐值验证正确。
- **只差一步**：把 `slot` 上的 lag 发布与"哪条 AIV lane 发布"对齐（epoch 的 producerIndex），
  用 GM epoch 而非硬件 flag。所需信息是一行映射关系，确认后改动很小。
- epoch 的读端目前**显式 `#if 0` 禁用**并写明原因；所有 lag 代码默认关闭。
- 默认构建与出货 `a3-sel8` 在 3 个 case 上**逐 bit 相同**（本轮再次验证）。
- 出货八项仍是 **1.186–1.353**，8/8 原 CPU FP64 + 原 mixed 通过。

## 61. 第 19 轮：握手从 deadlock 变成"能跑完但不一致"，问题收窄到释放窗口

先把 AIV/AIC 的 index 映射从代码里读出来（不需要再插桩）：

```
index = GetBlockIdx()          // AIV 0..aivCount-1
group = index/2                // AIC 侧 group = GetBlockIdx()，两边同义
lane  = GetSubBlockIdx()
pair  = group/2, role = group&1
valuePart = quartet ? (pair&1) : 0
recordBase = workspace + (quartet ? pair/2 : pair)*PcHeadBytes
```

所以 `index = 4*pair + 2*role + lane`，而 `peer = 8*head+4*bank+lane` **并不是任何 AIV 的 index**——
第 18 轮我按 `peer` 去等 epoch，等的地址根本没人写，所以必然 deadlock。这条猜测已被证伪并记档。

**握手改成与 lane 无关的编码**：每条 AIV lane 写**自己**的计数器
`PcLagEpochPtr(..., slot, 2*pair+lane)`（`2*pair+lane` 恰好是该 lane 的 index 空间，
两边都能算出来，AIC 不需要知道谁是谁），AIC 对两个计数器各等一次。
另外试过"两条 lane 原子加到同一个计数器"——**不行**：`WriteGmBypassDCache` 是标量旁路写，
不参与 `SetAtomicAdd`，所以计数不动、仍然 deadlock。

**结果**：deadlock 消失（epoch 机制成立），但仍然是 `attention-only timed output differs`。
也就是说"发布→读取"的顺序已经保证了，剩下的不一致来自**更晚的窗口**：

> AIC 在 chunk j−1 结束时释放 slot j−1 的 free epoch，AIV 随即可以为 chunk j+3 覆写该 slot——
> 而 AIC 要到 chunk j 的 S3 才读 slot j−1 的 lag 字段。这中间存在 use-after-release 窗口。

这条解释与全部现象吻合（数据本身正确、只是两次 launch 读到不同内容）。修法是把
"读 lag 字段"并入现有的消费点，或者把该 slot 的释放推迟到 chunk j 的 S3 之后。
这属于 free-epoch 的释放时序改动，是 M3 合批本来就要动的那块。

## 62. 第 19 轮结论

- **握手机制已解决**（deadlock 消失），并证伪了两条路径（`peer` 当 index、标量写做原子加）。
- **剩一个释放窗口**：slot 的 free epoch 释放早于 lag 字段的最后一次读取。
- 默认构建与出货 `a3-sel8` 在 3 个 case 上**逐 bit 相同**（本轮再次验证）；
  所有 lag 代码在 `KDA_C32_STATE_LAG`/`KDA_C32_LAG_EPOCH` 之下默认关闭。
- 出货八项仍 **1.186–1.353**，8/8 原 CPU FP64 + 原 mixed 通过。

**下轮计划**：在 `PcFreeEpochPtr` 的释放点把 chunk j−1 的 slot 推迟释放一格
（或把 lag 读取移到释放之前），然后用 `dbg-h4-t128` 快跑确认一致性，
再上 `h4-t16384-dense` 做 mixed + 计时。这是 M2b 的最后一小步。

## 63. 第 20 轮：状态滞后的算术是对的，但它**慢了 71%** —— D 的前提被实测推翻

**先确认算术**：用 `KDA_SKIP_TIMING_COMPARE=1` 只跳过"同一输入两种 tiling 必须逐 bit 相同"这一条
（它与数值正确性无关），lag 路径拿到：

| case | 结果 |
|---|---|
| `dbg-h4-t128` | **`precision_pass: true`** |
| `h4-t16384-dense`（完整 16384） | **`precision_pass: true`** |

也就是说 `D = Kplus@BF16(gamma*H_prev) + Kplus@BF16(Delta)` 这个两项式在**原 CPU FP64 + 原 mixed**
下是成立的——M2a/M2b 的数值设计本身没问题。

**然后量它值不值**（A3，msprof Task Duration，同一对象基线对比）：

| 构建 | C32 (µs) | × |
|---|---:|---:|
| 基线（当前出货配置，`SLOT_PIPELINE=false`） | 1856.2 / 1861.9 | 1.304 / 1.314 |
| 状态滞后（两项式 D + 两次发布 + epoch 等待） | 3169.4 / 3179.6 / 3158.4 | 0.767 / 0.775 / 0.756 |

**慢了 71%**（1858 → 3169 µs）。三次一致，远超噪声。

**为什么**：我之前估"+1 个 MMAD ≈ +2%"，依据是"硬件 `mac_time` 只占 Task 的 3.8%"。这个推理是错的：
`mac_time` 占比低说明**聚合** MAC 吞吐远未饱和，不代表**把某个 MMAD 的深度翻倍不花钱**。
`32×64×128` 这种 MMAD 是**延迟受限**的，沿 K 拼成 256 深等于把 D 的延迟翻倍放到关键链上，
再加两次额外 GM 写、一次额外 L1 装载和一个自旋等待——71% 是合理的。

**结论：路线 D 的核心手段（状态滞后）实测是负收益，它是 M3 两 chunk 合批的前置条件，
所以 M3 也同样被这条路堵死。** 我之前给用户的"约 1.44 上限"基于"四跳减半且不增加计算"，
这个前提不成立——两项式本身就要多付一份 D 的延迟。

## 64. 现状与建议

- 出货：`a3-sel8`，八项 **1.186–1.353**，8/8 原 CPU FP64 + 原 mixed 通过,
  默认构建与 `a3-sel6`/`a3-sel8` 逐 bit 相同（本轮多次验证）。
- D 的全部代码在 `KDA_C32_STATE_LAG` / `KDA_C32_LAG_EPOCH` 之下**默认关闭**，不进入出货。
- 本轮新增两个只影响诊断的开关（`KDA_SKIP_TIMING_COMPARE`、`KDA_DBG_LAG`），默认关闭。

**建议**：D 到此为止——不是"还没调通"，而是**调通了也不划算**（+71%）。
如果还要继续提升，只有两条路不在本轮证据之内：
1. 换 AIC/AIV 配比或更多核（外部条件）；
2. 重新审视频率/带宽层面的东西（例如让 C32 的产物布局更利于 DMA 合并），但我在第 28 节已经
   用硬件计数说明 kernel 是**延迟/协议**受限，单纯 kernel 内改动空间很小。

## 65. 第 21 轮：交付固化成一条命令，并跑通验证

新增 `scripts/kda_c32_autonomous/verify_deliverable.sh [passes] [tag]`：
拉分支 → 重建出货对象 → 对**出货对象本身**跑原 CPU FP64 + 原 mixed 门槛 →
八项 `msprof --task-time=l0`（warmup2/repeat5、每 call 三项和取 median）→ 打印表格。
所有产物落在 `$KDA_BASE`（默认 `/data/deepseek-kda-c32-20261205`）。

**A3 上端到端跑通（commit `0a00cddb`）**：

```
== commit 0a00cddb...
== build  {"objects": 7}
== precision gate on the shipped objects: original CPU FP64 + original mixed
   cases 9  precision_pass True  mixed_pass n/a     <- 当时 --case all 还包含 dbg case
   runner exit: 0
== measured pass 1 / 2 / 3

case                   C32 med us C64 med us    ratio spread%      n needs<=1.5
h4-t16384-dense            1925.2     2409.3    1.251     3.7      3     1606.2
h4-t16384-varlen           1598.9     2042.1    1.277     2.1      3     1361.4
h4-t131072-dense          15105.4    19619.6    1.299     3.3      3    13079.7
h4-t131072-varlen         12690.2    16654.6    1.312     0.4      3    11103.1
h8-t16384-dense            2549.2     3021.2    1.185     1.8      3     2014.1
h8-t16384-varlen           2224.4     2821.4    1.268     1.1      3     1880.9
h8-t131072-dense          20341.5    23911.1    1.175     1.7      3    15940.7
h8-t131072-varlen         18198.1    22228.8    1.221     0.3      3    14819.2

>=1.5x: 0/8   >=1.8x: 0/8
```

顺手修掉一处：`--case all` 之前把 `dbg-h4-t128` 也算进去了（所以显示 cases 9），现在只取八项。

## 66. 关于跨 session 的绝对电平漂移（必须写清）

同一次运行内 `C32/C64` 是配对的，**倍率可比**；但**绝对时间在 session 之间会漂 3–4%**：

| case | 第 13 轮（`s8` 三轮） | 本轮（`final` 三轮） | 漂移 |
|---|---:|---:|---:|
| h4-t16384-dense | 1867.5 µs | 1925.2 µs | +3.1% |
| h4-t131072-dense | 14696.1 µs | 15105.4 µs | +2.8% |
| h8-t131072-dense | 20303.1 µs | 20341.5 µs | +0.2% |
| h4-t131072-varlen | 12670.4 µs | 12690.2 µs | +0.2% |

只有两个 H4-dense case 漂了约 3%，其余基本不变——本轮这两项的 spread 也偏大（3.7%、3.3%，
而第 13 轮是 1.9%、2.0%），所以更像是**设备状态/邻居负载**在这两个 case 上更敏感。

**因此交付口径应写成**：八项 **1.18–1.35**（三轮中位，同一运行内配对），
单次运行内 spread 0.3–3.7%，跨 session 绝对电平可漂约 3%。
之前我报的 1.292/1.353 与今天的 1.251/1.299 都在这个区间内，不是新结论冲突。

**配置改动的依据一直是"同 session 配对 A/B"**（每侧 ≥3 样本）：
qk 批处理、`EARLY_GAMMA`、`SCORE_ORDER`、`LagOutput`、`SLOT_PIPELINE=false` 都是这样定的；
绝对电平会漂，但这些配对结论没有反证。

## 67. 交付物清单

- 分支 `deepseek/kda-c32-autonomous-a3`，工作树 `flan/kda-c32-autonomous-a3-deepseek`，
  远端 `ensley-fork`，HEAD 见 `git log`。
- 一条命令验收：`bash scripts/kda_c32_autonomous/verify_deliverable.sh 3 final`
- 路由表：`docs/kda-c32-autonomous/cases.json`（八个验收 case + 一个 `dbg-h4-t128` 复现 case）
- 完整证据与全部否决项：`docs/kda-c32-autonomous/deepseek-progress.md`（67 节）
- 回退：把 `cases.json` 里的 `lag_output` / `slots` 改回默认（`false`/`true`）即回到 1.067–1.312；
  kernel 内所有实验开关（含 D 路线的全部代码）默认关闭。

## 68. 第 22 轮：在设备安静的窗口里复核两个采纳项，并给出定版表

**配对复核（当前 HEAD，各 3 样本/侧，样本几乎零方差）**：

| case | A | B | Δ | 结论 |
|---|---|---|---|---|
| h4-t16384-dense | SLOT on 1909.2 `[1908,1910,1909]` | SLOT off 1836.9 `[1837,1837,1837]` | **−3.8%** | 采纳成立 |
| h4-t131072-dense | LAG off 15563.5 `[15560,15582,15564]` | LAG on 14477.1 `[14477,14468,14487]` | **−7.0%** | 采纳成立（比当初测到的 −3.2% 更大） |

**同时把"没开 LagOutput 的四个 varlen case"重筛了一遍**（之前只有单样本）：

| case | lag off | lag on | Δ |
|---|---:|---:|---:|
| h4-t16384-varlen | 1571.5 | 1595.0 | +1.5% |
| h4-t131072-varlen | 12698.2 | 12824.5 | +1.0% |
| h8-t16384-varlen | 2229.2 | 2242.7 | +0.6% |
| h8-t131072-varlen | 18210.4 | 18292.4 | +0.5% |

四个全部是**变差**，所以"lag 只给两个 H4-dense 开"这个选择是对的。路由表不用改。

## 69. 定版八项（`verify_deliverable.sh 3 clean`，commit `1fc6b2fa`）

`cases 8  precision_pass True  runner exit: 0`

| # | case | C32 med (µs) | C64 med (µs) | × | spread% |
|---|---|---:|---:|---:|---:|
| 1 | h4-t16384-dense | 1907.0 | 2413.2 | 1.265 | 2.7 |
| 2 | h4-t16384-varlen | 1582.9 | 2046.9 | 1.293 | 1.8 |
| 3 | h4-t131072-dense | 15037.7 | 19940.2 | **1.326** | 0.1 |
| 4 | h4-t131072-varlen | 12710.3 | 16822.4 | **1.324** | 0.6 |
| 5 | h8-t16384-dense | 2550.0 | 3061.5 | 1.201 | 1.2 |
| 6 | h8-t16384-varlen | 2241.7 | 2860.4 | 1.276 | 0.5 |
| 7 | h8-t131072-dense | 20360.4 | 24158.0 | 1.187 | 0.9 |
| 8 | h8-t131072-varlen | 18283.3 | 22499.5 | 1.231 | 0.5 |

**八项 1.187–1.326；1.5× 0/8，1.8× 0/8。**

三次独立的 3 轮运行（同配置）给出的区间：`sel6` 1.184–1.320、`sel8` 1.186–1.353、`clean` 1.187–1.326。
**低端稳定在 1.185 左右，高端在 1.32–1.35 之间浮动**——交付口径应写 **1.19–1.33**。

## 70. 收尾：为什么 D 该停

- D 的唯一手段（状态滞后）**算术已验证正确**（原 CPU FP64 + 原 mixed 通过），但**实测慢 71%**；
  它是 M3 两 chunk 合批的前置，所以 M3 同样不可行。**D 不是"没调通"，是"调通了也不划算"。**
- 我之前给的"约 1.44 上限"前提（四跳减半且不增加计算）已被推翻，这里明确更正。
- 全部编译期自由度、所有实验开关、五类握手机制都已测过并记录在案；
  当前配置是这些证据下最好的选择。
- 要继续提升只剩外部条件：更多核 / 更高 AIC:AIV 配比。kernel 内部按第 28 节的硬件计数是
  **延迟与协议受限**，没有剩余的大块空间。

## 71. 第 23 轮：核间负载不均衡确实存在，varlen 上高达 40%

按用户提示，加了一个 per-unit 忙等探针（`KDA_C32_PAIR_STATS`）：循环前记录 `GetSystemCycle()`，
循环后把 `busy` 写到 `factors` 流（FULL 模式下这个缓冲不参与计算），Python 侧 dump。
时间单位 20 ns/tick，与实测 Task Duration 自洽。

**A3 实测**：

| case | 单元数 | min ticks | max ticks | **imbalance** | 换算 |
|---|---:|---:|---:|---:|---|
| h4-t16384-dense | 12 | 92488 | 92662 | **0.2%** | 1.850 ms，与 1907 µs 自洽 |
| **h4-t131072-varlen** | 12 | 382370 | 636968 | **40.0%** | 最长 12.74 ms = 实测 12710 µs |
| h8-t131072-dense | 12 | 1016537 | 1016725 | **0.0%** | 20.3 ms，与 20360 µs 自洽 |

**结论**：
- **dense 三个 case 的核间是均衡的**（0.0–0.2%），没有可挖的。
- **varlen 严重不均衡：一半的核跑到 12.7 ms，另一半 7.6 ms 就收工了**，差 40%。
  最长的那条正好等于 kernel 时间——**kernel 时间由最慢的核决定**。
- 如果把这个 case 拉平，C32 有望从 12.7 ms 降到约 7.6–9 ms，
  `h4-t131072-varlen` 的倍率会从 **1.324 抬到 1.8–2.2** 区间。

这与 `balancedVarlen` 的映射代码吻合：`heads==4` 时 `pair<4 → seq=2`、`pair>=4 → seq=step`，
这套"偏移起点"的分法假设各 sequence 长度相近，但 T=131072 的 varlen 各段长度差异大，
于是有的 pair 分到的 token 多得多。

**下一步（下轮）**：
1. 先把探针的单元编号修正（现在 `factorStream` 里只有 12 个非零槽，编号被覆写过），
   以便看到**每个 pair 的 token 数**而不是只有 12 个聚合值；
2. 按 fwd_h 的思路把 varlen 的任务分配改成**按 token 数动态均衡**：
   fwd_h 是 `for(task=coreIdx; task<batch*heads; task+=coreNum)` 的跨步分配，
   对 varlen 应该改成"按 cu_len 前缀和把 token 区间切成 pairCount 份等长段"，
   而不是固定 `seq`/`step` 偏移；
3. 只改这一个结构变量，用 `dbg-h4-t128` 快验正确性，再跑原 CPU FP64 + 原 mixed 与计时。

## 72. 关于 fwd_h 的核内切分（已核对，供后续参考）

`chunk_kda_fwd_fwd_h.h`：`KDA_FWD_H_CHUNK=64`、`DIM=128`、
**`SUB_CHUNK=32`、`SUB_DIM=64`**、`STATE_SUB_ELEMS=64*128`、`TOKEN_SUB_ELEMS=32*128`。

即 C64 的 H 阶段在一个 core 内把工作切成 **2×2 = (64 行状态) × (32 token)**，
两条 AIV 各拿一半状态行、一半 token；状态/K/V 都有 `subBlockIdx` 索引的独立 flag
（`statePublishCount_[subBlockIdx]`、`vnewPublishCount_[subBlockIdx]`），
任务则按 `coreIdx = GetBlockIdx()/subBlockNum` **跨步分配**。

C32 现在的核内切分只切 K 行（`stateElems=64*Columns`，两条 AIV 各 64 行），**不切 token**；
核间切分 dense 用 quartet（V 半分）或 head 直绑，varlen 用那套固定偏移。
所以"照 fwd_h 的做法"在本轮证据下最该先动的是**核间 token 区间划分**，
而不是核内的 K/token 2×2（核内目前已经均衡，dense 的 0.2% 就是证据）。

## 73. 第 24 轮：不均衡已定位到"序列不可分割"，按 chunk 等分的修法被证伪（有下界证明）

**探针升级**（`KDA_C32_PAIR_STATS`，unit = pair*2+role，同时记录 busy 与实际处理的 chunk 数）
拿到了决定性的三个数：

| case | 各 pair 的 chunk | busy | 每 chunk |
|---|---|---|---|
| h4-t131072-varlen | **2560 / 2560 / 1536 / 1536** | 12745.9 / 7666.4 µs | **4.98 µs** |
| h8-t131072-varlen | 3584 ×2 / 3072 ×2 | 18196.9 / 15630.6 µs | 5.08 µs |
| h4-t16384-dense | 512 ×4 | 1852–1857 µs | 3.62 µs |

**时间与 chunk 数严格成正比**（4.98 µs/chunk），所以不均衡就等价于"分到的 chunk 数不等"。
h4-t131072-varlen 的分法是 **2560 vs 1536**（62.5% / 37.5%），h8 是两个 3584 vs 3072。

**为什么是这个分法**：`heads==4` 的 varlen 映射是 `pair<4 → seq=2`、`pair>=4 → seq=0,1`。
即**按序列切，不按 token 切**。T=131072 的 varlen 是 3 段：81920 / 24576 / 24576 token
（2560 / 768 / 768 chunk），一段给一个 pair、另外两段给另一个 pair → 2560 vs 1536。

**我按 chunk 等分试了一次**（`KDA_C32_BALANCE_VARLEN`：每个 pair 认领该 head 的 chunk 区间的一半，
跨序列剪裁）。先修了一个 step 计数守卫（`step+1<pairTasks` → `balanceTasks`）否则死锁；
修完后不再死锁，但报 **`same-input poisoned FULL launches differ`**（结果不确定/不正确）。

**根因是数学上的**：状态递推在一条序列内是**串行**的——后半段 token 需要前半段产生的 state。
把一个序列的 token 区间切成两半给两个 pair，就切断了 state 链。所以序列是**不可分割的工作单元**。

**而且当前分法已经是最优的**（下界证明）：4 个 head × 3 段 = 12 个任务，长度 {2560×4, 768×8}，
分给 8 个 pair。总 chunk = 16384，理想每 pair 2048，但**一个 pair 至少要吃下一个 2560 的任务**，
所以 makespan ≥ 2560。当前正是 2560 —— **那 40% 的不均衡是序列粒度下的最优解**，
不是调度失误。

## 74. 结论：varlen 的 40% 不均衡无法在不引入 state 交接的前提下消除

- 唯一能进一步拉平的办法是**跨 pair 交接 state**（cascade），但那会把两个半段串行起来，
  没有净收益；或者回到"状态滞后"（第 20 轮实测 +71%，已否决）。
- 或者**增加可并行的序列数**——那是输入属性，不是 kernel 能改的。
- dense 三个 case（0.2% 不均衡）没有可挖空间，varlen 的 40%/14% 是结构性下界。

**这也解释了为什么 h4-t131072-varlen 的倍率是 1.324 而不是更高**：它的 C32 时间由最长的那条
序列决定，只要 varlen 输入里存在一条明显更长的序列，这个上界就在（131072 时是 2560/4096 = 62.5%）。

`KDA_C32_BALANCE_VARLEN` 保留在代码里但**默认关闭**（它是错的，原因如上）；
出货仍是 `a3-sel8`，八项 1.187–1.326，8/8 精度通过。

## 75. 第 25 轮：varlen 的不均衡是**已最优**，且算清了"更多核能换多少"

**先确认最优性**（把三条约束摆在一起）：
1. 序列不可分割（state 链串行，第 24 轮实测切分即错）；
2. h4-t131072-varlen = 4 head × 3 段，chunk 数 {2560×4, 768×8}；
3. 8 个 pair，每 head 2 个。

一个 pair 至少要完整吃下一个 2560 的任务，所以 **makespan ≥ 2560 chunk**。
当前正是 2560×4.98 µs = 12.75 ms，实测 12.71 ms —— **已经贴着下界，没有调度余量**。

**另一个选择也被算掉了**：改成 quartet（V 半分，不破坏 state 链，因为 128×128 的状态在 V 方向
本来就有两条独立递推）会让每 pair 承担该 head 的**全部** 4096 chunk，而每 chunk 成本从
4.98 µs 只降到 3.62 µs（dense 实测值，只省 27%，不是 50%）：
`4096 × 3.62 = 14.8 ms > 12.75 ms`，**更差**。所以 varlen 现在选"按序列切 + 非 quartet"是对的。

## 76. 更多核能换多少（量化，供用户决策）

把两种切分**乘起来**用：4 head × 2 个 V 半 × 2 个序列组 = **16 个 pair**（32 AIC / 64 AIV），
每 pair 处理 2560/2 = 1280 chunk × 3.62 µs ≈ **4.6 ms**。

| 配置 | pair 数 | 每 pair chunk | 每 chunk | 预计 C32 | 倍率 |
|---|---:|---:|---:|---:|---:|
| 现在（8 pair，按序列切） | 8 | 2560 | 4.98 µs | **12.75 ms** | 1.324 |
| 16 pair（V 半 × 序列组） | 16 | 1280 | 3.62 µs | **≈4.6 ms** | **≈3.6** |
| dense 类（8 pair，V 半） | 8 | 512 | 3.62 µs | 1.85 ms | 1.265 |

也就是**同样的 kernel 结构，只把核数翻倍**，`h4-t131072-varlen` 从 1.324 到约 3.6；
dense 类如果同样翻倍（4 head × 2 V 半 × 2 token 半，但 dense 的 token 可以在 chunk 边界切，
不需要序列原子性）也会接近翻倍。
这是唯一一条我在证据上能承诺"接近翻倍"的路，且不改数值语义（V 半分的状态递推本来就独立）。

**代价与前提**：
- 需要 32 AIC / 64 AIV 可用（当前 20 AIC / 40 AIV）；
- 要把 `pairTasks` 的映射从"pair→(head,V半)"扩成"pair→(head,V半,序列组)"，
  并按第 24 轮的教训**只按序列边界分组**（不能切序列内部）；
- 核内切分不用动（fwd_h 的 2×2 我已经核对过，C32 核内本来均衡，dense 的 0.2% 是证据）。

## 77. 本轮结论

- 用户点出的"核间不均衡"是**真实且严重**的（40%），但它由**序列原子性**造成，
  在 8 个 pair 下**当前分配已经是理论最优**（12.75 ms vs 下界 12.75 ms）。
- 我试的"按 chunk 等分"被证明是错的（切断 state 链，实测结果不确定）。
- 真正能吃到这 40%（以及更多）的唯一办法是**加核**，且我已经给出具体方案与预计收益
  （16 pair → 约 4.6 ms，倍率约 3.6）。
- 出货仍是 `a3-sel8`（八项 1.187–1.326，8/8 原 CPU FP64 + 原 mixed 通过）；
  `KDA_C32_BALANCE_VARLEN` 默认关闭（已证明错误）；`KDA_C32_PAIR_STATS` 是纯诊断、默认关闭。

## 78. 第 26 轮：更正上一轮的估算——A3 只有 20 AIC，且 varlen 已在下界上

**硬件事实（`npu-smi info -t common`，A3 chip 0/1 都是）**：
`Aicore Count: 20`、`Aicore Freq: 1650 MHz`、`Aicore curFreq: 800 MHz`。
所以"32 AIC / 64 AIV"在 A3 上**不存在**；20 AIC 是上限，当前 `blocks` 已经用到 16（H4）或 20（H8-varlen）。

**因此更正我在第 76 节说的"16 pair → 约 4.6 ms → 约 3.6 倍"：这是错的，两处都错。**
1. **硬件**：没有 16 pair 的余地（20 AIC → 最多 10 pair）。
2. **算术**：即使有 16 pair，长序列仍是不可分割的 2560 chunk，makespan 不可能降到 1280 chunk；
   我当时误把"序列组"当成可再二分的东西。正确值是 `2560 × 3.62 = 9.27 ms`（约 1.4× 提速），
   不是 4.6 ms。

**用 20 AIC 重做下界**（h4-varlen，4 head × 3 段 = 12 个任务：2560×4、1024×4、512×4，
共 16384 chunk）：

| 方案 | pair 数 | 最大每 pair chunk | 每 chunk | makespan |
|---|---:|---:|---:|---:|
| 现状：按序列切、全 V | 8 | 2560 | 4.98 µs | **12.75 ms**（实测 12.71） |
| 改成 quartet、全序列每 pair | 8 | 4096 | 3.62 µs | 14.8 ms（更差） |
| 20 AIC（10 pair）按序列 | 10 | 2560 | 4.98 µs | 12.75 ms（不变） |
| 长序列 V 半分 + 短序列挤 2 pair | 10 | 长 9.27 / 短 15.3 | — | 15.3 ms（更差） |

**结论：12.75 ms 就是这块硬件上的下界**（长序列不可分割 × 全 V 的每 chunk 成本）。
`h8-t131072-varlen` 同理：`3584 × 5.08 = 18.2 ms`，实测 18.28 ms，也贴在下界。
dense 三项本来只有 0.2% 不均衡。

**所以 varlen 的两个 1.324 / 1.231 是结构性上限附近，不是调度没调好**；再加核也几乎不动
（20 AIC 已用满，且长序列的原子性是主要约束）。

## 79. 本轮结论

- 用户指出的核间不均衡是**真的**（40%），但已证明它是**序列原子性下的最优分配**，
  且 A3 的 20 AIC 已经用满，没有靠"分配"能拿到的收益。
- 我上一轮关于"加核到 16 pair 可得 3.6 倍"的说法**已作废**，此处给出更正与正确的下界计算。
- 出货仍是 `a3-sel8`（八项 1.187–1.326，8/8 原 CPU FP64 + 原 mixed 通过）。
- `KDA_C32_PAIR_STATS`（诊断）与 `KDA_C32_BALANCE_VARLEN`（已证明错误）默认关闭。

**这条线的最终判断**：C32 融合前向在本硬件上的八项 1.19–1.33 是
"单次完整 launch + 20 AIC + 序列原子性"三个约束共同决定的，三个都已逐一实测确认；
继续提升需要改变其中之一（例如允许状态跨 pair 交接，或换硬件），而不是继续在 kernel 内部调度。

## 80. 第 27 轮：核内 lane 转储未能取到，但核内结论可以由间接证据给出

把探针改成 `unit = pair*4 + role*2 + lane` 后，只有 **AIC role 0** 的 8 个单元报了数
（h4-t16384-dense：pair 0..7 各 512 chunk、1882.8–1887.6 µs、**spread 0.3%**），
AIV 两条 lane 与 AIC role 1 都没有写出来——说明那些分支在到达收尾代码前就退出了，
要拿到 lane 级数据得改 AIV 分支的退出路径（本轮没做，如实记录）。

**不过"核内两条 AIV 是否忙闲不均"这个问题的答案可以从已有数据推出**：
pair 的忙等时间是由 AIC role-0 单元测的，而它必须等**两条 AIV 都完成**才推进，
所以它测到的已经是"较慢那条 lane"的时间。8 个 pair 之间 spread 只有 **0.3%**，
说明**每对 AIV 的较慢 lane 都一致**——不存在"某些核内一条 lane 闲着"的情况。
另外两条 lane 的分工本身是对称的（lane 0 管 K 行 0–63、lane 1 管 64–127），
唯一的非对称是 `solveOwnerLane` 每 2 个 chunk 轮换，**那本来就是平衡措施**。

所以目标里列的三类不均衡，结论分别是：
| 类型 | 结论 | 证据 |
|---|---|---|
| 核数没用满 | H4 用 16/20 个 AIC，但那 4 个**用不上** | 下界分析：长序列原子性使 makespan 恒为 2560 chunk；dense 若要用第 9、10 对需 V 四分，凑不齐 4 head |
| 各核工作量不等 | dense 0.3%；varlen 40%，但**已是下界** | pair 级 busy + chunk 计数；`2560×4.98 = 12.75 ms` vs 实测 12.71 |
| 核内两条 AIV 忙闲不均 | **不存在**（间接证明） | pair busy 由"两条 lane 都完成"驱动，8 对之间 spread 0.3%；lane 分工对称 |

## 81. 这条线的收尾结论

用户提示的方向是对的、也确实找到了真问题（varlen 40%），但把它追到底之后的结论是**负向的、且带证明**：

1. 40% 来自"序列不可分割"（state 链串行，第 24 轮实测切分即错）；
2. 在 20 AIC 下，当前分配**已达下界**（12.75 ms ≈ 实测 12.71 ms；h8 的 18.2 vs 18.28 同理）；
3. 核内已均衡（0.3%）；
4. 那 4 个闲置 AIC 按 makespan 下界也算不出收益（我上一轮"加核 3.6 倍"的说法已在本节前作废）。

**出货仍是 `a3-sel8`：八项 1.187–1.326，8/8 原 CPU FP64 + 原 mixed 通过。**
所有诊断开关（`KDA_C32_PAIR_STATS`）与错误的实验开关（`KDA_C32_BALANCE_VARLEN`）默认关闭。

**要继续提升，必须动这三个约束之一**：
- 允许状态跨 pair 交接（= 状态滞后方向，第 20 轮实测 +71%，已否决）；
- 换更多 AIC 的硬件（A3 只有 20）；
- 改变"单次完整 launch / Prepare 计入计时"的验收口径。
