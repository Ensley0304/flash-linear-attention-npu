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

## 10. 复现 A2 口径

```bash
cd /home/chenlinxin/dsh-kda-c32-20261205/source
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=7
python scripts/kda_c32_autonomous/build_selected.py --output ../build/selected-build --jobs 8
msprof --task-time=l0 --output=../profile/<case> \
  --application="<venv>/bin/python scripts/kda_c32_autonomous/validate.py \
   --build ../build/selected-build --case <case> --output ../accuracy/prof-<case> \
   --c64 --skip-fp64 --allow-soc Ascend910B3"
python scripts/kda_c32_autonomous/summarize_msprof.py --csv <PROF>/mindstudio_profiler_output/op_summary_*.csv \
  --case <case> --output ../accuracy/eight/<case>.json
```

