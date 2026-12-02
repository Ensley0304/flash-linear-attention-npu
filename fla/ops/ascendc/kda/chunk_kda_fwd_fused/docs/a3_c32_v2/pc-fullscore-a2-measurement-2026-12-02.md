# P/C 完整下一 chunk score 流水：A2 隔离验证

本轮在 [跨 chunk 依赖设计](pc-cross-chunk-dependency-2026-12-02.md) 的第二版候选上只改 producer 调度：两条 AIV 各提前准备下一 chunk 的 16 行，producer AIC 不再等待当前 S2 后才进入下一 S1；consumer 算术、BF16 边界、四槽 GM record、变长任务映射均未改。实验仍仅由 `KDA_A3_C32_PC_EXPERIMENT=1` 打开，默认单组稳定路由、C64 V2 与 CP 回退保留。

## 可复现产物与正确性

- 本分支 `chunk_kda_fwd_32_pc.h` SHA256 `fd22646c81b1dc727b6662571076d6bfb685f79e522b35b3465e8ea6690b5d1a` 与服务器私有 staged 源逐字节相同。首次强制重编时新调用漏传 `gGm`，编译首错为 `PrepareFactors32` 参数类型不匹配；修正并重新生成 staged 源后，`chunk_kda_fwd_fused_ascend910b` 与 `package -j8` 均成功。不能把首次 `.done` 缓存命中当作新源码编译通过。
- 私有 wheel SHA256 `9275ed1d64b08e2d27981fa052b4a2c4a29c3c870a486790e5b4c1558155b836`；位于 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/pc_fullscore_dist/`，安装在单独的 `fullscore-venv`。该私有副本的 fused op def 注册 `ascend910b`，仅私有 venv 的 `_stable.py` 在 `KDA_A2_C32_DEV=1` 时放行 `Ascend910B3`，原文件备份为 `.original`。公开代码/默认平台范围未更改。
- Ascend910B3、CANN 9.2.0；`tests/check_chunk_kda_fwd_c32_a3_fp64.py` 固定种子 `20261201`，B1/K=V128、H4/8×T16K/128K，定长和三段变长 `[0,T/8,3T/8,T]` 八项。全部运行和 FP64 方程对照完成，无非有限值、无同步超时；八项 normalized RMSE 依次为定长 `0.004135899/0.004228325/0.004208981/0.004140406`，变长 `0.004135499/0.004228193/0.004208493/0.004140381`，与第一版 lookahead 数值逐项相同。原始日志服务器 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/a2-fullscore-fp64-all8.log`，本地 `outputs/chunk-kda-c32-design/a2-fullscore-fp64-all8.log`。无 ATK。

## 八项完整调用性能

`msprof --task-time=l0 --ai-core=off`，每路由预热1、采样2；每行 C64 V2、固定稳定 C32、第二版 P/C 使用相同输入与物理 NPU，定长在 NPU5、变长在 NPU4。C64 每次 Prepare/FwdH/Finalize 共3条 kernel；两条 C32 各为1条 `ChunkKdaFwdFused` /1次 launch，未增加预处理或后处理 kernel。表中为每次完整前向 `Task Duration` 中位数，单位 µs。

| 路径 | H | T | C64 | 稳定 C32 | P/C 全 score | P/C÷C64 | C64÷P/C | P/C÷稳定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2253.90 | 3877.25 | 3320.97 | 1.4734 | 0.6787 | 0.8565 |
| 定长 | 4 | 131072 | 19331.74 | 31933.34 | 28084.79 | 1.4528 | 0.6883 | 0.8795 |
| 定长 | 8 | 16384 | 2946.39 | 3947.16 | 3470.86 | 1.1780 | 0.8489 | 0.8793 |
| 定长 | 8 | 131072 | 23467.93 | 31956.72 | 28023.01 | 1.1941 | 0.8375 | 0.8769 |
| 三段变长 | 4 | 16384 | 1900.56 | 2405.99 | 2164.78 | 1.1390 | 0.8779 | 0.8997 |
| 三段变长 | 4 | 131072 | 16296.13 | 19906.61 | 17635.80 | 1.0822 | 0.9240 | 0.8859 |
| 三段变长 | 8 | 16384 | 2721.05 | 2970.87 | 3050.85 | 1.1212 | 0.8919 | 1.0269 |
| 三段变长 | 8 | 131072 | 21833.20 | 24002.91 | 24570.92 | 1.1254 | 0.8886 | 1.0237 |

原始 CSV/summary：服务器 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/msprof-fullscore-a2-card5-dense/` 和 `.../msprof-fullscore-a2-card4-varlen/`；本地摘要 `outputs/chunk-kda-c32-design/a2-fullscore-{dense,varlen}-summary.json`。上一版同机但不同时间的 [八项结果](pc-lookahead-a2-measurement-2026-12-02.md)只作趋势参考：完整下一 score 流水在定长 H4/T16K 的候选时长下降约 3.5%，其余行大多相差不到 1%，说明将 producer AIC 的 S1 提前并未显著缩短最终递推关键链。不同时间的数字不能当作严格配对收益。

八项仍全部慢于 C64，未达阶段 1× 和最终 1.8×；H8 三段变长仍比固定单组慢约 2–3%。下一单变量实验只移植单组路线已单独验证的 `InvertUnitLower32` pivot 直接读优化，保留两 owner、UB slot、GM/flag/路由不变，再跑八项同口径。之后应采 producer/consumer service、ready/FREE 等待与逐 pair 工作量，判断共享 producer 池是否能减少 H8 三段的尾部失衡，而不是继续增加 ready 通知或 ring 深度。
