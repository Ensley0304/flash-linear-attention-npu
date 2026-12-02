# P/C S2 pivot 直接读：A2 八项验收

本轮在 `2929dc65` 的完整下一 chunk score 流水上，只移植独立单组路线 `04c82b44` 的 `InvertUnitLower32` pivot 直接读变更。`MulAddDst` 每步直接读 `inverse[k*32]`，写入从第 `k+1` 行开始；保留步末 `PIPE_V` 屏障。P/C 两个 owner 分属不同 AIV，逆矩阵 UB 独立。四槽、任务映射、数值 BF16 边界、IB/CrossCore 事件、host 路由均未改。共享 inverse 头文件也使本 wheel 的单组路由使用新 pivot；因此**固定稳定对照必须从移植前的独立 wheel 加载**。

## 产物、正确性和口径

- 本地与私有 A2 staged `chunk_kda_fwd_32_inverse.h` SHA256 均为 `e8e4a32da8710e977bc1dd0f3043b3b0c49af419624c4d5197cb9e0527d4f39f`。私有 `ascend910b` fused target 和 wheel `package -j8` 编译通过。pivot wheel SHA256 `ea4986a864703f645a703f7887c68c686911e2a6b6c37c2eca8ea28e27fe04c6`，隔离在 `directpivot-venv`；移植前固定 wheel SHA256 `9275ed1d64b08e2d27981fa052b4a2c4a29c3c870a486790e5b4c1558155b836`，隔离在 `fullscore-venv`。两者位于服务器 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/`，没有改公共默认 SoC 注册。A2 私有 fused 注册和 Python 路由仅在 `KDA_A2_C32_DEV=1` 使用，不能称为 A3 实测。
- Ascend910B3、CANN 9.2.0，B1/K=V128，H4/8×T16K/128K 定长和 `cu=[0,T/8,3T/8,T]` 三段变长。`tests/check_chunk_kda_fwd_c32_a3_fp64.py`，seed `20261201`，八项 FP64 方程诊断均完成且无非有限值。normalized RMSE 依次为定长 `0.004135899/0.004228325/0.004208981/0.004140406`、变长 `0.004135499/0.004228193/0.004208493/0.004140381`，逐项与移植前相同；最大绝对误差最高 `5.40479e-5`。原始日志本地 `outputs/chunk-kda-c32-design/a2-directpivot-fp64-all8.log`。一次 CPU FP64 与另一性能进程同受 signal 9 中断，后续串行补跑齐八项；没有将中断认作精度失败。
- `msprof --task-time=l0 --ai-core=off`，每路由预热 1、采样 2，逐行同输入、同物理 NPU 对照：定长在 NPU5、变长在 NPU4。C64 V2 的 Prepare/FwdH/Finalize 共 3 kernel；固定稳定、pivot 前 P/C、单组+和 P/C+ pivot 都是 1 个 `ChunkKdaFwdFused` kernel/launch。列值为完整调用 Task Duration 中位数，单位 µs。固定稳定与 pivot 前 P/C 从原 wheel 重采；C64、单组+和 P/C+ pivot 从新 wheel 采。定长 H4 首次批次与 FP64 并发且后来被 signal 9 中断，已整行串行重采，首次记录只保留作故障诊断。

| 路径 | H | T | C64 | 固定单组 | pivot 前 P/C | 单组+pivot | P/C+pivot | pivot 前÷后 | C64÷P/C+pivot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2246.88 | 3848.45 | 3372.41 | 3691.03 | 3391.49 | 0.994 | 0.663 |
| 定长 | 4 | 131072 | 19145.96 | 31673.72 | 28240.38 | 29993.14 | 27180.88 | 1.039 | 0.704 |
| 定长 | 8 | 16384 | 2880.41 | 3938.71 | 3447.98 | 3744.84 | 3405.15 | 1.013 | 0.846 |
| 定长 | 8 | 131072 | 23449.59 | 31951.46 | 28218.77 | 30131.72 | 27406.20 | 1.030 | 0.856 |
| 三段变长 | 4 | 16384 | 1924.41 | 2441.42 | 2166.12 | 2312.91 | 2101.18 | 1.031 | 0.916 |
| 三段变长 | 4 | 131072 | 16419.09 | 19910.74 | 17626.99 | 18929.84 | 16987.91 | 1.038 | 0.967 |
| 三段变长 | 8 | 16384 | 2760.86 | 2966.57 | 3047.74 | 2804.59 | 3033.43 | 1.005 | 0.910 |
| 三段变长 | 8 | 131072 | 21934.60 | 23792.19 | 24563.80 | 22563.43 | 24052.61 | 1.021 | 0.912 |

原始 `op_summary_*.csv`、日志和 `summary.json` 在服务器 `msprof-directpivot-a2-card5-dense-h4-clean/`、`msprof-directpivot-a2-card5-dense-h8/`、`msprof-directpivot-a2-card4-varlen/`、`msprof-fixed-baseline-and-prepivot-a2-card5-dense/`、`msprof-fixed-baseline-and-prepivot-a2-card4-varlen/` 五个目录；本地复制的五份 summary 及合并脚本在 `outputs/chunk-kda-c32-design/`。该五组分时采集，三方同设备但非同时执行；0–1% 的差别仍可能是时间波动。

八项 P/C+pivot 相对 C64 仍全部慢于 1×，更未到 1.8×；H8 三段变长仍慢于单组+pivot。pivot 对 P/C 的净收益约为 `-0.6%` 至 `3.9%`，不能作为主要结构突破。按长序列最慢 pair 估算，H4 定长约 `27181/4096=6.64 µs/chunk`、H8 定长约 `27406/4096=6.69`、H4 变长约 `16988/2560=6.64`、H8 变长约 `24053/3584=6.71`，显示瓶颈更接近 pair 的共同稳态吞吐，而不是单纯的变长尾部。这里的商不是纯 producer 或 consumer service；下一步需用诊断插桩分开 producer S0/S1/S2、consumer S3–S8b、ready/FREE 等待，再决定是否增加 producer 或改任务池。诊断输出不得用于精度或正式性能验收。
