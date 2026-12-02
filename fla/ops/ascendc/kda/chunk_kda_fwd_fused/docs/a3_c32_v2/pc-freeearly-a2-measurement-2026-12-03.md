# P/C FREE 提前发布：A2 八项完整测量

本轮只把每个 slot 原有一次 `IBSet(FREE)` 从 consumer S7 的 `StateReady` 之后移到同 chunk S4 完成、`VecReady1` 发布之后。四槽、producer/consumer 映射、factor/M-A 的 IB、输出公式与精度边界均未改变。`VecReady1(j)` 时，上一 slot `j-1` 的 producer 字段已在上一轮用完；`LoadProjectState128(j)` 已将上一 State GM 读入 L1，S3 完成并通过 `CubeReady1(j)` 通知 AIV，S8a 也只读 L1。producer 重用该 slot 仅覆盖 factor/metadata/Score/M-A，不覆盖 State/Delta/D/Ccorr。两 AIV 各给自己的 producer lane 发布一次 FREE，原有四槽 credit 数不变。CANN 9.2.0 `IBSet<false>` 的两次 `PIPE_ALL` 与 GM 32 B 读写轮询见 [PC service 诊断](pc-service-diagnostic-2026-12-03.md)；提前发布仅尝试把它与当前 S5–S8b 重叠，并不删除它。

设备为 `Ascend910B3`（A2，CANN 9.2.0），私有 wheel SHA256 `46661c168c2ec252cfc8b50d50eda422abc706fa260c2a5fcb628d11fbb165c6`，`pc.h` 源 SHA256 `100c11f9fceccc925af5027405e15e0df2c01eda1d94102b369139deede67575`。仅私有 A2 wheel 注册 `ascend910b`、私有 venv 在 `KDA_A2_C32_DEV=1` 时放行；公众默认路由仍为单组 C32，C64/CP 回退不变。`KDA_PC_TRACE` **未定义**。完整 C32 路径每次一条 `ChunkKdaFwdFused` Task，C64 V2 每次依次三条 `Prepare + FwdH + Finalize` Task。用 `tests/check_chunk_kda_fwd_c32_a3_fp64.py`、种子 `20261201`，定长四项和 `cu=[0,T/8,3T/8,T]` 变长四项均与前一 P/C 版本得到相同归一化 RMSE（定长 `0.004135899/0.004228325/0.004208981/0.004140406`，变长 `0.004135499/0.004228193/0.004208493/0.004140381`），各项 `actual_nonfinite=expected_nonfinite=0`。未运行 ATK。

msprof 取完整调用 `op_summary.csv` 的 `Task Duration(us)`；每项预热 1 次、采样 2 次，表中为中位数。定长在同一物理 A2 card5、变长在同一物理 card4；各路相同随机种子与 case 输入。固定稳定版为原 `fullscore-venv` wheel SHA256 `9275ed1d64b08e2d27981fa052b4a2c4a29c3c870a486790e5b4c1558155b836`；旧 P/C 直读 pivot 版为 `directpivot-venv` wheel SHA256 `ea4986a864703f645a703f7887c68c686911e2a6b6c37c2eca8ea28e27fe04c6`。表内四路在各自隔离 venv、同设备先后采样；新包中的默认单组 pivot 路由另有记录，不能冒称固定稳定版。

| 路径 | H | T | C64 µs | 固定稳定 C32 µs | 旧 P/C µs | FREE 前移 µs | C64/新候选 | 新/旧 P/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2264.77 | 3873.94 | 3351.43 | 3216.62 | 0.704 | 0.960 |
| 定长 | 4 | 131072 | 19113.03 | 31712.93 | 27129.05 | 27103.75 | 0.705 | 0.999 |
| 定长 | 8 | 16384 | 2933.29 | 3929.98 | 3380.65 | 3315.35 | 0.885 | 0.981 |
| 定长 | 8 | 131072 | 23493.86 | 31857.30 | 27333.42 | 27379.72 | 0.858 | 1.002 |
| 三段变长 | 4 | 16384 | 1921.39 | 2444.59 | 2188.41 | 2039.82 | 0.942 | 0.932 |
| 三段变长 | 4 | 131072 | 16384.68 | 20018.24 | 17226.15 | 17068.70 | 0.960 | 0.991 |
| 三段变长 | 8 | 16384 | 2685.52 | 2981.28 | 3009.36 | 2950.12 | 0.910 | 0.980 |
| 三段变长 | 8 | 131072 | 22038.84 | 24086.87 | 23961.05 | 23907.58 | 0.922 | 0.998 |

仅短 T 的 4.0%/6.8%（H4）与约 2%（H8）有可见收益；四个长 T 的差异约 -0.2% 至 0.9%，接近采样波动。八项仍全部慢于 C64，更未达到 `C64/C32≥1.8`。因此不把“移动 FREE 通知”视为高收益结构结论。它保留为可回退实验，不提升默认路由；下一变量应研究跨组同步协议本身，先只替换 FREE，再验证双 AIV、slot/task 代际和八项完整调用。

原始 `op_summary_*.csv` 和 msprof 日志在 A2 私有 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/msprof-freeearly-a2-card{4,5}-{varlen,dense}/`、`msprof-directpivot-paired-card{4,5}-{varlen,dense}/`、`msprof-fixedstable-paired-card{4,5}-{varlen,dense}/` 的实际对应目录。六份本地 summary JSON 位于 `outputs/chunk-kda-c32-design/{freeearly,directpivot-paired,fixedstable-paired}-{dense,varlen}-summary.json`；每份含两次样本和 CSV 实际路径。按需重采时勿与 CPU FP64 或其他性能进程并发。
