# P/C 半块 S0 lookahead：A2 隔离验证

本轮仅评估 `f8ee8418` 的单变量改动：producer 的非 owner AIV 在当前 owner 求逆期间准备下一 chunk 自己负责的 16 行 S0。它尚未做到完整 `S1(j+1) ∥ S2(j)`。实验开关为 `KDA_A3_C32_PC_EXPERIMENT=1`；默认 `RunFixed`、C64 V2、CP 路径不变。

## 产物与环境

- 设备：`chenlinxin@179.166.1.3`，`Ascend910B3`（DAV_2201），CANN 9.2.0，torch 2.7.1、torch_npu 2.7.1.post6。定长测量在 NPU 5、变长在 NPU 4；每一行的 C64/稳定 C32/候选 C32 使用同一物理 NPU、相同随机种子和输入。**这不是 A3 实测**，不得将它与已有 A3 耗时跨设备相除。
- 私有源码 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/repo` 的 `chunk_kda_fwd_32_pc.h`、`chunk_kda_fwd_32_prepare.h` SHA256 分别为 `c32d684ed86603483306282d2264d1cde89972f16a58f23be64e742d63114c79`、`8b9e7e8996bc7afe078f03823266e0ccb731280bf8ff94a3c9aa13182799c6b5`，与本分支逐字节相同。私有副本的 fused op def 注册 `ascend910b`，私有 venv 中的 `_stable.py` 只在 `KDA_A2_C32_DEV=1` 时允许 `Ascend910B3` 调用，原文件备份为 `_stable.py.original`；开发分支的公开 SoC 注册和 Python guard 未放宽。
- `.run` SHA256 `fc2d68b5d820e5d7d369842f4a501242337d7b5dbc093e680a40c81586cc8a5f`；私有 wheel SHA256 `5285f34b9d7f8e678b499411fab2d165379eab67551bbf82eed6bb319f49fd04`。`fla_npu_opp_manage --status` 显示该 venv 的私有 OPP 为唯一 base layer，包含 `ChunkKdaFwdFused`、Prepare、FwdH、Finalize。`-j128` 的早期构建发生 137 和残留锁；确认私有目录无活动进程后将旧锁改名留档，`cmake --build build --target package -j8` 成功，wheel 用 `build_py --opp-run=build_out/fla_npu_linux-aarch64.run` 嵌入已构建包，未重复编译 OPP。

## Python FP64 精度

固定 `B=1, K=V=128, H={4,8}, T={16384,131072}`，随机种子 `20261201`；变长固定 `cu=[0,T/8,3T/8,T]`。使用 `tests/check_chunk_kda_fwd_c32_a3_fp64.py`，无 ATK。八项候选均无非有限值，归一化 RMSE 依次为：定长 H4/T16K `0.004135899`、H4/T128K `0.004228325`、H8/T16K `0.004208981`、H8/T128K `0.004140406`；变长同序 `0.004135499`、`0.004228193`、`0.004208493`、`0.004140381`。最大绝对误差范围 `3.19e-5` 至 `5.40e-5`，与 A3 已核过的 FP64 误差档位一致。原始日志：服务器 `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/a2-pc-fp64-all8.log`；本地 `outputs/chunk-kda-c32-design/a2-lookahead-fp64-all8.log`。

## 完整前向性能

`msprof --task-time=l0 --ai-core=off`，各路由预热 1 次、采样 2 次，表中为每次完整调用的 `Task Duration` 中位数，单位 µs。C64 V2 每调用 Prepare+FwdH+Finalize **3 条 kernel**；固定稳定 C32 与实验 P/C C32 各 **1 条 kernel/1 次 launch**，没有额外预处理或输出适配 kernel。两次采样的最大相对全距为 2.89%（定长 H4/T16K C64）。

| 路径 | H | T | C64 | 稳定 C32 | P/C lookahead | P/C÷C64 | C64÷P/C | P/C÷稳定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2255.74 | 3893.08 | 3443.02 | 1.5263 | 0.6552 | 0.8844 |
| 定长 | 4 | 131072 | 19147.30 | 31683.30 | 28312.20 | 1.4787 | 0.6763 | 0.8936 |
| 定长 | 8 | 16384 | 2886.40 | 3944.40 | 3462.00 | 1.1994 | 0.8337 | 0.8777 |
| 定长 | 8 | 131072 | 23457.50 | 31954.31 | 28212.89 | 1.2027 | 0.8314 | 0.8829 |
| 三段变长 | 4 | 16384 | 1910.00 | 2421.01 | 2149.02 | 1.1251 | 0.8888 | 0.8877 |
| 三段变长 | 4 | 131072 | 16314.67 | 20057.91 | 17690.09 | 1.0843 | 0.9222 | 0.8820 |
| 三段变长 | 8 | 16384 | 2708.19 | 2964.75 | 3064.37 | 1.1315 | 0.8838 | 1.0336 |
| 三段变长 | 8 | 131072 | 21573.06 | 23911.27 | 24752.06 | 1.1474 | 0.8716 | 1.0352 |

原始 `op_summary_*.csv` 与摘要分别保留在服务器 `.../msprof-lookahead-a2-card5-dense/` 和 `.../msprof-lookahead-a2-card4-varlen/`；本地摘要为 `outputs/chunk-kda-c32-design/a2-lookahead-{dense,varlen}-summary.json`。A3 上两次尝试均因其他全卡任务在首个 C64 profiler 后进入目标 Chip，被脚本设备守卫拒绝，未计为有效候选结果。

## 判定与下一步

八项精度和单 launch 通过；八项 P/C/C64 都大于 1，未达到阶段追平或最终 `C64/P/C≥1.8`，故不提升默认路由。半块 S0 预取在六项改善稳定版约 10–12%，H8 三段变长因 20 个常驻 P/C pair 分摊 24 条序列/head 递推链而退化约 3–4%。下一结构实验需要使下一 chunk 的**完整** score 因子在当前 S2 期间就绪，证明 producer AIC 的 `S1(j+1)` 与两个 AIV 相邻 chunk 的 S2 可重叠；必须先重新设计每 lane 的 CrossCore flag 轮次、两代 UB metadata、四个 GM slot 的 FREE/最后读，以及 H8 变长任务分配。单靠继续加半块预取或通知，不能推导 1.8×。
