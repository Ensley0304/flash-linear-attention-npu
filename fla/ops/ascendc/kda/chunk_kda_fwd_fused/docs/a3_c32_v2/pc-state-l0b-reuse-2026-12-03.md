# P/C consumer S3 与 S8a 共用 state L0B 候选

基线 `2f2c2e27` 的 consumer AIC 连续调用 `ProjectState32<false>` 与 `<true>`，两次均从同一 L1 BF16 state 装满 L0B 128×128（32 KiB）。S3 先算 Kplus@state，将 D Fixpipe 到 GM 并通知 S4；S8a 再算 Qplus@state，将 E 留 L0C 给 S8b。两次调用间没有修改 state L1、L0B 或进入另一个 MMAD；S3 末尾的 `PIPE_ALL` 使本轮 L0B 读者完成。只在 P/C consumer 的第二次投影省掉 L1→L0B 的 64 次 `LoadDataWithTranspose`，其余公式、Fixpipe、通知、存储布局均不变。

共享的是 **同一 chunk 的 B2**：S3 完成后直到 S8a MMAD 完成，L0B 禁止用于其他 S1/S5/S6/S8b 加载。现 consumer AIC 在两次投影之间只发本地 `CubeReady1`，producer 在另一个 MIX group，不能覆盖本 group L0B。第二次投影仍独立装 Qplus 到 L0A 并发 `MTE1_M`，未假定 L0B 的旧数据可以跨 chunk 存活。L0A 8 KiB、L0B 32 KiB、L0C 128 KiB、L1 200 KiB、AIV UB 180 KiB 和四槽 GM 都保持原预算。回退路径 `RunFixed` 和 C64 未改。

此改动仅省一次32 KiB片上搬运及相关指令，不应预设数倍收益；它也可能因编译调度/旗标语义导致收益很小。私有 opt-in 只作用 P/C 路由，先完成真实内核八项直接 Python FP64精度、单launch，再在同机同卡采 C64 V2、固定稳定与改前 P/C 的完整调用 msprof；任何项失败则撤回实验路由并保留原始证据。

## A2 实测与回退

在 chenlinxin 私有 A2 Ascend910B3/CANN9.2.0 卡0，以私有 DEV guard 让同 Arch22 编译目标可测；公开支持范围未改。首次轮的 wheel 虽含新 host flag，却仍嵌入旧的 fused `.o`，因 CMake `src_copy`/kernel `.done` stamp 未失效；**首次轮作废，未进入下列数字**。将私有构建产物 stamp 改名归档并强制重编，最终 wheel SHA256 `59412022472f96d63e3aec1a3a4a88a20c6045528b007a3e6d79b4b5f22705f2`，两份 fused `.o` SHA256 `a7aeec97381f1b6fc766237c53d1e073a3506d9466e97e8bbcdb94364db5b3e1` / `dec7cec5432826a2980cf86961db89056dd462d1b5b90ec787ecc62b53ef4175`；已从私有 venv 安装路径核对。八项同输入 BF16 输出与已通过直接 FP64 的固定 checkpoint 逐位相同，mismatch/nonfinite 均0。另在该 wheel 上直接重做八项 Python FP64，归一化 RMSE 定长 H4/H8×16K/128K 为 `0.004135899/0.004228325/0.004208981/0.004140406`，三段变长为 `0.004135499/0.004228193/0.004208493/0.004140381`，均无非有限值。

同一卡0、相同种子和输入、`msprof --task-time=l0`，每路预热1、采样2；每个 route 前后均检查卡占用，64个边界记录全 idle，无未知/外部进程。C64 对 Prepare+FwdH+Finalize 的三次 Task Duration 求和；C32 三路均单 kernel/launch。下表单位 µs，C32列为完整融合调用中位数：

| 路径 | C64 | 默认单组 | P/C改前 | L0B复用 | 复用/改前 | C64/复用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 H4 T16K | 2228.00 | 3742.27 | 2883.56 | 2851.28 | 0.9888 | 0.781 |
| 定长 H4 T128K | 19375.53 | 30268.87 | 22808.94 | 22998.86 | 1.0083 | 0.842 |
| 定长 H8 T16K | 2921.77 | 3771.32 | 2923.50 | 2921.39 | 0.9993 | 1.000 |
| 定长 H8 T128K | 23538.45 | 30409.64 | 23395.46 | 23289.07 | 0.9955 | 1.011 |
| 三段 H4 T16K | 1911.79 | 2298.18 | 1815.66 | 1783.79 | 0.9824 | 1.072 |
| 三段 H4 T128K | 16380.59 | 18942.32 | 14138.35 | 14558.17 | 1.0297 | 1.125 |
| 三段 H8 T16K | 2690.68 | 2830.02 | 2592.44 | 2584.34 | 0.9969 | 1.041 |
| 三段 H8 T128K | 22075.66 | 22593.45 | 20494.14 | 20491.10 | 0.9999 | 1.077 |

候选相对改前仅 -1.8%至+3.0%，且 H4/T128K 三段明确回退；两样本不足以精确归因亚百分比差异，八项也全部低于1.8×。因此撤回热路径里的 L0B 复用 opt-in，保留现有 P/C 基线；这次实验不作为解决消费者递推瓶颈的证据。原始 CSV/占用记录留在私有服务器 `msprof-l0b-reuse-card0-fourroute/`，本地摘要为 `outputs/chunk-kda-c32-design/l0b-reuse-card0-fourroute-summary.json` 和 `...-device_occupancy.jsonl`，八项 FP64 日志镜像在 `outputs/chunk-kda-c32-design/l0b-reuse-fp64/`。
