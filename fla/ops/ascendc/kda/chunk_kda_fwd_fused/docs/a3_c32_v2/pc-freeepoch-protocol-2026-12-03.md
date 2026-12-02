# P/C 四槽 FREE 代际协议

范围仅八个固定 B1/K=V128/C32/H4或8/T16K或128K 定长与三段变长 case。第一轮只替换跨组 FREE 的 `IBSet/IBWait`；factor-ready、M/A-ready、task-done 仍用原 IB 协议，S0–S8b 数学和现有 FREE 发布时点均不变。公众默认仍为单组 C32；本协议只在 `KDA_A3_C32_PC_EXPERIMENT=1` 的实验 P/C 路由中使用。

## 生产、消费和最后使用

每个 resident pair 有 4 个 GM record。对一个 slot，producer 的两条 AIV 分别写自己的 16 行 factor/metadata，producer AIC 写 Score；只有 owner AIV 写 M/A。consumer 的 AIC 已完成上一 chunk 的 producer 字段消费，且当前 chunk 的 `LoadProjectState128` 已将上一 State GM 读到 L1、完成 S3 后发 `CubeReady1`；S8a 随后仅用 L1 State。consumer AIV 在 `CubeReady1` 后完成当前 S4 的 Ccorr GM store、等待 `MTE3_S`、发布 `VecReady1`，此时每 lane 发布上一 slot 的 FREE。producer 复用旧 slot 时只覆盖 factor/metadata/Score/M-A，不写旧 State/Delta/D/Ccorr。`CubeReady1` 与 S4 的现有完成事件保持；FREE 标量发布不会替代这些事件。

## 每槽每 lane 的所有权

`factor` 与 `solve` 两组 IB flag 各 `4 slots × AIV count × 32 B`。新的 FREE 是 `4 slots × AIV count × 128 B`；实际只使用 producer AIV 的 index，consumer 同 lane 映射到 `index-2`。`done` IB flag 接在 FREE 区之后。flag base 在 kernel 中向上对齐 128B，host workspace 多预留 128B；总 flag 预算为 `800 B × AIV count + 128 B`，其中 800=8×32+4×128+32。A2 CANN 9.2.0 的 `kernel_scalar.h` 明确 DAV2201 bypass 写仅在每 128B 范围的前 32B 有效，故不能复用原 FREE 的 32B stride。

每个 FREE flag **只有 consumer 对应 AIV lane 写**（包括初始化为零），对应 producer AIV lane 只读。首次初始化在同一次 launch 内完成，dense 每 task 的原有 `SyncAll`、varlen launch 入口的原有 `SyncAll` 使全组初始化先于任何读取。每次发布 `WriteGmBypassDCache<int32_t>(epoch)` 后执行 `DataSyncBarrier<DDR>`，保证标量 GM 写完成；producer 使用 `ReadGmBypassDCache` 轮询，读不到期望值时至少隔 4 个 `GetSystemCycle()` tick 再试，避免无节制密集标量 GM 读。读值控制后续 DMA 写入旧 slot 的分支；`DataSyncBarrier` 只保证标量内存访问，**不被用于代替**前述 `MTE3_S`、`CubeReady1` 或异步搬运完成。

对当前 task 的 chunk `j`：consumer 在 `j≥1` 且 `j-1+4<chunks` 时发布 slot `(j-1)%4` 的代际 `base+floor((j-1)/4)+1`；producer 在准备 chunk `k≥4` 前等 slot `k%4` 的代际至少达到 `base+floor(k/4)`。每个 task 长度均为 4 的倍数，结束时 `base+=chunks/4-1`。各 pair 的 producer 和 consumer 以完全相同的 task/chunk 顺序推进，故三段变长跨 task 的 base 单调且不会消费旧 task 的残留值；例如一个 64-chunk task 各 slot 发布 15 次，下一个 task 的第一个复用等待 16。一个 slot 的下一代发布无法越过 producer 的上一代消费：consumer 要进入后续 chunk 必须先取得 producer 对该 chunk 的 factor/M-A ready，因此读取 `>=expected` 不会错误跨代。

本协议未改变 resident group 数；H4 dense 为 8、H8 dense 为 16、三段 H4 为 16、H8 为 20，均不超过目标 20 AIC/40 AIV。外部仍单次 `ChunkKdaFwdFused` launch。初版已在私有 A2 CANN 9.2.0 上以 `-j16` 编译通过，私有 wheel SHA256 `72248f30db48aded5031b7eb18b335a97d8d3c227110405ee78346e49e88dc21`。八项 FP64 的归一化 RMSE 与前一 P/C 版逐项完全相同（定长 `0.004135899/0.004228325/0.004208981/0.004140406`，三段变长 `0.004135499/0.004228193/0.004208493/0.004140381`），非有限值均为零。精度通过只证明本轮八个输入的正确性，不能单独证明无偶发跨核竞态。

## 八项完整调用结果

`msprof --task-time=l0` 记录 `op_summary.csv` 的 `Task Duration(us)`，每项预热1次、采样2次，下表中位数。定长与上一 FREE 前移包均在 A2 card5，三段变长均在 A2 card4；C64 在本候选同一 wheel/同一设备/同输入重新采样，逐次合计 Prepare、FwdH、Finalize 三条 task；C32 候选每次只有一条 `ChunkKdaFwdFused` task。此前固定稳定 C32 的同 card/同输入样本见 [FREE 前移八项](pc-freeearly-a2-measurement-2026-12-03.md)，本轮没有把新 wheel 的单组 pivot 路由冒称该稳定版。

| 路径 | H | T | C64 µs | FREE 前移 µs | FREE epoch µs | C64/epoch | epoch/前移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2244.63 | 3216.62 | 3160.14 | 0.710 | 0.982 |
| 定长 | 4 | 131072 | 19343.96 | 27103.75 | 25706.20 | 0.753 | 0.948 |
| 定长 | 8 | 16384 | 2902.07 | 3315.35 | 3189.64 | 0.910 | 0.962 |
| 定长 | 8 | 131072 | 23520.08 | 27379.72 | 25800.95 | 0.912 | 0.942 |
| 三段变长 | 4 | 16384 | 1911.90 | 2039.82 | 2035.25 | 0.939 | 0.998 |
| 三段变长 | 4 | 131072 | 16297.72 | 17068.70 | 16605.97 | 0.981 | 0.973 |
| 三段变长 | 8 | 16384 | 2753.01 | 2950.12 | 2858.28 | 0.963 | 0.969 |
| 三段变长 | 8 | 131072 | 21801.09 | 23907.58 | 22553.44 | 0.967 | 0.943 |

长 T 提升约 2.7–5.8%，短 T 提升约 0.2–3.8%，但全部八项仍慢于 C64，更未达到 `C64/C32≥1.8`。该协议有稳定正收益，适合保留在实验路由作后续 A/B 基础；不能把已测的 FREE 收益外推到 factor/M-A ready 或与 Delta-ready 提前实验直接相乘。原始 CSV 与完整日志在服务器私有 `msprof-freeepoch-a2-card5-dense/`、`msprof-freeepoch-a2-card4-varlen/`；本地 summary 分别为 `outputs/chunk-kda-c32-design/freeepoch-{dense,varlen}-summary.json`，含两次样本、Block Num、实际 CSV 路径。

官方 [ReadGmByPassDCache](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/scalar_compute/ReadGmByPassDCache_ISASI.md) 与 [DataSyncBarrier](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/sync_control/intra_core_sync/DataSyncBarrier_ISASI.md) 文档说明 bypass GM 读和标量访问顺序；实际 DAV2201 128B 限制以 A2 安装版 `asc/impl/basic_api/kernel_scalar.h` 为准。
