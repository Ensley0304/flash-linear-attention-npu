# 完整双 head、波前和原始 V 打包

所有候选包含原始输入 Prepare/Solve/Gamma/Y/H/O，单 raw14 MIX。H8 V1、波前 V2、
V64 波前 V3 与 H4 V1 原短模型 CPU FP64/mixed、poison/finite通过，均严格匹配驻留
对照。实际 packed Gamma、原始 V 打包和保留的 compact NPU 张量再次审计通过。

| H8 短 dense 候选 | FULL Task µs | 完整 C64 µs | 比率 |
|---|---:|---:|---:|
| Pair V1 | 2491.730 | 3053.899 | 1.225614 |
| Wave V2 | 2050.999 | 3062.179 | 1.493018 |
| V64 Wave V3 | 1921.222 | 3059.398 | 1.592423 |
| 原始 V 在线打包 V9 | 1949.321 | 3038.740 | 1.558871 |

各次都是独立同 context 驻留/候选/驻留，guard通过；驻留对照约1831–1844µs。
都无净收益，不切换公开路由。长/varlen不外推。采集沿用旧 PipeUtilization PMU 模式，
不冒充 task-only 门槛；新口径及复测在 round-11/12。

archive.json 列出所有原始文件 SHA 与归档内路径。完整源快照、对象、上下文和 raw profiler
包在 outputs/kda-c32-autonomous/round-pair-cu/native-pair-cu-v1-v10-evidence.tar.gz，
SHA256 edf5addbf607bd0b39ca1a5e930b379f4cb503a525fe7d8930e61e1393fa894f。
manifest.json 是本目录全部文件的独立逐字节清单。目标未完成。
