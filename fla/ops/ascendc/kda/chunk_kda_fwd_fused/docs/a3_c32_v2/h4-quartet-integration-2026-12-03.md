# H4 dense quartet 快照集成

本分支从独立仓 `kda-c32-a3-single-opt` 的 `24620a1f` 复制六个 Arch22 kernel/Host 源文件，逐文件按 LF 归一化后与该提交的工作树逐字节核对一致。该提交基于本分支现有代码祖先 `a3cfff1a`，只在私有 `KDA_A3_C32_PC_EXPERIMENT=1`、`KDA_A3_C32_H4_QUARTET=1` 且 H4、单段、T16K/T128K、无 initial/final state 时启用 2P:2C V64 quartet；默认 RunFixed、C64/CP 与其余六项的原 P/C 路由仍保留。profiling 脚本只补了 quartet BlockNum 16 的断言，保留本分支原有的设备进程归属检查。

原分支的[quartet 布局与八项验证](h4-quartet-design-2026-12-03.md)、[S4 批量行缩放八项验证](h4-quartet-s4-batch-2026-12-03.md)和其各自 JSON 摘要一并归档。本次源文件是已测 `24620a1f` 的**相同快照**，未因复制动作再重复八项或另称新的设备实测。最近一次原仓 A2 Ascend910B3/CANN9.3.0 同卡完整调用，H4/T16K、T128K 定长 quartet 为 2373.75/18759.77 µs，C64 为 2236.53/19013.71 µs；每项 C32 单 kernel/launch，原四形状定长和三段变长八项 checkpoint 均逐位等于 FP64 已验输出。相对 C64 的 1.8× 目标仍未达到。

下一步仅用这条当前最快的 H4 dense 路径做不改写正常输出的关键链诊断；trace 的时间和精度须单独验证，不能将先前破坏输出的 1P:1C 插桩结果当作 quartet 的生产瓶颈。
