# round-29-native-cu-h8-pair-actual

H8加权8长+4双head短流完整实现原FP64/mixed、poison/finite、strictNative输出/态、全部三段末槽审计通过；224/672/16384均实际运行。原guard通过，完整Task2892.040us，对照1835.340/1834.880us，C64完整2790.940us，0.965042×，未采用。

独立trace V2全部原精度/strict原CuPair通过，实际双poison窗口±2秒guard通过；trace关闭重编对象逐字节等被测CuPair。局部计数显示consumer Factor等待中位57.27%、Solve18.60%，producer AV Free等待7.01%；其他部分包含score等待，不能叫纯计算。诊断只据局部elapsed，不相加成硬下界、不做跨核时钟相减，也不把trace当速度。

原始包SHA256：`0584b74f0ae30846c03c2ad15dd47f6ba10a88665d9281dcb72b8887f2f75184`。`archive.json`逐文件记录原包路径与原始字节SHA；构建对象、PT上下文及原始全目录保留在本地忽略目录的对应tar.gz，JSON/CSV/工具快照入Git。统计脚本的target_accepted=false保留原样，不能自动当精度、独占或最终八项验收。
