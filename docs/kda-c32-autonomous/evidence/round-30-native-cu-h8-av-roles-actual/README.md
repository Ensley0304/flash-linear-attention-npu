# round-30-native-cu-h8-av-roles-actual

完整H8 cu 4score AIC/16state AIC、32独立S0 AIV/8Corr AIV，全部原始在线Prepare/score/solve/原Y/Gamma/Delta/全部history输出。224、672和原16384均原CPU FP64/mixed、poison/finite、strictNative输出和辅助态、实际每seq末槽Gamma审计通过。

原guard通过Task正向1794.540us/C64完整2790.660us=1.555084×；反向1792.540/1794.480us，C64完整2785.340us=1.553851/1.552171×。同轮Native对照约1836–1839us，净改善约2.3–2.5%，仍未到1.8；未外推长case，未切换公开路由。workspace20878848bytes。后续诊断源码与本次trace-off V1按各自frozen-source区分，不能用新文件SHA冒充旧原始源码。

原始包SHA256：`47f095581d4dd3ad922f3dca38e5011cfbf72d6a0b06d493a67173b748b0fc83`。`archive.json`逐文件记录原包路径与原始字节SHA；构建对象、PT上下文及原始全目录保留在本地忽略目录的对应tar.gz，JSON/CSV/工具快照入Git。统计脚本的target_accepted=false保留原样，不能自动当精度、独占或最终八项验收。
