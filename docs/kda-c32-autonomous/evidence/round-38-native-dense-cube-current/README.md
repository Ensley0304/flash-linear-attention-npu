# round-38-native-dense-cube-current

H8 dense CubeCorr已完整32/672/16384原CPU FP64/mixed、poison/finite、实际Gamma/负beta-K/beta-V/单位阵通过。正反guard通过，C321748.400/1750.140/1751.440us，完整C64/C32=1.726–1.728；matched Native ginput1735–1738us更快，不采用CubeCorr dense。

同包保留CuCubeCorr current-index-v2，重编对象逐字节等round-37第三目标；长Cu第一次672审计布局失败的原始结果/上下文/构建和恢复说明也保留。失败属于将候选3H槽与final-only Native H槽作比较，原精度已过；未把该次审计失败声称为全产物通过，后续round-40使用同布局实际对照。实际Dense审计器由源tar冻结，与后来添加布局断言的当前审计器分别保存。

原始包SHA256：`e6e3ca968892c70a3d81c11f734dc498b2a1a37a7798e3251f3b41cef26330ec`。manifest逐文件原字节hash；完整对象/PT/原profile在原包，本地outputs忽略目录与A3私有目录均保留。统计占位target_accepted=false不改写，实际精度/守卫/最终全八项分别判定。
