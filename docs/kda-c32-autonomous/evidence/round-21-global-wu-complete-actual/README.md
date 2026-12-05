# 全部40 AIV的完整GlobalWu V1实测

三个配置均通过32/672/完整16384原CPU FP64/mixed attention、poison/finite及strict对应已验完整路径
的输出/辅助态逐字节比较。真实正负Mb/rawV、Wn/Ub点积界、Gamma、I32/零矩阵审计全部通过。
辅助FP32末态旧strict失败仍单列，模型计时export=false。

| 模型/配置 | 参考/候选/参考(us) | 完整C64(us) | 完整倍率 |
|---|---|---:|---:|
| H4 bands2 | 1788.820/1958.260/1787.740 | 2410.420 | 1.230899 |
| H8 bands1 | 2009.320/2318.340/2010.540 | 3055.700 | 1.318055 |
| H8 bands2 | 2331.900/6450.080/2326.080 | 3049.400 | 0.472769 |

三项原±2秒PID守卫均通过，explicit Task-only，完整C64三task先sum再median，五个正式样本及rawCSV
全部保存。全部无净益，不采用；不能从40 AIV数量宣称流水有效，不外推长/cu。
H8 bands2只有4个Cube生产核，实际显著回退；下一独立变量是将未来Score放到当前WU等待之前，
检查能否隐藏依赖往返，而不是判尚未实现的前看组合无效。

实际构建源/对象在round-19完整包；本包对应map-build.json与加载SHA应完全一致。
完整原始上下文/compact另在归档3be2cb51cf9563e57768445d719febdf6ada15b4617f036ac9814beec5a3e701，
110171867bytes。本目录逐文件原始哈希见archive.json。
