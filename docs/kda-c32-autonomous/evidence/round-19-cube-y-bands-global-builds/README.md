# Cube Y bands/H8实际结果与GlobalWu编译

V7 H4 bands2、H8 bands1均实际通过32/672/完整16384原CPU FP64/mixed attention、poison/finite、
真实产品点积界、正负Mb/rawV、Gamma与I32/零矩阵审计。H4还逐uint8等已验V6输出与辅助末态。
辅助FP32末态旧strict失败单列，不声称导出接口原strict通过。

| 模型 | 同context参考/候选/参考(us) | C64完整(us) | 完整倍率 |
|---|---|---:|---:|
| H4 bands2 | 1784.340/1786.620/1782.220 | 2403.140 | 1.345076 |
| H8 bands1 | 1840.320/1998.660/1839.040 | 3045.860 | 1.523951 |

两项原±2秒PID守卫通过，explicit Task-only，原始五样本/CSV/加载身份完整保存。
H4双band无净益，H8慢于已有最好，不采用；只有正向，不是八项最终验收。
V7 wrapper的最多3seq保护与bands2的实际索引/Ub128源stride均在此次编译对象中。

新GlobalWu完整实现40个独立AIV供给，H4 bands2/H8 bands1、2的实际编译对象及冻结源在本包。
本包仅保存该新路径的编译状态；后续NPU结论应从独立结果读取，不继承V7的精度/速度。
关闭新功能的M-beta对象逐字节仍等V3 SHA 2f0e0184556f28fd30cd05bd98fc03c1ca4e50b68f87aa2fd66ac8c4d649fd8a。
纯CU索引CPU审计6case/18600唯一job通过，仅CPU调度覆盖，没有完整CU并行NPU结论。

归档SHA256：50bb664e434733b1aee12b8fb77594928cea1dcc182ff6f1cb5c84f963844cbc，66863134bytes。
本目录archive.json给出逐文件原始SHA及原路径；完整包另含对象、small/compact实际上下文。
