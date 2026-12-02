# H4 定长独立 S3 projector group 候选

前一[单producer兼S3](pc-producer-s3-design-2026-12-03.md)八项FP64/单launch通过，但H4两个定长慢约22%。根因候选是把producer原有S1(j+1)放在等待state(j−1)+S3(j)之后。本轮仅改变H4单段T16K/T128K的常驻角色：每head producer P、consumer C、projector R 三个 MIX group，共12 AIC+24 AIV，低于A2/A3的20 AIC+40 AIV；其余六项仍走原1P:1C。P完整保留S0/S1/S2跨chunk排程，不再等待state。R的AIC等P因子和C双lane state epoch，运行原S3 Kplus@state并将FP32 D Fixpipe到GM；R双AIV只参与启动SyncAll，其余无数据工作。C的AIC独立运行S8a且E驻L0C，C双AIV等R的D epoch后保持原S4/S7数学与BF16舍入。

按head的group=3h+role，其中role0=P、role1=C、role2=R；相应AIV索引为6h+[0,1]/[2,3]/[4,5]。P↔C的现有peer仍相差2，P factor epoch写两P lane地址，C FREE回P；R等owner factor epoch。R的D epoch单写者为R AIC，C两lane只读；C每lanestate epoch单写者为对应C AIV，R AIC等两半。所有新epoch独立128B对齐，单launch初始化完后经已有SyncAll才消费；R完成S3的GM→L1读和D Fixpipe后发D，C两lane在S7 state MTE3完成后发state。chunk0初态两lane写回完成后先发epoch1。D(j)→S4(j)→FREE(j−1)保证R新增的state(j−1)最后读在该FREE之前完成；P在FREE后仅覆写record的factor/Score/M-A/metadata，state字段由C在后代顺序写。四个180KiB record、UB180KiB/AIV、L1200KiB、L0A8KiB/L0B32KiB/L0C128KiB/group不变；新增state与D epoch约(2*12+4)*128B。R使用自己group的L1 Kplus/State、L0A/B和Short0 L0C，不占C的E bank。

无环：P S1(j)→本组S2(j)，C S5(j)可取得M/A；C S7(j−1)依赖P前一score及C前一Delta，R等它完成后才S3(j)，C S4(j)等R D(j)；P不会等C/R的state或D，所以始终可推进S1(j+1)。R仅有S3序列，无法跑到C前面超过state链。主要代价是每chunk额外读32KiB state、R的空闲AIV占位及两组跨GM epoch；不能单凭并行图断言快。必须先H4T16/T128直接精度，再八项checkpoint与完整同机C64/原P/C/候选msprof；不够1.8或回退则撤销实验路由。

## A2 初步验证（2026-12-03）

Ascend910B3/CANN 9.2.0，独立 wheel SHA256 `d6783ba89ed23d3a01165a1b64ff4c285d89224787a2cb197ed409bf5138e8f1`，私有 DEV 路由。wheel 内嵌的两份 fused `.o` SHA256 分别为 `8294c2d83b9c3e5bb3328aea1843f3c11b53c3d4b4cfc5985e75ecd24ed876a4`、`2ee5d17bd049490ce3c5612cddc5d36b6a8e01b8b616f2c18ab7c097e291222d`，Host 库含 `KDA_A3_C32_PC_PROJECTOR_S3`。四形状定长/三段变长八项与先前直接 FP64 已验的固定 checkpoint 逐位相等，均无非有限值；新路由仅对 H4 定长两项启用。两项直接 CPU FP64 的 normalized RMSE 分别为 H4/T16K `0.004135899394601081`、H4/T128K `0.004228325410805373`，均无非有限值。原始日志在远端私有目录 `projector-s3-checkpoint-all8.log`、`projector-s3-h4t16-fp64.log`、`projector-s3-h4t128-fp64.log`。完整耗时见下节。

## 完整调用性能验收

同一台 A2 Ascend910B3 的物理 card 2、相同 wheel/OPP/输入，msprof `Task Duration(us)`，每路预热 1 次、采样 2 次，表为采样中位数。每次 profiler 前后检查占用，64 次边界均空闲。候选和原 P/C、默认 C32 均为单融合 kernel/单 launch；原 C64 为 Prepare+FwdH+Finalize 三次 launch。H4 定长候选 Block Num 12；其余定长 H8 为 16、三段变长 H4/H8 为 16/20。CSV 与各次样本保留在远端 `msprof-projector-s3-card2-fourroute/`；本地汇总为 `C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/projector-s3-card2-fourroute-summary.json`，占用日志同目录 `projector-s3-card2-fourroute-occupancy.jsonl`。

| 路径 | C64 us | 默认C32 us | 原P/C us | 新projector us | 新/原P/C | C64/新 |
|---|---:|---:|---:|---:|---:|---:|
| H4 T16K 定长 | 2246.67 | 3611.51 | 2774.39 | 3164.55 | 1.1406 | 0.7099 |
| H4 T128K 定长 | 18976.41 | 30202.56 | 22290.00 | 25982.45 | 1.1657 | 0.7304 |
| H8 T16K 定长 | 2871.73 | 3761.63 | 2820.40 | 2862.73 | 1.0150 | 1.0031 |
| H8 T128K 定长 | 23203.66 | 30253.31 | 22573.93 | 22670.95 | 1.0043 | 1.0235 |
| H4 T16K 三段 | 1904.99 | 2274.30 | 1771.33 | 1756.89 | 0.9918 | 1.0843 |
| H4 T128K 三段 | 16148.24 | 18810.69 | 13915.05 | 13924.24 | 1.0007 | 1.1597 |
| H8 T16K 三段 | 2730.23 | 2788.53 | 2509.99 | 2505.72 | 0.9983 | 1.0896 |
| H8 T128K 三段 | 21727.71 | 22495.51 | 20180.52 | 20195.99 | 1.0008 | 1.0758 |

结论：新 projector 在仅有的两项启用 case 分别回退 14.1%/16.6%；其余六项和原 P/C 路由相同，测得差异视作采样波动。八项均不满足 C64/C32≥1.8。第三 group 的跨 GM state/D epoch、额外 32 KiB state 读取和 C 等待没有被 S3 与 S8a 并行抵消；这是基于整体耗时的推断，未分离每个因素的耗时。保留此提交为可追溯失败实验，生产路径下一提交回退到原 P/C。
