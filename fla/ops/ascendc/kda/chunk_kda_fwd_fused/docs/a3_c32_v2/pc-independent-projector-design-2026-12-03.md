# H4 定长独立 S3 projector group 候选

前一[单producer兼S3](pc-producer-s3-design-2026-12-03.md)八项FP64/单launch通过，但H4两个定长慢约22%。根因候选是把producer原有S1(j+1)放在等待state(j−1)+S3(j)之后。本轮仅改变H4单段T16K/T128K的常驻角色：每head producer P、consumer C、projector R 三个 MIX group，共12 AIC+24 AIV，低于A2/A3的20 AIC+40 AIV；其余六项仍走原1P:1C。P完整保留S0/S1/S2跨chunk排程，不再等待state。R的AIC等P因子和C双lane state epoch，运行原S3 Kplus@state并将FP32 D Fixpipe到GM；R双AIV只参与启动SyncAll，其余无数据工作。C的AIC独立运行S8a且E驻L0C，C双AIV等R的D epoch后保持原S4/S7数学与BF16舍入。

按head的group=3h+role，其中role0=P、role1=C、role2=R；相应AIV索引为6h+[0,1]/[2,3]/[4,5]。P↔C的现有peer仍相差2，P factor epoch写两P lane地址，C FREE回P；R等owner factor epoch。R的D epoch单写者为R AIC，C两lane只读；C每lanestate epoch单写者为对应C AIV，R AIC等两半。所有新epoch独立128B对齐，单launch初始化完后经已有SyncAll才消费；R完成S3的GM→L1读和D Fixpipe后发D，C两lane在S7 state MTE3完成后发state。chunk0初态两lane写回完成后先发epoch1。D(j)→S4(j)→FREE(j−1)保证R新增的state(j−1)最后读在该FREE之前完成；P在FREE后仅覆写record的factor/Score/M-A/metadata，state字段由C在后代顺序写。四个180KiB record、UB180KiB/AIV、L1200KiB、L0A8KiB/L0B32KiB/L0C128KiB/group不变；新增state与D epoch约(2*12+4)*128B。R使用自己group的L1 Kplus/State、L0A/B和Short0 L0C，不占C的E bank。

无环：P S1(j)→本组S2(j)，C S5(j)可取得M/A；C S7(j−1)依赖P前一score及C前一Delta，R等它完成后才S3(j)，C S4(j)等R D(j)；P不会等C/R的state或D，所以始终可推进S1(j+1)。R仅有S3序列，无法跑到C前面超过state链。主要代价是每chunk额外读32KiB state、R的空闲AIV占位及两组跨GM epoch；不能单凭并行图断言快。必须先H4T16/T128直接精度，再八项checkpoint与完整同机C64/原P/C/候选msprof；不够1.8或回退则撤销实验路由。

## A2 初步验证（2026-12-03）

Ascend910B3/CANN 9.2.0，独立 wheel SHA256 `d6783ba89ed23d3a01165a1b64ff4c285d89224787a2cb197ed409bf5138e8f1`，私有 DEV 路由。wheel 内嵌的两份 fused `.o` SHA256 分别为 `8294c2d83b9c3e5bb3328aea1843f3c11b53c3d4b4cfc5985e75ecd24ed876a4`、`2ee5d17bd049490ce3c5612cddc5d36b6a8e01b8b616f2c18ab7c097e291222d`，Host 库含 `KDA_A3_C32_PC_PROJECTOR_S3`。四形状定长/三段变长八项与先前直接 FP64 已验的固定 checkpoint 逐位相等，均无非有限值；新路由仅对 H4 定长两项启用。两项直接 CPU FP64 的 normalized RMSE 分别为 H4/T16K `0.004135899394601081`、H4/T128K `0.004228325410805373`，均无非有限值。原始日志在远端私有目录 `projector-s3-checkpoint-all8.log`、`projector-s3-h4t16-fp64.log`、`projector-s3-h4t128-fp64.log`。完整耗时仍待本轮 msprof 结果，不以编译或精度推断性能。
