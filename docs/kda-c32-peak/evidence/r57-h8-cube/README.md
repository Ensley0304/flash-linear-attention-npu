# Round57：H8 dense完整双V64/40-S0候选

该阶段首次完成独立H8 dense的4 score AIC +16 state AIC +40 S0 AIV，在线FULL、八共享槽及每band独立最后读者FREE。原14参硬件同步入口，无预制因子。完整设计见../../H8-CUBE-DESIGN.md。目标模型正式export=false；导出仅辅助定位，FP32末态原strict仍失败。

候选对象0d1653a6a61a122a327070e78e56dcda7b81654c8f0e36e191fe861a2900658e。八槽原因子H8 B1控制7f8ded9bde2d6c8d6e03501abce7ffc358f7cfdb94b9faf2db260e1d0116b20a，在32/672/16384/131072均原mixed通过且attention/state与cd71逐位相等；实际同输入Kplus用于-betaK审计。

新CubeCorr四尺寸原CPU FP64/mixed、poison/finite通过。32的实际8个、后续每尺寸64个最终槽Gamma/-betaK/BV/I32审计均过。672及模型输出存在新舍入差异，未要求与旧算法位等。CPU实际映射/epoch地址/随机调度84试验通过，不代替硬件同步证明。

| 模型 | 候选三组median μs | 同场cd71 median μs | cd71/C32 | C64完整/C32 |
| --- | --- | --- | --- | --- |
| H8/T16384 dense |1370.563 /1380.742 /1378.302|1649.695 /1650.115 /1644.495|1.1910–1.2040|2.2150–2.2255|
| H8/T131072 dense |10618.978 /10630.897 /10633.876|13199.060 /13200.239 /13219.438|1.2430–1.2435|2.2479–2.2526|

全部为原warm2/repeat5、trace-off、同chip/context/input正反完整Task；C64连续P/H/F逐call先sum后median。原±2秒PID守卫均通过，实际C64 package/env及29个mapped library SHA逐项等round53。该阶段只验H8两项，后续round58才是新组合fresh八项。

本目录来自625490byte元数据包，SHA256 4a9d15fd372878e02d5816251d789ecf5b69f07e79fe9e13caf3956ce2a379d7。source/profiler长路径压短但字节不改，原路径/本地路径/SHA见metadata-path-map.json。冻结.o及实际PT容器仍保存在A3任务目录/data/codex-kda-c32-peak-a3-20261206；contexts/h8-cube-b2-full-{chunk1,wrap,short,long}-v1.pt和各-compact.pt含实际输出/workspace，原因子对照为contexts/h8-slots8-reference-{chunk1,wrap,short,long}-v1.pt。audit.json保留完整原context SHA；此元数据包未假装含大张量或二进制。
