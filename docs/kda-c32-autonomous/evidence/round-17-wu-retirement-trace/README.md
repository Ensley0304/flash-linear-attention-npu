# WU真实退休诊断V4

三个完整H4短dense捕获均通过原FP64/mixed、poison/finite及strict V3输出/末态。
首轮/R2的实际poison快照窗口±2秒发现foreign，明确拒绝它们的计数器归因。
R3连续观察15秒空闲后采集，原±2秒guard不变，diagnostic-guard=true。

有效R3本核中位数：生产Cube100304 cycles、AIV100128；消费Cube100799.5、AIV100797.5。
生产Cube局部WU input wait23.48%、WU产品6.27%、score6.15%，生产AIV等Free67.43%；
消费ProductsReady30.46%、Gamma4.50%、重复Solve5.29%、Y退休37.18%。
仅为插桩后的本核局部elapsed，不能跨核相加、扣成Task速度或充当完整前向加速。

据此优先测试完整消费Y往返。V5删除重复查询没有可测净益，见round-18；不能将9.79%等待
直接当9.79%潜在加速。关闭诊断新编对象与V3同SHA，原构建回执/冻结源码同时保留。

完整归档SHA256：35793dff59a2d19ad004d411e0ad991eeae0d771b24606910e2e513287cfe183。
archive.json给出逐文件原始字节SHA与归档路径。此轮不报Task加速比、不改变公开路由。
