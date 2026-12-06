# round-40-native-cu-h8-fourth-target

第四个候选重复达标：H8/T131072原三段cu，完整单MIX CuCubeCorr。

| 轮次 | C32中位us | C64完整中位us | 完整倍率 |
|---|---:|---:|---:|
| 正向 |12162.500|22158.640|1.821882|
| 反向第一次/第二次 |12169.600 /12168.540|22146.420|1.819815 /1.819973|

长配置672与原131072候选、matched Cu AV early-ginput对照均fresh原CPU FP64/mixed attention、poison/finite及实际末槽审计通过；候选逐seq的负beta-K/beta-V/Gamma/在线I32严格审计通过。正反原±2秒PID守卫通过，C64真实三task逐call求和再median，warmup2/repeat5，全部原始样本/CSV/身份保留。

初次672使用final-only Native对照导致审计越界（round-38），未跑原长T。V2使用实际3H槽Cu对照，重新运行672和原T131072；工具增加显式布局断言，kernel及原CPU/mixed门槛未改。辅助FP32末态原CPU strict旧失败仍单列。

现在4/8候选达标，四个cu全过；公开route仍G5，四个dense、最终fresh八项/正式适配/ATK未完成，真实goal继续active。真实workspace20880896bytes，无CPU产品、截断或提前结束。

原始包SHA256：`fb6b6feaf5b4ecb4ee4c05aa06c71cc54f7c738fb5cb1ab44bb730ce73db218e`。manifest逐文件原字节hash；完整对象/PT/原profile在原包，本地outputs忽略目录与A3私有目录均保留。统计占位target_accepted=false不改写，实际精度/守卫/最终全八项分别判定。
