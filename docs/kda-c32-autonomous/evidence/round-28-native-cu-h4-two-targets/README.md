# round-28-native-cu-h4-two-targets

H4三段cu双流完整单MIX，短/长两个原模型分别重复达到1.8×，仅为候选层的2/8。

| 原case | C32中位us | C64完整中位us | 完整倍率 |
|---|---:|---:|---:|
| H4/T16384 cu，正向 |1097.120|2023.020|1.843937|
| 同case，反向第一次/第二次 |1098.002 /1098.022|2021.700|1.841253 /1.841220|
| H4/T131072 cu，正向 |8890.840|16815.720|1.891353|
| 同case，反向第一次/第二次 |8867.580 /8866.040|16860.960|1.901416 /1.901746|

四次原±2秒PID守卫均通过；每对同chip/context/input，短正反轮次各自使用不同物理chip，未拼跨卡倍率。原CPU FP64/mixed attention、poison/finite、strict同数学Native输出及辅助态全部通过，含224奇数cu、672回绕、完整短/长及长配置672。实际每seq末四槽Gamma审计通过。辅助FP32末态对CPU的旧strict失败仍单列。

真实workspace10453760bytes，12producer/8consumer、12独立seq/head四槽、原128维L1递推，全部T输出，无CPU预计算。`native-cu-h4-first-two-targets.json`逐项断言并保留全部样本；current-index-v2对象逐字节等实际短测对象。公开路由仍G5，最终fresh八项/正式ATK/集成未完成。

原始包SHA256：`ed5a2d17820431f9a77baa7a94e61b91258f8113c5def8473fd80de8b3dbb631`。`archive.json`逐文件记录原包路径与原始字节SHA；构建对象、PT上下文及原始全目录保留在本地忽略目录的对应tar.gz，JSON/CSV/工具快照入Git。统计脚本的target_accepted=false保留原样，不能自动当精度、独占或最终八项验收。
