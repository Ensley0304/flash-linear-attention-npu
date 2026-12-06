# H4三段cu的两流完整递推

现有Native V10的H4 cu完整倍率约1.12，四个head消费核串行走三段；这是已完成八项实测中的弱项。
此候选保持全部原Native数学、舍入和每段真实零初态，用12个生产MIX和8个消费MIX。
每head一条流只走最长seq2，另一条流顺序走seq0和seq1。两流从开始就获得在线原始因子，
不能等短段结束才供给长段。原score0/1和生产批处理可分别编译，公开G5默认不改。

## 真job与槽

N为总chunk数，A=cu1/32，B=cu2/32，要求0<A<B<=N/2。共享CuSchedule实际头文件：
f<8B时stream=f%8、step=f/8，stream0..3对应chunk=B+step，stream4..7对应chunk=step；
之后压紧四条长流尾部chunk=2B+(f-8B)/4。所有4N真实job恰好一次，无填充。
该头文件CPU已覆盖6case/18600job、encode逆映射、每task递增与八条消费范围无交叠。

12个seq/head逻辑task分别有四槽与metadata，slot=段内local%4，epoch=local/4+1。
Ready/Free/Gamma也必须按12task独立，不能只按8个消费核分配，否则seq0和seq1的同号代际会串读。
消费者scratch独立8份，生产head/task字节=4*181KiB，consumer scratch=180KiB，
flags=12*3648、Gamma epochs=12*512、identity32KiB；真实workspace全部计入FULL。
消费head/输出地址用全局chunk，槽地址用task/local，生产owner=Encode(chunk,head,B)/12%2。

## 真实递推及排空

前四消费流读全局[B,N)，后四读[0,B)，短流在A边界按原生命周期生成/重载零态。
消费本地step=chunk-firstChunk，用于H ping/pong与本组D/Y hardware flags；不能用全局chunk的奇偶
替代独立流从0开始的token。seq/head最终辅助导出写原三段地址，原模型export=false不改。
生产端仍原owner/peer局部score计数，先发当前peer token再等未来Free；用新f顺序，不跳job。
Free仍在真实最后一次record MTE2及AIV reader join之后发布，所有20MIX常驻、一次FULL launch。

## 验收

先真实cu=[0,32,96,224]的全部三段原CPU FP64/mixed、poison/finite、严格同数学Native参考，
再模型h4-t16384-cu3，然后原Task-only同context配对完整C64。审计每段各自末四槽实际Gamma。
随后长cu及反向、最终八项/正式集成；没有NPU证据前不报收益，不把CPU索引当FULL通过。
私有入口只支持H4、3段、零初态、128维、chunk整齐；其余继续原正确回退。

## 实际结果

H4三段cu双流完整单MIX，短/长两个原模型分别重复达到1.8×，仅为候选层的2/8。

| 原case | C32中位us | C64完整中位us | 完整倍率 |
|---|---:|---:|---:|
| H4/T16384 cu，正向 |1097.120|2023.020|1.843937|
| 同case，反向第一次/第二次 |1098.002 /1098.022|2021.700|1.841253 /1.841220|
| H4/T131072 cu，正向 |8890.840|16815.720|1.891353|
| 同case，反向第一次/第二次 |8867.580 /8866.040|16860.960|1.901416 /1.901746|

四次原±2秒PID守卫均通过；每对同chip/context/input，短正反轮次各自使用不同物理chip，未拼跨卡倍率。原CPU FP64/mixed attention、poison/finite、strict同数学Native输出及辅助态全部通过，含224奇数cu、672回绕、完整短/长及长配置672。实际每seq末四槽Gamma审计通过。辅助FP32末态对CPU的旧strict失败仍单列。

真实workspace10453760bytes，12producer/8consumer、12独立seq/head四槽、原128维L1递推，全部T输出，无CPU预计算。`native-cu-h4-first-two-targets.json`逐项断言并保留全部样本；current-index-v2对象逐字节等实际短测对象。公开路由仍G5，最终fresh八项/正式ATK/集成未完成。
