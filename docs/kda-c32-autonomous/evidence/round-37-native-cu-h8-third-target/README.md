# round-37-native-cu-h8-third-target

H8/T16384原三段cu的第三个重复达标候选。完整40S0 AIV、4score/16state AIC，Cube内生成Corr，没有D/Corr往返。全部原始在线输入、全history和全部真实seq/head/T输出，单次MIX。

| 计量轮次 | C32中位us | 完整C64中位us | C64/C32 |
|---|---:|---:|---:|
| 正向 |1521.380|2785.040|1.830601|
| 反向第一次/第二次 |1521.380 /1523.960|2791.500|1.834847 /1.831741|

原始双秒PID守卫正反通过。224奇数cu、672回绕、原16384均fresh原CPU FP64/mixed attention、poison/finite过；实际每seq末四槽Gamma、负beta-K（对照同输入实际旧K因子）、beta-V和在线单位阵全部严格审计通过。新beta舍入不要求与旧Native输出逐位同，辅助FP32末态CPU旧strict仍单列。workspace20880896bytes，原模型export=false无末态barrier。

`native-cu-cube-corr-h8-third-target-v1.json`断言上述精度/实际产物/守卫/重复>=1.8。仅候选层3/8达标，公开route仍G5，最终fresh八项/集成/正式ATK未完成。实际工具已在archive前冻结，原源码和对象在对应build/sources；后续generalized auditor/validator不能冒充本轮原始文件SHA。

原始包SHA256：`2499981da9043bb7c99708dd9397c307266e08e42ef0782b82a087cb640ec6d8`。完整对象/PT/原profiling保留在本地忽略包及A3私有目录；manifest记录入Git原始字节与包内路径。task-summary统计占位target_accepted=false保留，精度/守卫/最终验收分开认定。
