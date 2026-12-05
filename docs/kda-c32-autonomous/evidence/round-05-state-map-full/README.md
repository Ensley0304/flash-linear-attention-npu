# State-map 完整前向阶段证据

目标仍active，八项1.8×未达。默认G5路由不变，所有新增对象为私有opt-in。

- `state-map-full-v1`：首个完整在线三阶段源快照/对象，单chunk挂起；failure只记录终止已核ownPID。
- `state-map-full-v2`：M_MTE1预算修复后对象；32/672 token和H4/T16384模型原CPU/mixed通过。
- `state-map-full-phase-short-v2`：trace对象诊断周期；不可当Task性能。
- `state-map-madd-v3`：Bbf16/I×B+F×H完整对象；边界及H4短模型原CPU/mixed通过，产品审计通过。
- `state-map-paired-short-v3`、`profile-state-map-paired-short-v3`：foreign进入±2秒计量窗，整次作废。
  raw CSV仍保留，不能据此报速度；没有task-summary是脚本主动拒绝后的预期。
- `rank-r-bf16-*.json`：真实NPU因子的CPU数学复算，只有CPU可行性，不是NPU/性能结果。
- `state-map-rank-chunk21-diag-v4`、`state-map-rank-chunk21-v5`：连续chunk poison失败，单chunk过，产品dot界过。
- `state-map-rank-v6`：增加FIX_MTE2后完整H4短原精度通过；`rank-v6-archive.json`记录源码匹配。
- `state-map-rank-paired-short-v6`：V3/V6/V3同context Task=4137.34/3617.02/4134.40µs，guard通过。
  C64完整=2408.94µs，倍率0.666001，较慢，不采用；只单项/单方向，target_accepted仍false。
- `*phase*`均仅trace诊断，skip-fp64精度字段为null，不作Task或新精度证据。

`archive.json`逐项给出归档内路径、扁平化后的本地文件名和原始bytes SHA256。
Windows长路径限制导致CSV只保留一层目录；数据本身未改写。
完整source/object/raw profile包保存于本地ignored outputs目录，SHA256：
`3b8e9f2b5f3987e3c189a3fd60da49b032d154a002fe41a56c2a884be736d4f2`。

旧数值报告内validator/source SHA描述当时实际脚本，不能假称等于后来增加rank/ref功能的当前脚本。
构建包保留实际编译entry和所有arch22 header快照，报告记录实际装载对象SHA。
辅助strict FP32末态mixed失败仍单列；原八项模型的output_final_state=false。

V4/V5失败张量和源码在ignored完整包中，SHA256分别为
`2a5685428218dffde0bc842e441f75be474016b2bdeaf76911a8b47c94a32fbe`、
`6e791ef82754a12c9f641454576842391d145e2e4fe352f8c497f0d72c7e5705`。
V6源码/对象/产品上下文/原始profile完整包SHA256为
`b081ab25fff32012c1db85d27a7c90accd5d29139a0d0a92cc5af55a47c9e3e9`。
旧validator-516d1ca5.py为逆变换后校验SHA与实际NPU报告完全相同的版本；性能使用新版本，
只是额外要求导入后连续观测2.1秒空闲，原PID窗口规则和数值规则没有放宽。
