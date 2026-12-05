# 当前恢复点

真实goal仍active，八项1.8×未达到。继续自主执行，不等主窗口或用户逐项批准。
当前最好仍原cases.json选择；S2pack无收益、repair V1回退，都只作opt-in参考。
本地origin指向上游，推送必须显式使用ensley-fork。首次checkpoint误用origin后，
连续读回未发现对应上游分支；不要再向origin推送，也不要擅自删除任何远端分支。

本地工作树即当前任务分支；A3独立目录`/data/codex-kda-c32-autonomous-a3-20261205`，
source为归档后git index核对的任务树；venv引用只读旧output-lag包。
`source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh`后用该目录venv/bin/python。
运行前重新核hostname/whoami/pwd、芯片和PID，所有卡号都非预占。

基线7配置已构建在baseline-build，完整receipt存在evidence。
首轮选过physical12=card6/chip0，当前须重查。/data文件系统100%，msprof落独立
`/tmp/codex-kda-c32-autonomous-a3-20261205`，成功后立刻把rawCSV/PID/JSON收回本地。
msprof退出0也可能无数据，必须检查实际CSV。不要清理他人文件。

所有结果与失败原因读ITERATIONS；原始摘要/CSV/PID/对象SHA在evidence/round-01。
二进制和原始完整profiler包在本地outputs/kda-c32-autonomous（gitignored）。
最新数学正线索为W/U CPU实因子模拟，通过原FP64/mixed，但没有新的NPU W/U实现。
下一步隔离U、W和非零态投影，再完整在线单launch，不能跳过NPU精度、正式性能或最终ATK。

可复用context：A3`/tmp/codex-kda-c32-autonomous-a3-20261205/real-context-short.pt`，
本地`outputs/kda-c32-autonomous/real-context-short.pt`。只允许诊断，不是最终性能输入。
`analyze_wu.py --context ... --output ...`纯CPU复算；输入/参考/mixed规则不变。

已关闭不采用的计量路径不重跑：S2 batch降低向量/标量占比但FULL零收益；
repair的精确匹配在head0长例触发完整串行修复，26.9ms比15.4ms基线慢。
新机制若重开这些候选，必须解释如何消除已定位成本。
