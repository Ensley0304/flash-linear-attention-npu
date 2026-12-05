# 当前恢复点

真实goal仍active，八项1.8×未达到。继续自主执行，不等主窗口或用户逐项批准。
当前最好仍原cases.json选择；S2pack无收益、repair V1回退、W/U V3/V4/V5慢于P12，
都只作opt-in参考。S0单项约2.2%改善，未做其他七项/反向，不切换路由。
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
W/U probe已完成zero/random/basis各640job，真正在线P12 FULL V3/V4/V5/V6已实现，
七边界含非零态和H8短dense原CPU/mixed均通过。V3→V4→V5/V6相应精确改动逐uint8通过。
V4=2931µs、V5=2992µs，比原P12约2463/2509µs慢，不采用。
V6只改32行beta搬运，精度已过；性能被foreign EP16拒绝，尚无有效速度。
代码与设计见WU-REVISIT-DESIGN；round-02存摘要/CSV/guard/对象SHA，
完整source snapshots/对象在本地outputs/round-wu-v3、round-wu-v4-v5、round-wu-v6归档。

当前高收益方向转向PR1493完整双摘要。analyze_cp.py真实因子CPU模拟：H4短、长六段
replay对顺序CPU逐bit一致，原FP64/mixed通过；额外g-=8弱gate也原mixed通过，
但seed约0.0062/replay约0.00594NRMSE，明确非精确仿射。此处还没有NPU CP实现或速度。
完整下一实现契约已登记CP-ACTUAL-DESIGN.md，先原型denseH4/S6真实20MIX，
再根据完整采时优化和扩到H8/varlen；不能把CPU、组件或shape静默路由当达标。

可复用context：A3`/tmp/codex-kda-c32-autonomous-a3-20261205/real-context-short.pt`，
本地`outputs/kda-c32-autonomous/real-context-short.pt`。只允许诊断，不是最终性能输入。
`analyze_wu.py --context ... --output ...`纯CPU复算；输入/参考/mixed规则不变。
新增A3同目录real-context-long.pt与real-context-weak.pt均由本窗口在线Prepare导出，
长例用repair-long-v1（不是只含短key的repair-v1），额外weak上下文明确model_case=false。
这些/tmp文件在服务器重启后会消失；已经发生过一次外部重启，未由本窗口操作。

卡12上出现其他窗口同类测量，改用实时空闲physical14=card7/chip0，仍非预占。
EP16会反复占用全部16片。validate.py和validate_repair.py支持导入后有界空卡等待，
不打开NPU context等待；profile_one保留全部观测、真实完整测量窗和±2s guard。
任何落入窗口的foreign都拒绝；perf-wu-async-v4、wu-async-profile-r2、wu-v6-chip14-r1均作废。
这三次不能回溯挑样本接受。当前没有需要恢复的NPU后台worker。

已关闭不采用的计量路径不重跑：S2 batch降低向量/标量占比但FULL零收益；
repair的精确匹配在head0长例触发完整串行修复，26.9ms比15.4ms基线慢。
新机制若重开这些候选，必须解释如何消除已定位成本。
