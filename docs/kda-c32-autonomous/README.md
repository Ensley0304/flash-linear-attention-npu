# A3 KDA C32 自主优化起点

最新：四个cu候选全部正反重复完整>=1.8，H4短1.841–1.844、长1.891–1.902（round-28），
H8短1.831–1.835（round-37）、长1.8198–1.8219（round-40）。原FP64/mixed、poison/finite、
实际产物/原PID守卫均通过；辅助末态旧strict单列。当前源码三个重编对象逐字节等已测对象（round-39）。
现在4/8，四个dense尚未达标；真实goal继续active，最终fresh八项/路由/正式ATK未完成。

最新：候选层3/8重复达到完整1.8。H4 cu短1.841–1.844、长1.891–1.902（round-28）；
H8 cu短CubeCorr1.831–1.835（round-37），原FP64/mixed/poison/finite、实际beta操作数和原PID守卫均过。
H8 cu前看/提前score/输入batch分别1.61–1.62、1.66–1.67、1.70–1.72，见round-32/33/35；
repeat scan仅0.3–0.7%净益，见round-36。32S0/8Corr dense完整正确但慢，见round-34。
全目标仍active，最终fresh八项/实际路由/正式ATK尚未完成；公开route仍G5，旧最优与回退保留。

最新候选里程碑：H4三段cu短/长两个case在完整单MIX原精度和原PID守卫下，
正反重复分别1.841–1.844×及1.891–1.902×，2/8达到候选层1.8；见
[round-28](evidence/round-28-native-cu-h4-two-targets/README.md)。
H8加权双head短流完整正确但回退；32S0/8Corr新完整流水原精度通过，
短cu正反1.552–1.555×，仅约2.3%净益，见[round-29](evidence/round-29-native-cu-h8-pair-actual/README.md)、
[round-30](evidence/round-30-native-cu-h8-av-roles-actual/README.md)。
公开实际路由仍历史G5；最终fresh八项、正式集成/ATK尚未完成，真实goal继续active。
Global WU distance/opportunistic完整负结果见round-23至26，保留最快实现，不采用更慢路径。

最新：统一驻留 V10 的八项 fresh 原 CPU FP64/mixed attention、poison/finite 全通过，
各项都有 task-only 正向有效采集，完整 C64/C32 为 1.119–1.663×；辅助 FP32 末态旧
strict 单列失败。H4 短 dense 的 V13 生产批处理+V64 为 1.565×，尚未反向/八项验收。
双 head V1/波前 V2/V64 波前 V3 和原始 V 打包均完整实测但无净收益。原始证据见
[round-10](evidence/round-10-pair-vpack/README.md)、
[round-11](evidence/round-11-cu-taskonly/README.md)、
[round-12](evidence/round-12-unified-eight-controls/README.md)。
[可调消费者 V14/V15](NATIVE-DYNAMIC-DESIGN.md) 已完整实测、精度通过但明显回退，不采用。
默认 G5 及正确回退未变，八项各自 1.8× 的真实 goal 仍 active。
后续[W/U+Gamma](NATIVE-WU-GAMMA-DESIGN.md)、提前投影及[M-beta](NATIVE-WU-MBETA-DESIGN.md)
均已完成H4短原精度与完整Task实测，倍率1.139/1.172/1.185，仍慢于当前最好，未采用。
[round-15](evidence/round-15-wu-complete-controls/README.md)和
[round-16](evidence/round-16-wu-mbeta/README.md)保留实际产品/compact/原始计时。
有效退休[诊断V4](evidence/round-17-wu-retirement-trace/README.md)已经取得；两次foreign捕获拒绝归因。
[V5/V6完整实测](evidence/round-18-wu-prune-cube-y/README.md)：删重复查询无净益，
[Cube/L1 Y](NATIVE-WU-CUBE-Y-DESIGN.md)完整H4短原精度过，1777.340us、1.342309×，
相对WU改善约12.6%但仍慢于V13，未采用。双band/H8正验证。
[全部40 AIV供给](GLOBAL-WU-DESIGN.md)完整H4/H8原精度通过，但三个配置均回退，见
[round-21](evidence/round-21-global-wu-complete-actual/README.md)。完整score前看V3已过原精度，
H8 bands2从约6441降至3225us，仍慢于C64；更大安全距离和其他核数配比继续实测。
H4三段cu双流调度仅完成纯索引CPU覆盖，未把局部夹具当完整方案结论。

本窗口迭代状态见 [ITERATIONS.md](ITERATIONS.md)，分段精确修复设计见
[EXACT-REPAIR-DESIGN.md](EXACT-REPAIR-DESIGN.md)。目标仍为八项各自完整1.8×，未完成。
原始任务CSV、精度JSON、PID归属和构建清单在
[`evidence/round-01/manifest.json`](evidence/round-01/manifest.json)与
[`evidence/round-02/manifest.json`](evidence/round-02/manifest.json)。第二轮真实W/U数值链已
通过H8短dense原CPU/mixed，但FULL慢于P12，未采用。独立S0候选仅一项约2.2%改善，
尚未切换选择表。完整双摘要NPU原型已通过H4短/长原精度，独立预取变体仅一项3.5%收益、
完整倍率1.19，未采用。见[CP-ACTUAL-DESIGN.md](CP-ACTUAL-DESIGN.md)与round-03。
状态仿射矩阵方案已有完整在线NPU三阶段前向，H4短原精度通过；性能采集因foreign拒绝，
尚未采用。低秩V6已通过H4短原精度；有效完整C64/C32=0.666，仍慢，不采用。
见[STATE-MAP-DESIGN.md](STATE-MAP-DESIGN.md)与round-05。
完整四槽rank流水也已实测：两短dense原精度通过，但H4列分片/H8单band倍率0.853/0.931，
均慢，未采用。见[STATE-MAP-POOL-PLAN.md](STATE-MAP-POOL-PLAN.md)末节及round-06。
更早 F 状态方案只有组件；随后原 Y/Gamma 驻留 FULL 和统一 cu 路线均已实现，
最新状态以上段及 [RESUME.md](RESUME.md) 为准。

本分支从历史准确快路径 `f04af582e3dbf3c8b7f70ff913a67990cf4817f2` 建立。默认数学和选择表保持原基线；新增候选均默认关闭或独立私有entry。历史完整倍率约1.06–1.32×，不是本次重新测量的数字，也不是默认公开路由自动选中的统一配置。

- [完整新窗口提示词](PROMPT.md)：可直接复制，允许自主设计/自审/实测/迭代，不经过主协调逐项批准。
- [A2/A3服务器完整交接](SERVERS.md)：账号、地址、历史环境和容器约束；旧`a2-server`/`gdn-group`/`192.168.9.221`停用。
- [八项入口和编译配置](cases.json)：7个唯一FULL实例、8个目标case。
- [历史准确对象选择](historical-g5-selection.json)：包含原装载对象SHA；新重编不假定同SHA。
- [同口径历史八项账](historical-matched-eight.json)：有原五样本和C64逐调用完整求和。
- [已有正/负结果](HISTORY.md)：避免从头重复试验，不禁止有新机制时重新评估。
- [参考快照与SHA](reference-manifest.json)：PR833工作流/ATK文档、PR1493完整9个变化文件，均固定commit。

## 开始

在已source正确CANN、安装torch/torch_npu及原ATK依赖的A3私有环境：

```bash
python scripts/kda_c32_autonomous/build_selected.py --output /data/<private>/selected-build --jobs 4
ASCEND_RT_VISIBLE_DEVICES=<idle-phy-id> python scripts/kda_c32_autonomous/validate.py \
  --build /data/<private>/selected-build --case h4-t16384-dense --output /data/<private>/check-one
# 全八项 fresh CPU FP64 + 原mixed：
ASCEND_RT_VISIBLE_DEVICES=<idle-phy-id> python scripts/kda_c32_autonomous/validate.py \
  --build /data/<private>/selected-build --case all --output /data/<private>/check-eight
```

精度脚本使用实际私有FULL（原始输入→在线Prepare/H/O），显式14参hardware-sync-base，默认带原mixed pass/fail，失败退出非零。正确性阶段检查末态和poison稳定性；正式计时关闭可选末态导出。辅助FP32末态strict mixed旧失败单列，不当作原attention八项失败或伪报全接口通过。

`--skip-fp64`只用于采时，`wall_us`不是msprof Task Duration。单case`--c64`采完整C64三任务后，用`summarize_msprof.py`逐调用求和；设备归属、加载的C64库/OPP、精度及反向A/B/A仍须另核。详见PROMPT。

## 初始交接提交a8e6783的校验范围（后续实测见ITERATIONS）

本交付没有新优化kernel/新性能宣称。原G5已有NPU证据沿历史回执；新增快捷工具在交付时做Python编译/帮助/manifest与原tiling和宏对照、原始CSV统计的正负夹具验证，**没有在此次分支发布中重跑八项NPU**。新窗口应先重建并复现一个代表基线，再做候选。这个区别也记录在`delivery-checks.json`。

这是一条fork开发分支，不是上游合入或公开默认路由切换。现有A5同组与PR1493开发工作树完全独立。

## 私有 State-map 完整前向

`build_state_map.py --output <build> [--matrix-add | --rank-update]`构建实际完整14参MIX对象。
`validate_state_map.py --build <build> --baseline-build <selected-build> --output <check>
--card <n> --chip <n>`加载对象，使用原始输入和原CPU FP64/mixed，检查poison/finite及可选末态。
须显式设置`ASCEND_RT_VISIBLE_DEVICES=2*card+chip`；当前原型仅dense H4/H8，未支持范围仍G5。
`--diagnostic-tokens`为额外边界，不计入八项；`--skip-fp64`不算精度通过。
`--dump-context`只在非计时路径导出实际在线因子/产品，供`audit_state_map_context.py`检查dot界。

`profile_state_map.py`接收相同build及新建`--profile-dir`；可加`--reference-map-build`同context
A/B/A对比另一完整map对象，同时采完整C64三task逐调用和。trace对象明确拒绝作性能候选。
工具保留±2秒PID guard；foreign进入窗口则整个采集失败，不回溯挑选样本。现有round-05
profile即此类作废记录，不能作为新加速比。三个变体均未接入默认公开路由。


最新Native完整原Y/Gamma/L1候选见`native-candidate-selection.json`：H4/H8短dense
fresh原CPU/mixed通过；H8 V4正反向1.518..1.531×完成单项1.5阶段检查，V6 packed Gamma
单方向1.655374×、guard过且严格V4字节通过。V7 strided V无净收益；V8 merged-ready
精度过但首轮Task因foreign PID拒绝。原始对象/源码/上下文/CSV完整包及SHA见round-08/09。
29个当前可达源码/构建器的git index与V8 LF重编receipt逐SHA相同；LF规范化前后
完整.o逐字节相同（SHA6907abf9...），未把一次新NPU运行伪报成已跑。
八项最终1.8、long/varlen和正式ATK均未完成，实际生产路由继续准确G5。
下一结构见`NATIVE-PAIR-DESIGN.md`，两head交错完整流水尚未实现，不能据此报收益。
