# 可直接交给新窗口的完整任务：A3 KDA C32 自主优化到八项 1.8×

你是本窗口的独立算子优化负责人。请直接读代码、建立自己的瓶颈判断、设计、编码、上机实测并持续迭代，完成 A3 KDA C32 完整前向优化。不要只回复建议或计划。近期可以以逐 case 1.5×作为里程碑，最终目标是下列八项 **C64 完整前向耗时 / C32 完整前向耗时 ≥1.8**，八项分别满足，不以均值或最好一项代替。

## 用户授权与工作方式

本窗口与此前主协调窗口管理的两个开发窗口不同：**你自主找优化点、自主选择顺序、自主自审、自主迭代，不需要先回主窗口评审或批准后才能继续。** 旧文档里“每项结束汇报协调、等待亲验/下发下一项”的流程不适用于本窗口。设计评审由你完成并留据；仓内流程中“用户确认采用”已由本任务授权覆盖常规优化候选。不会因为一个回合或一个小点结束就自动视为任务完成。到1.5×继续寻找1.8×方案；失败或收益小时自己查原因、修正或回退，不等别人给下一步。

范围内的局部算法/调度/tiling/核数/producer-consumer比例/同组流水/T轴CP/核内分块/数据布局/BF16或FP32桥接均可以独立评估，没有要求你机械执行现有M00或CP分阶段路线。保留最优正确实现和明确回退，每轮只改一个主要结构变量便于归因。可以参考其他窗口源码和证据，但不能修改它们的工作树、设备进程或共享环境。

定期在本窗口简要说明发现和下一步；有实质里程碑、失败或外部阻塞时汇报用户。不要频繁给原主协调发跨窗口消息；本任务无此审批依赖。不创建/合并上游PR，不向别人发送消息。当前授权含本fork任务分支上的正常提交/推送；不force-push、不动main/他人分支。系统安装、驱动/服务重启或中断他人作业仍须另行授权。

## 代码与起点

- Fork：`https://github.com/Ensley0304/flash-linear-attention-npu`。
- 任务分支：`codex/kda-c32-autonomous-a3`。它来自准确历史快底座 `f04af582e3dbf3c8b7f70ff913a67990cf4817f2`，增加交接资料和可复现脚本，没有叠加尚未获益的A5同组重写或CP实验kernel。
- 此机器已准备独立工作树 `C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3`。先核`git status`和分支身份。异机可以clone该分支；不要在其他开发窗口的WIP上编译。
- 历史八项完整加速约 **1.06–1.32×**。这是不同case精确对象选择，**不是源文件默认宏打开后自然得到的统一版本**。入口/开关见 `docs/kda-c32-autonomous/cases.json` 和 `historical-g5-selection.json`。默认公开C32路径不一定启用这些私有快策略，不要测错后从更慢版本重新开始。
- `historical-matched-eight.json`记录同口径旧五样本/完整C64账；仅解释历史，不把它与新卡测量拼成加速比。新源码重编对象不能假定与历史旧SHA一致，必须记录实际身份并复跑基线。
- C32主体：`fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/`，重点pc/slots/prepare/norm/factors/solve/projection/update/y/delta。host/public接口、设计和测试同时读取。旧P12快分支与构建也在准确源中，八项G5快选择之外的参考必须同机对照，不能悄悄混入收益归因。

## 不变的八项模型与语义

| H | T | 布局/长度 |
|---:|---:|---|
|4|16384|dense|
|4|131072|dense|
|8|16384|dense|
|8|131072|dense|
|4|16384|varlen：cu=[0,2048,6144,16384]|
|4|131072|varlen：cu=[0,16384,49152,131072]|
|8|16384|varlen：cu=[0,2048,6144,16384]|
|8|131072|varlen：cu=[0,16384,49152,131072]|

B=1，K=V=128，HK=HV=H，BSND，q/k/v BF16，原始g/beta/A_log/dt_bias FP32，chunk32对比chunk64；同一原始输入、seed20261201，不能把T除以分段/PCP再比较。原case initial_state=None、output_final_state=false、state_v_first=false、return_intermediate_states=false。

原属性：scale=1/sqrt(128)，safe_gate=true，lower_bound=-5，use_gate_in_kernel=true，use_qk_l2norm_in_kernel=true，epsilon=1e-6，use_beta_sigmoid_in_kernel=true，allow_neg_eigval=false，use_exp2=true，disable_recompute=false。输入工厂是固定的：q/k/v `randn*.05→BF16`，g `randn*1.25`，beta `randn*.35+1.5`，A_log `randn*.12`，dt_bias `randn*1.65-3`，顺序也不能改。额外压力/非零初态/尾块测试另列，不能替换八项。

精度允许采用BF16或其他数值实现，只要真实模型case通过**同一原CPU FP64方程和原mixed门槛**；不要求新算法与旧结果逐位相同。未改数学/舍入的子组件仍优先逐uint8定位，包含±0。不能移动CPU参考的断点、放宽阈值、调整分布或用旧有近似实现当golden。

## 必须读的参考及其角色

1. **PR833 工作流**：`https://github.com/flashserve/flash-linear-attention-npu/pull/833`，本交接冻结 head `9ec4253bc30e672d5d5d4a0d3f83bf4b817cd1bd`。`docs/kda-c32-autonomous/references/pr833/docs/算子自动开发工作流.md` 是完整快照，包含 CANNBot linear_attention 六阶段、直调→最终full→仓库适配/ATK的边界。已有接口/CPU参考复用；设计变化进入03，不改变设计的调优进入06，最终候选回05。使用可用工具执行这些闭环，记录实际工具/版本；不能因工具不存在就假称已跑CANNBot，也不要把安装新流程或等待原主窗口当作算子迭代的先决。仓内现有AGENTS继续读；本任务明确覆盖的是人工逐项等待，不是精度/生命周期/测量要求。不要为了参考工作流把PR833整PR合入并删除当前工作文件。
2. **优化的 C64 fwd_h**：`fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/{op_host,op_kernel/arch22}`。比较FP32 state驻留、Stage1/2/3、Cube布局/批量装载、分核和真实state/Delta交接。KDA的KEY_GK和GDN scalar-g、W/U链与V2 M/Ccorr/Y链不同；理解数学和舍入后再改，不能用分配律直接互换。
3. **A5 C32融合流水**：`fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32{,_common,_matmul,_vec}.h`。读真实stage guard、slot last-reader、启动/稳态/排空和数值交接，理解它如何把Prepare/输出尽量藏在H递推中。借用组织/调度思路，不机械搬VF/API/常量：A3不具备A5那条免费L0C→UB及UB→L1路径；目标SDK支持的BF16 L0C→L1已可用于Y。
4. **PR1493 T轴CP**：`https://github.com/flashserve/flash-linear-attention-npu/pull/1493`，冻结head `dc30180a4635d19f4aaf13389f44cfe72b81ed93`，9个完整变化文件和SHA在`references/pr1493/`及`reference-manifest.json`。它是单kernel内跨核T分段摘要/seed合并/replay，不是K/V微分块。当前快速入口针对GDN C64 scalar-g、FP32 state，原版不支持varlen。每phase只有S−1段：H4/S6可20MIX，不要再按H*S=24静态否决。首段真初态直接给seed1并写真实结果，中间段才两摘要，末段只replay；避免无用F0/末段摘要/首段二次重放。PR截图vs旧BASE倍速不能外推为本KDA收益。
5. **本仓已验证结构与失败成本**：G1批处理norm/factor、G3独立M/A与Ccorr输入join、G4A score-first、L0独立槽、BF16桥/EarlyGamma、逐case lag/G5输入预取。读本算子`docs/a3_c32_v2/`和交接`HISTORY.md`。性能提升要作用到真实长链；只改flag、做能力夹具或组件重叠还不等于生产隐藏。

额外推荐：本机`kda-c32-fwdh-first`的正确Stage1/2/3、真实12P8H供给和单launchF；`kda-c32-same-mix-r1-a3`的R1/R2保存恢复、实际信用模型和自然trace；旧`kda-c32-tprefix-pr1493`数学/弱gate反例。它们只读用于机制，慢或诊断版本不能覆盖当前快基线。跨机器不可用时，已有源/快照/历史文档足以继续，不必等待别窗口交接。

## 精度工具：实际运行哪份代码

本分支新增的是可复现入口，不改变生产kernel数学：

```bash
# 在A3私有环境，先source正确CANN set_env.sh；先核空闲设备
python scripts/kda_c32_autonomous/build_selected.py --output /data/<你的私有目录>/selected-build --jobs 4

# 先一项；该脚本加载selected FULL对象，包含全部在线Prepare/H/O
ASCEND_RT_VISIBLE_DEVICES=<空闲物理ID> python scripts/kda_c32_autonomous/validate.py \
  --build /data/<你的私有目录>/selected-build --case h4-t16384-dense \
  --output /data/<你的私有目录>/accuracy-h4-short

# 最终八项fresh CPU/原mixed（默认all）；每case失败会非零退出
ASCEND_RT_VISIBLE_DEVICES=<空闲物理ID> python scripts/kda_c32_autonomous/validate.py \
  --build /data/<你的私有目录>/selected-build --case all \
  --output /data/<你的私有目录>/accuracy-eight
```

`build_selected.py`按7个唯一配置重编8case的实际私有entry，默认仅FULL，使用已验证14参hardware-sync-base。`validate.py`校验对象/entry/SHA，两次poison后uint8稳定、输出/末态finite、attention-only开关前后输出一致，再用原`tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py::_reference_impl`和`tests/kda_mixed_tolerance.py`调用安装ATK的原mixed比较器；有result=false时返回失败。它依赖当前私有Python环境的torch/torch_npu/ATK，没有把旧“仅打印NRMSE”的脚本误当pass/fail。不能用`--skip-fp64`声称精度通过。

正确性阶段额外读末态用于定位，原八项计时/验收属性是output_final_state=false。辅助FP32末态的原strict mixed旧八项存在失败，必须保留单独结果，不能谎报全接口都通过；若你要宣称支持该导出接口，需另行修好并验证。目标attention输出必须原mixed通过、output/state nonfinite=0。新算法最后fresh八项CPU，不以早期bytewise链或冻结CPU报告替代新数学。

原完整ATK资产/输入校准仍在`tests/atk/chunk_kda_fwd/`；最终交付按PR833/仓内规则补正式适配与ATK，不能把本Python直接比较器说成已跑ATK task或ct.dual/GPU双标杆。GPU dump缺失记录范围，不能伪造。

你可以改造这个验证入口去加载新private候选，但不能改原输入、CPU数学和原mixed规则；保留冻结baseline入口以便对照。其他诊断脚本（仅NRMSE、H-only、capture）各有适用范围，不能混用。

## 完整性能与可信结果

统一硬件A3 Ascend910_9362、CANN9.3.0.P009；同chip/context/input/环境、warmup2/repeat5、trace-off，公开C64真实完整Prepare+H+Finalize三个task，每call先求三项和再取median。C32最终保持完整一次MIX launch，不把Prepare、factor上传、输出或适配kernel移到计时外。多launch/重放可用于诊断，不充当最后单launch目标。

```bash
ASCEND_RT_VISIBLE_DEVICES=<空闲物理ID> msprof --task-time=l0 --ai-core=off \
  --output=/data/<你的私有目录>/profile-one \
  --application="python scripts/kda_c32_autonomous/validate.py --build /data/<你的私有目录>/selected-build --case h4-t16384-dense --output /data/<你的私有目录>/profile-json --c64 --skip-fp64"

python scripts/kda_c32_autonomous/summarize_msprof.py \
  --csv <该case该device的op_summary.csv> --case h4-t16384-dense --output <summary.json>
```

最后一条只复算统计（9个C32：2正确性+2warm+5正式；7个有序C64 P/H/F三元组），**不会自动证明设备独占/精度/最终达标**。新候选有不同entry或mapping时按真实合同修改解析器，不能用substring把H/HO混起来。完整候选与准确旧baseline做同session A/B/A和反向，复用已有进程占用守卫/逐PID归属；C64的package/库/OPP与实际加载路径、源和.o SHA都记录。保留5个正式样本/min/median/max和全部rawCSV，wall另表，不能把host wall与Task Duration求倍率。

从FULL、H+O、H-only和实际pipe/逐组完成证据区分：Prepare供给、AIV服务率、D→Ccorr→Y、Delta→state、输出尾部、核间不均衡。FULL−H不是纯Prepare时间，local elapsed不能相加成硬下界，跨核时钟不可相减。组件sim或强制延迟夹具证明能力，生产自然完成观测才说明真实覆盖；失败sim/timeout快照不能包装完整稳态图。

优化自由，但有约束：所有输出逐head/seq真实生成，不漏写/复用上轮结果；coreCount和全局barrier不超常驻能力；slot单写者、代际、最后读与真实DMA/FIX完成闭合；性能不从预先CPU/NPU算好的D/Y/state获利。BF16摘要非仿射要实证，弱gate失败则报告范围，不靠shape gate偷偷推广。

## 迭代与停止条件

先复现准确快baseline及C64身份，找收益空间，不花大量时间把旧环境原封不动搬一遍。建立自己的候选账：假设→完整实现→定向精度→无trace性能→机制复核→采用/回退。不要重复尝试已失败的小通知、未真正partial-nextD的拆FIX、只有P-only收益的dead写裁剪；若有新机制可重开，但解释何处不同。

有实际重叠却无净收益时，自己检查新增工作/细burst/额外MMAD-FIX/Vector发射/GM桥/早阻塞/供给/最长组，并迭代调整。不要只做半套设计就否定整思路，也不因历史静态估算差而不做关键实测。可以逐case采用不同最优策略，失败case回退，不把一个更快case换成统一慢配置。小且可重复的净益也能累积。

最终交付：可复现代码/构建与实际路由、8项fresh原CPU/mixed、完整新旧/C64统计、每项1.5/1.8状态、真实完成/资源证据、峰值workspace及setup成本、已知限制、准确回退、Git提交和下次恢复说明。1.8全八未达时诚实标未完成，持续优化到目标或证据表明确实需要用户改变外部条件/约束，不能用“本轮结束”当目标完成。

## 服务器与并行隔离

完整账号、入口、历史环境、容器约束和来源见同目录 **[SERVERS.md](SERVERS.md)**。本任务最新指令：**旧`a2-server`不可用，连同其同址别名`gdn-group`/`192.168.9.221`一律停用，不连接、不重试、不回退到它。** 旧AGENTS/历史文档如仍写“A2仅a2-server”，本任务按这条最新用户纠正执行。

| 平台 | 已授权入口 | 用途 |
|---|---|---|
| A3 | `root@199.211.3.2` | 本项目正式精度/性能主目标；历史Ascend910_9362 / CANN9.3P009 |
| A2 | `chenlinxin@179.166.1.3` | 较新C32验证记录：Ascend910B3 / CANN9.2 |
| A2 | `wys@179.162.5.2` | 历史C64 fwd_h验证：Ascend910B3 / CANN9.3 |
| A2 | `wys@179.183.2.2` | 历史A2/Triton对照备用；实际环境重查 |
| A2蓝区 | `blue-910b3-server`，`192.168.9.234`，用户`admin123` | 旧别名`a2-backup-server`；不要受本机旧root配置误导，见SERVERS |

246/247也是已授权入口，但必须进入指定容器、在持久目录开发，不能从别名猜测芯片；详见SERVERS。A2只能作本平台机制/精度/性能证据，不与A3跨卡求倍率。本轮整理并未宣称这些服务器现在在线或卡空闲；新窗口连接前必须现场核验。

每台先hostname/whoami/pwd，再查芯片、CANN、Python/torch_npu/ATK和物理→逻辑映射。A3用自己`/data`私有目录/venv/OPP/编译产物，不安装共享wheel。另两个开发窗口也在用A3，设备实时核空闲；不把Phy13/15等历史卡号当长期预占。未知PID先避开，不杀他人进程、不重置卡/驱动/服务。只用既有公钥，认证失败报告，不存储/打印/索取密码，不访问BMC。

现在直接开始：核分支/脚本与原精度合同、复现一个代表快baseline、读上述参考，形成自己的最高收益候选并编码实测，持续迭代。无需回原主协调窗口等待下一项。
