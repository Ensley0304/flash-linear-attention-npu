# 本轮恢复点

基线：cd71a56c69763b5a7d1179a50de0a6a16a34fbe4，codex/kda-c32-autonomous-a3分支固定不动；正式接入树codex/kda-c32-aclnn-a3 /112b66f8干净未安装。此树codex/kda-c32-peak-a3在基线上新增H8 dense B2/P4C16/40-S0独立候选与证据，不合并正式WIP。

已完成：Native B2/P4完整负控制、诊断score-service观察、H8双band完整设计/实现/84项CPU生命周期检查、原32/672两边界及两个模型精度/实际因子审计、两模型正反收益；随后七基线全重编byte-equal、新H8二次重编byte-equal、fresh八项完整验收。新组合仅H8 dense对象变为0d1653a6a61a122a327070e78e56dcda7b81654c8f0e36e191fe861a2900658e，其余六个SHA等cd71。

完整报告PERFORMANCE-DATA.md；原始16有效批732task/112有序C64调用、8原CPU/48head/384首窗、64输入存储、输出/state NF0、poison/负控制/实际golden读回SHA均已核。辅助FP32state strict仍8失败。最后一个case被外来PID污染的首次计时完整保留并剔除，只补跑其两个新计时批；原守卫不变。

A3实际根/data/codex-kda-c32-peak-a3-20261206，source为真正Git worktree（HEAD=cd71加本轮显式WIP，未假称HEAD代表编译源码）；8份receipt的75唯一源SHA等本地staged Git blob，见round58 source proof。peak-candidates-v1/peak-build-index.json是本轮实际私有选择表，其baseline_receipt是逐case回退。

完整原件包artifacts/round58-fresh-eight-full-evidence-v1.tar.gz，7802400414bytes，SHA256 bebf9821e94b5b5a6b2e12288d0f344692a10d09ff8ba38500b4bf4628d7cde7；2042源文件/9234053019bytes，逐文件manifest与archive receipt已纳入round58元数据。大张量留私有持久目录，不提交Git。没有新正式包安装、没有卡/服务重置或杀他人进程。

下一轮只启动一个主要变量。可先采当前H8完整对象或H4cu实际pipe/角色服务，再择H4cu40-S0 CubeCorr或异构band、E覆盖Corr FIX等候选；尚未实现/实测者不能声称收益或否定。E只能使用已驻L0且退休的Q/H与独立L0C，保留A3全L1 FIX_MTE1/FIX_MTE2，GammaH不可直接跨保护区挪DMA。H4cu先维持从step0同时服务长/短流与原三序列reset，不能按全局chunk顺序让短流/长流串行化。

下轮继续使用公钥与现场身份/占用检查，避开0/13，原±2秒守卫/trace-off warm2 repeat5/C64逐call三task sum；目标保持active，不创建新目标，不恢复其他7开发窗口。磁盘共享空间每次大采集前检查>=16GiB，不删除共享或冻结原件。

Windows曾有两次长路径解包不完整，清理命令被自动审批blocked by policy拒绝；没有绕过删除策略。部分目录原样保留并忽略，实际Git证据由原包短路径重新解出、逐SHA核对。
