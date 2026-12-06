# KDA C32自主极致性能实验

独立验收基线cd71a56c69763b5a7d1179a50de0a6a16a34fbe4保留不变。正式适配独立在codex/kda-c32-aclnn-a3 /112b66f8，标准包已构建但未安装/设备验收。本树codex/kda-c32-peak-a3只研究私有完整前向，不覆盖正式接入检查点。

当前选用新H8 dense双V64/40-S0完整CubeCorr，其余六项保持cd71精确.o。七配置新组合已完成round58 fresh八项自验：8 whole、48 head、384序列首窗原CPU FP64/原mixed全部通过；64实际输入存储SHA等独立基线；非有限0、poison稳定；原全零/漏head负控制失败。所有实际CPU golden与输出已保存并读回核storage SHA。正式全接口/ATK仍未验收，辅助FP32末态原strict仍八失败。

- [当前完整八项性能及600条派生样本](PERFORMANCE-DATA.md)
- [完整H8结构、地址、Stage、FREE和初始化/排空设计](H8-CUBE-DESIGN.md)
- [原Native B2负控制与真实score服务观察](CONTROL-DESIGN.md)
- [round56控制/观察证据](evidence/r56-p4-service/README.md)
- [round57两项完整候选证据](evidence/r57-h8-cube/README.md)
- [round58 fresh八项、原件容器与复核入口](evidence/r58-fresh-eight/README.md)

新增结构的生产路径没有诊断计数、没有预制输入因子、没有额外预处理launch。八槽因素每head/chunk只生产一次，两个band独立归还最后读者FREE后才复用。被测对象0d1653a6，actual完整单MIX入口chunk_kda_c32_peak_native_h8_cube_corr_peakfull1。新H8 workspace为14,969,856bytes，较原7,471,616bytes增加约7.15MiB；性能收益与这一代价同时报告。

从当前canonical源码重编七个cd71控制全部byte-equal；新H8二次重编也等被测对象。8份receipt的75个唯一canonical源文件逐SHA等staged Git blob，未用“HEAD相同”代替源码证明。源码/对象、实际CPU报告、原始CSV、PID守卫和C64加载身份各自保留。

下一步保留此私有最优点，先读当前对象的实际等待/pipe证据，再选择H4短varlen或E覆盖Corr FIX等下一单变量。没有预设新增倍率，不能把1.8附近偶发样本当稳定提升。其他开发窗口仍暂停；goal保持active。
