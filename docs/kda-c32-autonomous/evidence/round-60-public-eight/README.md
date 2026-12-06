# Round60：公开接口八项原模型

这是开发方实测自验，不替代协调端此前对cd71直调对象的独立验收，也不是ATK或完整接口验收。七个内部OpType仍使用cd71数学，H8 dense没有采用peak91be9f555的双V64内核。公开链路为正常chunk_kda_fwd → Stable → aclnnChunkKdaFwdV2；无私有launch、无预制数学因子或输出注入。

八项结果见[完整表](../../PUBLIC-PERFORMANCE.md)、[240组逐call kernel/host样本](../../PUBLIC-PERFORMANCE-SAMPLES.csv)、[全部分组与加载库SHA](../../PUBLIC-PERFORMANCE.json)。实际路径/原CSV/精度回执在cases，每项86条原task严格顺序核对：2次正确性C32，加C64/C32/C64、C32/C64/C32六组warm2/repeat5。688条task对应184次完整单task C32和168次有序三task C64，其中各120次为正式五call样本。C64每call P/H/F先sum再median，四组倍率范围1.8707–2.9451×，没有跨批拼C64。

8whole/48head/384序列起始窗口原CPU FP64/原case508 mixed全部通过、NF0；公开output与cd71实际直调output全部uint8相等。64份原始storage SHA等独立验收原件，其中56份实际传入设备的raw输入另copyback核SHA；初态参数仍是None，第8份诊断initial输入没有传入设备。两种负控制均失败。actual和原CPU golden保存、读回核storage SHA；公开输出由接口分配，未宣称public poison或完整确定性验收。

实际物理chip2，原c32_profile_guard.py及±2秒策略未变，所有正确性/计时窗口无外来PID。每项实际20AIC/40AIV和七种OpType全部由CSV确认；每OpType仅key0，精确标准对象及780条RECORD/安装身份沿round59实际已验wheel/run。private opapi、Stable和tiling库SHA逐项记录，八项运行包均为native-public-venv-v4。C64来自该同包的新测量，H为高速路径量级；不把与历史C64耗时的差异单独当作新C32数学收益。正式新包相对原G5的A/B/A尚未补跑。

同一v4 wheel SHA256 `30862fc1bc9a690944e15bee3fcfc4db1e8564d7912469d53fe4de6aebb793f1`；同一run SHA256 `9e94ac15eeced584fae0208faca46601e401fc69bee007ede1e701a0d7be2e66`。原wheel版本中的a8是远端真实旧Git HEAD加显式WIP，实际编译源码/七对象按round59 SHA追溯；没有把它冒称为当前本地交付HEAD。

全部原件远端根为`/data/codex-kda-c32-autonomous-a3-20261205/native-public-eight-v1`。完整归档`artifacts/round60-public-eight-full-evidence.tar.gz`为7,809,134,889bytes，SHA256 `9e5e45f04c96aef9d80f05b60dfec15f5c4cf1908d6be4e45ec3fc3b848d58a7`。含708个原文件及file-manifest：本轮actual/golden、全部8个冻结原始输入context、实际wheel/run、原CPU/比较器/守卫来源和全部采集原件；每member SHA/size及gzip尾实际读回验证通过，不只信JSON。清单和回执见artifacts。

元数据归档519,913bytes，SHA256 `17cfcf7d8ab343b9c0fe0ff28730a60e7dca6aa6513331b4f00a87248e47bb04`，294成员；本地压短目录、保留字节，local-path-map.json逐成员映射并处理同名文件，无数据归一化。

另外的disable-native回退在fallback目录：env0确实调用原ChunkKdaFwdFused（4AIC/8AIV），H4短dense原FP64/mixed、4head/16窗过，无外来PID；与native存在舍入差异，uint8不相同但原比较器通过。仅此disable回退已测，改属性/非零初态/导出末态尚未验。完整回退归档44,848,006bytes，SHA256 `2625a0dcef55c9781e0ce2e1fa8ccb76c76fd1687b72961d837b8a419b205c93`，82原文件逐member和gzip尾读回通过；原输入context在上面的八项完整包内。回退元数据42,445bytes，SHA256 `36739bb6f82847a562b076c0ea837626c36a2db3589d49b1c2cba6f4c17c4d45`。

三种子生成器仅准备完成：20261201、20261202、20261203，24项只有id/seed改变；默认8项与旧生成器输出逐字节相等。atk-case-contract.json明确ATK_run=false。原辅助FP32末态strict仍八项失败，未扩大native路由。三种子ATK、MSS/完整确定性、其他属性回退、峰值显存/setup和新H8正式接入仍待验，goal保持active；本轮所有NPU与CPU归档作业已正常退出。没有改共享包、卡或他人进程。
