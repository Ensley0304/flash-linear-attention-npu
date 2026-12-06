# S2：实际资源查询与20核参数化控制

底座为协调已接纳的 `6ed9cd8263af1a82aa55a5932a57d7338fc35c49`，独立工作树/分支 `codex/kda-c32-coreplan-a3`。用户最新范围为先交付真实20/40，24/48实测待补；S2接纳后才进入experimental迁移。本文记录实现，不代替设备验收。

## 资源和计划

Host通过实际 `PlatformAscendC` 查询arch、AIC、AIV及UB/L1/L0A/L0B/L0C容量。共享 `chunk_kda_fwd_32_core_plan.h` 同时供Host、device模板和CPU模型使用。实际arch须DAV_2201；所选N须属于已编译20/24列表且满足N≤AIC、2N≤AIV。容量未知/不足明确失败：UB≥192640B（180KiB原layout+8KiB packed gamma+128B gate-preindex）、L1≥200KiB、L0A≥64KiB、L0B≥56KiB、L0C≥128KiB。ACL查询UB返回0不能作为容量证明。

真实公开GetWorkspaceSize诊断读取arch2201/AIC20/AIV40、UB196352/L1524032/L0A65536/L0B65536/L0C131072B，且没有调用launch。首版以标称192KiB=196608B作UB门限造成误拒，已保存该失败并修正为源码真实峰值192640B；未把未知容量当足够，也未修改设备缓冲或数学。

当前A3实际20AIC/40AIV；不因服务器名称推测核数。没有真实24/48设备，因此默认仍选择已验20控制。24仅为显式开发控制，20设备强制24应在Host拒绝，不能发出24核任务。未来24形状策略需同机20/24完整实测再晋升。

| family | N | score AIC P | state AIC C | Prepare AIV Vp | consumer AIV | logical tasks | slots | value bands |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H4 dense |20|12|8|40|0|4|8|2|
| H4 dense |24|16|8|48|0|4|8|2|
| H8 dense |20|4|16|40|0|8|8|2|
| H8 dense |24|8|16|48|0|8|8|2|
| H4 cu |20|12|8|24|16|12|4|1|
| H4 cu |24|16|8|32|16|12|4|1|
| H8 cu |20|4|16|40|0|24|4|1|
| H8 cu |24|8|16|48|0|24|4|1|

H/T/whole-tail family选择沿用S1能力选择及16K分界，不加入新形状白名单。P+C=N、Vp+Vc=2N。H4 cu producer AIV仍配对score，consumer AIV保留原工作；不会把全部AIV都分给Prepare。

## 源码和实际SDK选择

保留原14个内部OpType及全部原数学头，另生成14个唯一 `KdaC32Core*` OpType。每个Core OpType的单一数学实现以 `ACTIVE_AIC` 模板参数编译20/24两个实例，数学/dtype/槽数不变；不是维护两份20/24数学代码。新生成器的`--check`核对全部生成源码。

内部`requested_aic`属性默认0，显式20/24开发控制进入SDK tiling缓存身份。原CANN `L2_DFX_PHASE_1`会在进入L0前直接返回已缓存executor，因此仅增加内部属性还不够：共享Control同时把native开关、frozen/Core及requested身份加入公开L2的私有缓存键，不改变公开C ABI；chunk64固定该键为0。首轮采集确实捕获了切换后仍为旧OpType的六task批次，完整保留且未作为新Core成绩。Host验证实际能力后用SDK `GET_TPL_TILING_KEY(variant,active)`计算key；不能把20/24整数或外层私有cache identity当成SDK key。模板声明是MIX_AIC_1_2，SetBlockDim取同一计划N。开发环境`KDA_C32_CORE_MODE=frozen`选择原OpType，默认Core；`KDA_C32_ACTIVE_AIC`仅接受0/20/24。`KDA_C32_CORE_AUDIT=1`用于单独正确性调用记录实际资源，正式计时关闭。

版本化Packet共168B：首80B精确保留S1的六uint64及四int64（cu偏移48B）；追加11个uint64计划字段，包含version/family/N/P/C/Vp/Vc/bands/slots/tasks/layoutId。不挪用原sequences，不改变真实cu或tail地址语义。共享旧validator先完成原shape/dtype/cu/workspace核验，再追加同一CorePlan并设置SDK key。

## 归属、信用和workspace

producer score按物理P步进；独立Prepare按Vp步进。state ordinal统一为group−P，初始化和消费使用同一偏移。H4 cu原Prepare/Produce已有Producers模板，新Run传入同一P；consumer的solve lane由`(Encode(chunk,head)/P)&1`决定，与实际producer iteration parity一致。H8 cu不再误用继承的固定P=4初始化，新的模板初始化保留原body并使用同一CorePlan。

逻辑task域与物理worker分开：dense仍每head一份因子、两个V64 band读者；cu仍三序列task域和两个state stream/head。FREE、Factor、Solve、Gamma、D/Corr通知槽和epoch地址均沿S1不变。两个band最后读及A3所有L1 FIX_MTE1/FIX_MTE2真等待保留。未引入数学预处理launch、预制因子或CPU数学数据上传。

workspace按逻辑tasks/固定consumer数分配，N变化不增减这些区域；S1 tail每seq小缓冲、真实token stride、Pack/Finish有效行和最终drain保持不变。Pack/Finish最多24个(head,seq)任务，40/48个AIV均完整覆盖，未依赖固定40步长。最大T131072时virtual总chunk最多4098、每seq最多4096，cu四槽epoch最多1024。原最大tensor byte索引及固定workspace仍小于signed32范围。

原Repair和历史schedule头中保留的固定20/40常量不参与新物理循环；新family只复用其与物理N无关的Group/Decode/Encode/Head/Band/布局和数学helper。Trace旧布局没有参数化，因此新模板静态拒绝Trace=true；正式两组控制均trace-off，不冒充完整trace支持。

## 验证和未证明部分

CPU测试直接包含实际cu Decode/Encode与共享CorePlan，检查20/24资源负向、唯一任务覆盖、初始化owner、物理worker覆盖、H4 cu lane一致性、槽代际/最后band归还。它是协议覆盖模型，不是24硬件或指令级并发证明。

真实20控制先8K/短尾，再原八项及whole/tail14配置、最大ceil边界。旧20、新20、完整C64在同进程/同chip/同原输入交替调用；每组warm2/repeat5。C64每call连续Prepare/H/Finalize三task先sum再median，窗口内全部task保留。必须逐项原FP64/case508 whole/head/seq首尾/tail、非有限0，旧新及已接纳S1实际输出逐字节一致，公开poison/workspace canary和实际OpType/Block20/Mix40身份闭合。可复用S1原始FP64存储，但必须核输入/比较器/CPU源码身份并重新采集DUT输出，不能复用PASS。

24/48只交付代码、协议覆盖和实际编译实例；真机精度/性能与24形状策略pending。ATK/MSS、experimental新ABI及FINAL20另阶段，不以S2结果冒充。原辅助FP32末态strict旧失败继续单列，当前native只attention/零初态。
