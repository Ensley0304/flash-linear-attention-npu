# A3 C32动态T与完整后备路径设计（实施中，未验收）

> 这是fed440d/v6d阶段的历史设计。用户随后要求0..131072任意整数T并在C32内部处理尾块，最新实现与验收以[T-GENERALIZATION-TAIL-DESIGN.md](T-GENERALIZATION-TAIL-DESIGN.md)为准；本文的对齐限制不再是当前目标。

依据用户task-and-acceptance.md执行，本阶段只改变能力路由和合法cu/尾块处理。协调已验cd71、公开H8-B2 e8781d94/round61、泛化候选三个检查点分开；七个kernel数学、分核、slot和同步实现不改变。最后须完成全部矩阵后等待协调亲验，不继续其它性能变量。

## 接口与可观察语义

仍是Python chunk_kda_fwd → Stable → aclnnChunkKdaFwdV2，requested chunk_size始终32。B1 BSND、H=HV4/8、K=V128、q/k/v BF16、g/beta FP32、A_log/dt_bias FP32；safe_gate、norm/sigmoid、epsilon1e-6、useExp2、禁止中间/反向保存值和K-first state等原guard保留。T和合法cu不再限制16K/128K或固定比例。

C32可见返回仍只含attention/可选final以及原None槽，Python尾槽仍是caller initial_state。不让C64的Aqk/Akk或64块metadata泄漏为C32返回；初态只读。非法shape/dtype/cu/属性继续返回原参数错误，合法但不满足native能力则执行完整后备计算。

## 已核源码事实

- `_stable.py:npu_chunk_kda_fwd`原先按32生成canonical chunk_indices，且有固定T/cu白名单；Stable C++ `stable_chunk_kda_fwd.cpp`为32不分配Aqk/Akk。
- `RunChunkKdaFwd32Fused`外层再次限制T/cu。仅改native Select无法接入公开8K。
- `CuSchedule`与`CuSplitSchedule`实际Supported条件为0<a<b<=floor(n/2)，a/b/n按32块计。它不是任意三段，更不能只判总T对齐。
- `KdaFwdV2`三段链需内部Aqk，原C64 V2只接受严格递增cu；其H/Finalize接收stateVFirst与initial/final，CountChunks使用ceil。
- 目标SDK libopapi实际导出GatherV2、ScatterNdUpdate、ZerosLike；原仓GatherV2兼容声明与nm反解签名一致。只用于空序列状态适配，不用于native数学预计算。

## Native能力及索引/生命周期

初始范围为32<=T<=131072且T%32=0。上限保持当前已测最大长度，超界合法请求走C64；不是给8K再加白名单。H4 dense短/长和H4/H8 cu短/长暂以16K保留原八项选择，须经新长度对照实测后确定阈值。H8 dense单一B2 family。

dense允许无cu或[0,T]。三段native要求4个边界、起点0/终点T、两个内部边界为正且递增/各为32倍、第二边界<=T/2；保证每span完整块且第三span>=前两span之和。其它序列数、空序列、非对齐边界或不满足schedule的三段均后备。

T上限对应chunks<=4096、H<=8，最大FP32输入字节索引536870912<INT32_MAX，producer jobs<=32768，lookahead+40不溢出uint32；四槽epoch<=1024、八槽<=512。原4/8槽单写者、Decode/Encode owner、bank、最后读FREE、A3全L1 FIX等待不改变。CPU测试直接包含实际device indexing头，检查18个T边界、invalid大数与Cu两种scheduler的完整job双射；GPU仍必须覆盖1/2/3/7/8/9/21块cold/steady/drain和真实序列切换，不能以CPU替代。

已逐处复核实际冷启动/尾部控制：dense H4/H8 Vector与score循环分别使用`f<Heads*chunks`，零job worker不进入Prepare/Load；不依靠整除Producer/SupplyCount，消费者以`chunk<pastChunk`覆盖全部。8slot dense只在local>=8时等上一代FREE，H4/H8 B2两band均需确认最后读；记录初始化/全核SyncAll在每次完整launch内，未改成跨调用假定。Cu H4的12producer最小合法n=4时共有16job，已避开无符号jobs减group下溢；Cu H8的4producer最小共有32job。其future预备与发token都有`n+1<jobs`保护，末次不等待不存在的future任务；每seq有独立task*HeadBytes与local%4/epoch，序列切换重置state，owner/bank按原n轮次连续编号。GPU矩阵的1/2/3/7/8/9/21块、16448长family的1/1/512块seq以及131040排空仍按实际结果收口。

host Config仍为六uint64+四int64（80bytes），chunks=T/32只在已证满块能力内生成。用户workspace七配置不变，系统前缀仍SDK查询，入口仍GetUserWorkspace。不为尾块floor、不假padding。

## 完整C64后备

先完整验证原C32参数和32块canonical indices，保留其它guard；失败仍是非法请求。A3请求满足native shape/cu能力且logical None初态/无末态、原固定scale/lowerBound、native未禁用才进入七OpType。其它合法请求在L2执行C64三段组合；A5原Fused分支不改。

后备复制参数描述符而不改调用方请求，明确重建64块canonical indices、ceil totalChunks和内部Aqk；g/beta、scale、gate/norm/sigmoid/epsilon及初态均原样传给KdaFwdV2。公开C32的所有中间返回槽继续None。

合法cu若含空span，去重边界只去掉无token序列，非空tokens原全局偏移不变。初态用原序列ID Gather；C64只处理严格正span。若请求final，则用拥有的zero tensor为底，把空seq初态（无初态则0）和非空final分别Scatter回原Nseq，再ViewCopy到caller final。绝不Scatter到caller initial。非连续输出用私有连续目标后ViewCopy，状态与attention不改变布局。所有适配任务计入后备完整耗时。

## 验证与交付（待执行，不是通过声明）

- 先H4/H8公开8K，再8/12/24/32/64K和原八项whole/head/每seq首尾窗口/非有限0；16416/131040至少实际精度与路由。
- 有辨识度的8191/8193/16383/16385、最小非整块、非对齐及不能native的合法cu，验证真实尾1/31 token、空seq状态/initial不变、原None返回槽。
- 正常公开Python与独立公开ACLNN canary/poison短例；确认实际OpType/config/加载SHA，不能把私有launch当公开验收。
- 所有case同session/chip/input对完整C64，warm2/repeat5，逐call三task先sum，原±2秒PID归属。保留窗口内全部任务、min/median/max，workspace/setup/allocator峰值/wall另列。新T不预设1.8。
- 最终源/Git/actual对象连通，冻结基线不覆盖；原FP32辅助末态strict失败继续单列，不扩成已验全接口。完成矩阵后只汇总一次交协调亲验。
