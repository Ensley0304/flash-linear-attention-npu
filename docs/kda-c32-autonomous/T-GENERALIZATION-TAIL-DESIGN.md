# 用户纠正后的C32原生尾块设计（已实施，开发者阶段验收完成）

> 用户最新收敛：本阶段验收范围为1<=T<=131072，T=0无需支持要求或继续投入。已有空输入实现及测量留作兼容/历史记录，不作为正长度尾块完成条件。cu中的空序列与总T=0分开处理，正T的合法空span后备仍验收。

用户2026-12-06在本窗口明确：第一步覆盖0<=T<=131072；最后不足32个token应当作为C32尾块处理，不能因T非32倍而整条切C64。该指令覆盖此前task-and-acceptance.md中允许按非对齐T整条C64回退的临时策略。v6d对齐泛化和完整回退证据已冻结；它不满足最新原生尾块路由要求。v7e新增七个Tail内核已实际通过同一进程17个动态请求的原FP64/mixed、poison和canary，包含七种Tail family。正长度100项阶段验收完成，精度/路由及56项完整性能见[T-GENERALIZATION-DELIVERY.md](T-GENERALIZATION-DELIVERY.md)；等待独立复核。

## 一次完整C32调用与基线隔离

原七个SDK内核/原八项保持精确对象和全部同步；新建对应七个Tail内部OpType（dense H4短/长、H8，cu H4/H8短/长），单独克隆四个主数学头，不修改原四头/原七kernel。正常对齐且各span对齐仍选原七对象。Tail候选保留20AIC/40AIV原角色、4/8槽、最后读FREE、完整A3 FIX等待，原始BF16/F32输入、原CPU FP64/case508 mixed和attention-only精度scope。

新增路径仍是一发MIX完整前向。起始由现有AIV在原全核barrier之前只复制各seq最后1..31行到固定小workspace并补零；不复制整条输入、不在CPU/NPU预制因子，不增加整条预处理launch。所有完整块直接读原输入；仅尾块q/k/v/g/beta改读局部32行tile。计算仍按32行执行，最后结果暂写尾块小缓冲，全核drain后AIV只写回有效行，禁止满32行FIX直接覆盖用户短输出。

## Dense及cu的逻辑/物理索引

Dense使用ceil(T/32)，真实T保留在80byte tiling的cu=[0,T]。cu三段分别ceil(span/32)，虚拟chunk边界为[0,n0,n0+n1,n0+n1+n2]*32，沿原CuSchedule/CuSplitSchedule分配producer/state任务；仅在真实正span且虚拟n2>=n0+n1时进入这一路。逻辑task/slot/epoch/FREE使用虚拟chunk及local索引；所有GM输入与正常输出使用real_cu[seq]+local*32。每seq独立尾块缓冲，不能假定只有最后一seq非整块。空seq/其它不支持的调度属性保留正确后备，T=0单独做空attention和状态copy/zero。

旧beta批拷贝的GM起点在非对齐seq起点可能只16B对齐；Tail专用prefix输入搬运使用DataCopyPad，原激活/前缀/metadata算术不改。q/k/v/g单token行天然256B/512B对齐，普通整行DataCopy合法；局部beta最后非32B长度使用显式零padding。无效q/k/v行=0，原始g/beta补0；完整因果三角系统的有效前缀不受未来补零行影响。原精度阈值必须实测，不能仅靠精确数学论证。

## Workspace与生命周期

保持80byte Config的六uint64+四int64布局；Tail Config.chunks=sum ceil(span/32)，cu四边界为实际值。旧workspace之后向512B对齐，再留1KiB保留区（v7e起不存放可变控制元数据，虚拟边界从只读tiling推导）及每seq固定尾块区：q/k/v各8192*H bytes，g16384*H，beta128*H，output8192*H，总49280*H bytes/seq。最多3seq，H8三段增量1,183,744bytes（约1.129MiB），分区边界逐项CPU检查，SDK系统prefix仍GetUserWorkspace。

起始TailPack的所有MTE3必须在原SyncAll前退休；每seq/head只有一个AIV写者。原消费完成后新增全核drain，所有AIC FIX全部退休，然后AIV copy有效行。TailCopy最终MTE3在返回前退休。每次调用重新初始化，poison/canary覆盖输出前后、stride holes和workspace前后，不能借上次调用残值。

## 数值与验收

0单独正常公开Python/Stable/ACLNN精确空语义，FP32初态只读，末态=初态或0；不把空tensor送入无定义的mixed统计。正长度继续原FP64全输出/head/每seq首尾1/31/32/64/128/256窗。新Tail候选先1/15/16/17/31/33等极短及3seq尾组合，再8191/8193/16383/16385/131071的H4/H8，包含比率cu、总T对齐但各span非对齐、输入不变和真实C32 Tail OpType。

最终所有任务/局部Pack/Copy/barrier均在完整C32计价中；C64仅作同session/chip/input完整P/H/F三task逐call求和对照，warm2/repeat5正反，原+-2s守卫。当前v6d的非对齐C64回退结果只作负对照，不冒充新尾块已经实现。原八项精确路由/对象/精度/性能必须保留。新候选失败可恢复v6d但不能将其声明满足最新用户尾块要求。
