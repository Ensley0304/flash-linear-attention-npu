# 下一轮完整四槽流式实现契约草案

这是V6实测后的下一实现，不是已实现或已加速的宣称。先完整P16/H4及P12/H8，
不把三阶段3617µs当成流式版性能。沿用原始六word Config及raw14参入口，default仍G5。

## 数据布局与租约

建议每head四槽，每record原180KiB准备/临时区后加B FP32 64KiB、W BF16 8KiB、
U FP32 16KiB、negative K BF16 8KiB，总276KiB。偏移B=180、W=244、U=252、NegK=268 KiB。
metadata仍放四record之后，每slot沿PcMetadataBytes。生产的Qplus/Kplus/Kres/M/A从record
24KiB起是连续28KiB，与全T因子格式前28KiB完全相同；最后beta/gamma来自metadata。

每head另外独立180KiB消费者scratch，保留V6的R=P0..32KiB、Y=Ccorr、Dbf=Score、D、State。
不能把R放回producer record的P0..32KiB：它会覆盖仍可能由Cube读取的Qplus等因子。
全局identity另32KiB，flags至少按原PcFactor/Solve/Free布置、每epoch128B隔离。

consumer在启动清Free/Factor/Solve，所有20组只做一次初始化SyncAll；之后producer和consumer
分别执行自己的完整函数，避免root TPipe仍活跃时再构造ConsumeRank中的嵌套TPipe。
producer写slot前等待两AIV的Free；Solve在B/NegK也真实退休后发布，消费完所有产品才Free。
生产epoch lane由ordinal=(head+heads*chunk)/Producers的奇偶确定，不取chunk奇偶。

## producer复用路径

从`chunk_kda_fwd_32_wu_pool.h`的完整已验owner协议复制并泛化Heads/Producers。
每group两个AIV交替owner：当前owner SolveScore32并32行beta，peer准备下一job。
任何可能阻塞的未来lease之前必须先发布peer的当前WU join token，防止环形等待。
不直接调用需要两AIV同时参与的StateMapFull::Generate。

Cube执行score→WU，owner读U并Cast BF16、生成negative K后发布第二个独立join；
peer也必须在未来lease前预发这个join。Cube再算B=KR^T Ubf。使用MapEvents分配事件，
producer没有ConsumerL0Slots，因此M_MTE1预算允许3个TPipe预占+1个MapEvents。
score/短WU用下半L0C，B用上64KiB；producer L0A至少8KiB、B32KiB、C128KiB。
先保持正确的Ucast/negative K实现，再按真实供给瓶颈优化，不自行假定删F就更快。

B Fix到GM之后通过FIX_S真退休发布SolveEpoch，或者Cube flag→owner→GM epoch，
两者选一个主变量。不能仅在M/FIX队列中发一条GM标志就假定Scalar/消费者可见。
beta/Ucast scratch复用需等上次MTE3及Cube MTE2都退休，保留现有明确的join和终止drain。

## consumer复用路径

把V6 ConsumeRank参数化输入布局，保留全部精度/状态/O和显式FIX_MTE2依赖。
每chunk开始AIC/AIV分别等待当前slot准确SolveEpoch，再加载对应record和metadata。
GM state固定在独立scratch，R/Y/Dbf也不与producer字段alias。
消费后Free应等待所有MTE2产品读取退休；如果迟到的O仍读record的A，需要先等MTE2→Scalar，
或把A已经留在L1这一事实通过事件证明；不能在仅发出DataCopy后立即Free。

两条路径全部raw输入→准备→WU/B→H/O在同MIX内；小边界→原H4短→H8短精度后再计量。
以后若value列分片，FREE需收齐所有band，不能直接复用只有2个AIV消费者的标志数。
最终仍需原八项/反向fresh/完整C64/原mixed与FP64/正式ATK；未达不改默认选择表。
