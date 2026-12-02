# H4 定长 producer AIC 接管 S3 候选

在已验 `a3cfff1a` 的 1P:1C/factor-prefetch 路线上，仅对 B1、K=V128、H4、单段 T16K/T128K 私有 opt-in。其余六项继续同一已验 P/C 路由。每head仍一producer和一consumer MIX group、两个AIV/group、四个180KiB GM记录，单融合kernel/单launch，C64/CP和默认RunFixed不变。

## 无环依赖

producer AIC(j)：等本组S0因子→S1 Score Fixpipe完成并通知本组S2(j)→等consumer两AIV的`state_epoch(j)`→从记录(j−1)加载BF16 state，运行原 `ProjectState32<false>` 的 Kplus@state，FP32 D Fixpipe写记录j→发布`d_epoch(j+1)`。chunk0使用consumer初始化的记录0 state。consumer AIC(j)：等factor→按旧规则载入state与Qplus/Kres→直接S8a Qplus@state并把E留L0C→等M/A与Ccorr→S5/S6/S8b/Delta通知。consumer两个AIV(j)：等各自factor/metadata，等`d_epoch(j+1)`才从GM读本lane D、按原公式和BF16边界作S4；随后等待完整Delta、S7写回各自半块state。每lane的state MTE3真正完成后发布该lane自己的`state_epoch(j+2)`；chunk0初态写回完成后先发布epoch1。producer AIC必须等两lane，不能把半块当完整state。

环检查：S2(j)仅等producer S1(j) Score通知，在producer等待state之前已发；state(j−1)由consumer S7(j−1)生产，其Delta依赖M/A(j−1)，而producer已越过S1(j−1)。D(j)依赖state(j−1)，consumer S4(j)等D(j)；consumer S8a(j)独立于D(j)可同时运行。producer S1(j+1)将被S3(j)延后，这是主要性能风险，不假称隐藏。额外state读取每chunk32KiB，D记录保持原FP32 16KiB，E仍留consumer L0C，Ccorr和Y仍按原BF16位置舍入。

`state_epoch`为每consumer AIV独立128B对齐单写者递增标量，`d_epoch`为每head producer AIC独立128B对齐单写者标量。初始化同launch的两consumer AIV与producer AIC各归零，旧`SyncAll`后才读；任务仅单段，不跨task复用。state MTE3→S和D Fixpipe→S按实有事件确认后才bypass写，DSB只负责标量访存排序。consumer S4(j)完成后才发记录(j−1) FREE，已被D-ready(j)门控；D-ready只能在producer S3(j)完整state GM→L1读及MMAD/Fixpipe之后发布，故新读者也在FREE之前结束。producer仍仅覆盖record的P/Score/M-A/metadata，不覆盖State；下次consumer对同一State字段的写发生在j+4，递推必须先完成S3(j+1)，不存在跨四代未完成旧读。L1 producer借用现有Kplus/State区域，L0A8KiB、L0B32KiB、L0C短结果16KiB顺序复用S1资源；UB180KiB/每AIV不增。workspace新增每consumer AIV一条128B state flag、每pair一条128B D flag。

先构建并核对两份新 fused `.o`、host路由与真实BlockNum8；H4T16先直接FP64/精确checkpoint和死锁检查，再H4T128，最后固定八项。性能按同机同输入完整C64/改前P/C/候选逐项配对，若producer S1延迟或epoch同步抵消S3并行，撤回实验并归档数据。

## A2 实测与撤回决定

候选以`-j256`在私有A2 Ascend910B3/CANN9.2.0构建，wheel SHA256 `e14c7bf4e24ffc1a7513819c6a665d8bcb7331bbf16d7e9d83195d007ea0691f`，嵌入两份fused `.o` SHA256 `7567efeea3cf5113ce96b42bc42f1c86724d82db3ae677ae2bec1fba8035c674` / `c3faff12fca50f1bf648a9935541ef253c95a2fc86d1bb34c37c28e83c98d13a`。host私有标志`KDA_A3_C32_PC_PRODUCER_S3=1`只选择H4单段的T16K/T128K，BlockNum8；其他六项仍走原P/C。八项同输入BF16输出对已FP64核对checkpoint逐位相同、非有限0；两个改变的H4定长直接FP64归一化RMSE `0.004135899/0.004228325`，无非有限。

首次卡0批次在H4T128K改前P/C行后出现外部PID 230466，卡1批次在H4T16K默认单组行后出现另一开发任务PID 245611，严格占用脚本当即中止；受影响行和未成对的部分数据均作废。以下仅为重新核实空闲的**卡2**完整四路配对：`msprof --task-time=l0`，每路预热1、采样2，64个设备占用边界全部idle。C32每次一条融合kernel/launch，C64的Prepare+FwdH+Finalize三条Task Duration求和；各行同卡、同输入、同wheel/OPP。单位µs：

| Case | C64 | 默认单组 | P/C改前 | S3 producer | 候选/改前 | C64/候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 T16K 定长 | 2234.60 | 3648.24 | 2827.48 | 3470.27 | 1.2273 | 0.644 |
| H4 T128K 定长 | 19026.67 | 30401.09 | 22946.41 | 27941.27 | 1.2177 | 0.681 |
| H8 T16K 定长 | 2926.46 | 3739.23 | 2906.75 | 2879.97 | 0.9908 | 1.016 |
| H8 T128K 定长 | 23411.68 | 30288.76 | 23281.83 | 23025.08 | 0.9890 | 1.017 |
| H4 T16K 三段 | 1901.23 | 2280.69 | 1765.82 | 1799.74 | 1.0192 | 1.056 |
| H4 T128K 三段 | 16273.65 | 18892.59 | 14330.52 | 14292.82 | 0.9974 | 1.139 |
| H8 T16K 三段 | 2680.30 | 2809.33 | 2517.55 | 2525.90 | 1.0033 | 1.061 |
| H8 T128K 三段 | 21831.75 | 22647.62 | 19871.75 | 19865.36 | 0.9997 | 1.099 |

真正改变的H4两个定长项分别慢22.7%/21.8%，其他六项仅作未迁移路由与采样波动对照，八项均远低于1.8×。源码依赖图显示producer AIC从`S1(j)→S1(j+1)`被改为`S1(j)→等待state(j−1)→S3(j)→S1(j+1)`；它在另一个AIC上并行了S8a，却阻断下一轮Score/S2供给。这是根据代码和整体时间的瓶颈推断，不是生产stage纯busy trace。故撤回该opt-in，保留失败代码checkpoint。若继续投影并行，应保持原producer的S1跨chunk供给，单独的投影AIC或经过独立验证的score-ahead排程才可能成立，不能直接重试同一迁移。

卡2原始CSV/占用日志在私有`msprof-producer-s3-card2-fourroute/`，本地摘要为`outputs/chunk-kda-c32-design/producer-s3-card2-fourroute-summary.json`、`...-device_occupancy.jsonl`；两项直接FP64日志在`outputs/chunk-kda-c32-design/producer-s3-fp64/`。卡0/卡1中断原始日志保留但不进入上述表。
