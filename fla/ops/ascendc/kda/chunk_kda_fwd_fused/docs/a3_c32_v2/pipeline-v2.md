# V2 依赖泳道说明

![依赖泳道图](pipeline-v2.svg)

此图不是设备timeline。横向仅分依赖窗口，不表示时长或所有DMA占用。Cj与Cj+1重复相同流程，C3完成后仍连续处理C4，没有group barrier。

- S3/S8a在旧state可用后执行，二者可复用L0B；S1可按输入就绪穿插，但同一Cube不能同时计算。
- S2只在owner=j%2的AIV执行完整求逆；图中偶数chunk示例owner=AIV0，奇数chunk交换两条S2泳道。
- S5必须等待S2的M、S4的C分别写GM并读入L1。
- S6产生完整Delta后才执行S7；S8b累加输出可与S7重叠，但其Cube计算不能与S6同时执行。
- 下一chunk的S3/S8a必须等待state完整UB→GM→L1→L0交接。
- S0(j+2)等S7(j)释放gamma，并等S2/S4完成beta引用；不再画成无条件提前。
- E保留L0C至S8b输出Fixpipe结束。E槽、GM字段、L1引用和UB槽分别释放；stage计算结束不代表全部DMA已完成。

可重叠不等于必能隐藏全部耗时；需要真实duration、flag协议和编译资源数据才能生成可执行时序。旧等宽时间格图已归档，不应与此版混用。
