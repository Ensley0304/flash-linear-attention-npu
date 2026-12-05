# W/U 等待与独立投影的顺序对照

这是完整 W/U+Gamma 的私有 opt-in V2，已完成H4 672/原短模型原精度与strict V1
输出/辅助态。有效Task V1/V2/V1=2128.660/2060.280/2130.500us，C64=2414.800us，
完整倍率1.172074，guard过。改善约3.3%仍慢于最好，不采用。证据round-15。
开关 `--wu-early-project` 默认关闭，必须同时使用 `--wu-gamma`。

V1 消费端首先等待 producer FIX_S 发布的完整 W/U ProductsReady，再计算
`D=W H`、`E=Qplus H` 和 `G=diag(BF16(gamma)) H`。其中 E/G 不依赖 W/U。
V2 只重排这三项：先取得原 FactorEpoch，计算 E；独立等 GammaEpoch 后计算 G；
再等同一个 ProductsReady、读取 W、计算 D并发原D-ready。AIV在D-ready之后才读取U，
所以它的U读仍由真实producer FIX_S保护，不能由FactorEpoch冒充产品就绪。

```
V1: ProductsReady -> D/FIX -> E -> Gamma/G -> Y-ready -> Delta/O
V2: FactorReady -> E -> GammaReady/G -> ProductsReady -> D/FIX -> Y-ready -> Delta/O
```

E 在L0C0..16KiB，D在32..48KiB，G在64..128KiB，彼此独立；每个实际点积内部
运算及BF16舍入位置不变。H在L0B保持不变。L0A E输入8..16KiB、Gamma32..64KiB、
W输入0..8KiB不重叠；晚读W不会覆盖仍在使用的E/Gamma输入。前一chunk末原有
FIX_MTE1/FIX_MTE2/M_MTE1完整退休仍保留，没有删除state-L1排斥。

Score-order0/1的原PcPrepareOwnedFactors在因素及metadata MTE3_S之后同时发布
FactorEpoch两个镜像，早期Q读沿用已经验证的保护。Gamma仍有自己packed写回后的
epoch。W读取前独立等ProductsReady；所有record最后读者闭合之后原Free发布才发生。
cu reset/初态/末态顺序不变，reset flag4仍在读H前收齐；Y-ready和末态flag5计数不变。

收益是假设：可用E/G覆盖部分生产W/U等待，但D-ready推迟也可能减少Vector Y的重叠。
没有各阶段就绪时间证据时，不能直接把这段Cube时间算成FULL收益。
首轮H4同batch/V128两份完整对象已编译；关闭新开关的late-control与V1对象逐字节
同SHA b971e9524ccce9763a0c75b8a7620f21772ee61db522b6af2e45e246785f0254。
early对象SHA b67654a0417522255e93a8cbc0ae898c58d48536a2363b110c7b411e161d1f91。

验证顺序：先完成V1 32/672/原短模型原FP64/mixed及真实W/U审计，再V2 672/完整短
原精度、poison/finite与strict V1输出/辅助态，最后同context late/early/late Task-only
与完整C64三task逐调用和。没有通过前不切换公开路由，也不外推长/三段cu或八项1.8。
