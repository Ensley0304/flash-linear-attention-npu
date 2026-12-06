# Cube内生成Corr，40 AIV完整在线供给

动机：H8 cu现完整最好约1.71×；单纯32S0的dense完整版本2565us，慢于1843us原Native。不是静态否决独立供给，但FIX_S+GM Dready与CorrReady往返是新增成本，需测试能实际删除该往返的新数值链。此设计不是旧W/U产品路线：不生成M@Kplus或M@V，仅在原D的位置增加一个32x32x128单位矩阵乘法。

S0按原beta FP32逐行产生`Kneg=BF16(-beta*BF16(Kplus))`和`BV=BF16(beta*V)`，完整原norm/gate/score/solve/Gamma不变。ScoreReady仍两半score真实退休后发布，FactorEven推迟到Kneg/BV全部MTE3_S。BV写原factor record尚未使用的Ccorr区，额外输出始终原始V在线计算。

原consumer改为`Cfp32=(-beta*Kplus)@H`，随后`Cfp32 += I32@BV`，一次BF16 FIX到原L1 Corr位置，再原`Y=BF16(M@Corr)`、Gamma/Delta/H/O。单位I32在线初始化一次（全局起始barrier前），L1/L0A驻留；没有D GM写、Corr AIV、Dready/CorrReady标量发布/轮询。40个AV全部做真实S0，最多两job机会前看；4score/16state AIC沿原cu并行。原模型全部T/head/seq输出，H仍L1驻留，export=false无末态barrier。

此链改变beta乘法的位置与BF16舍入，不要求严格等旧Native。必须重新跑固定原输入与原CPU FP64/mixed attention，poison/finite，224/672/原16384，审计实际Gamma和Kneg/BV；辅助末态旧strict单列。弱gate/非零初态另列，原型仍只零初态目标属性，其他回退。全实现后才判断整体，不能凭省一次往返外推速度。

保留原24task四槽/16scratch及4096B旧ready保留区，I32加在其后2048B，workspace=20880896bytes。consumer L1在原空闲[28,30)KiB驻留I32，L0A相同空闲段驻留；BV临时L1[32,40)KiB在完整MTE1读取后复用为Corr。D/Corr L0C在[32,48)KiB，E在[0,16)，Gamma/Delta在[64,128)，互不混写。Corr FIX真退休后才能加载Y右操作数并复用L0C；record Free仍最后MTE2_S，原hardware事件不凭标量语句顺序推断。

Dense H8扩展单独保留完整入口：复用已验Dense初始化/单seq末态导出，8task四槽、8state/12score AIC、全部40S0 AV，job为f%8、f/8。原2048B ready保留区后追加I32 2048B，没有cu读取或seq重放；全部真实T输出。用同输入实际Native dense槽审计Kneg/BV，重新过原CPU FP64/mixed和完整同卡Task。不能把cu的精度或速度外推为dense实测。

## 完整实际结果

H8 cu短/长均已原CPU FP64/mixed attention、poison/finite、实际beta-K/V/Gamma/I32过，原PID守卫正反通过。短完整倍率1.8306–1.8348（round-37），长1.8198–1.8219（round-40）。这两项与H4双流的两项一起构成4/8候选重复1.8，不是最终八项/正式路由/ATK验收。

H8 dense完整32/672/16384同样原精度及实际产物过，但1748–1751us稍慢于同轮Native ginput1735–1738us，不采用，见round-38。单位阵、BF16舍入及全部输出均已完整实现后实测，不以局部组件替代结论。
