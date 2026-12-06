# H8 dense双V64、40-S0完整候选

方案设计规则版本：V2。私有完整前向实验，公开接口仍以原算子api.md为准。当前只允许原H8 dense两个模型；None初态、原输入与属性、attention-only计时。cd71冻结七对象不改。正式适配检查点独立在112b66f8，未安装/设备验收。本候选不进入正式路由，未完成八项验收前不晋升。

## 1. 目标

原H8 dense只有8条V128 state链，短/长完整median为1653.434/13244.395μs。新的完整结构使用4个score AIC、16个state AIC及40个独立S0 AIV，旨在缩短state链同时解除原B2控制仅8个S0 AIV的供给瓶颈。控制及观测的实际负结果见CONTROL-DESIGN.md；40-S0结构必须独立实测，不从控制外推收益。

两项仍用warm2/repeat5、trace-off、同chip/context/input正反配对，以及C64每call三个有序task先sum再median。初次边界32、672（21chunk、多次wrap）与短模型原FP64/mixed/poison/finite先过，再测短模型完整Task。没有新的预设倍率；负收益保留原逐case路由。

记H=8、C=T/32、B=2、Vb=64、S=8、P=4、W=40。job f=chunk*8+head。S0 worker w=2*group+lane处理f=w+40*n，因此head=w%8固定、chunk=w/8+5*n。score group p处理f=p+4*n，每核C*2个job。state ordinal c=group-4，head=c/2，band=c%2，严格按chunk递推。完整20MIX常驻，一次同步初始化；不存在超常驻核等待。T16384时4096个唯一因子任务、16*512个state-band任务，40个S0每核102或103个job，4个score各1024个job。

### 数值与参考

norm/gate/prefix/score/Solve全部调用原函数及原参数。每head/chunk一次在线生成全部因子、M/A及Gamma。新Corr为BF16[ BF16(-beta*Kplus) @ H + I32 @ BF16(beta*V) ]；前项32×128乘128×64，后项32×32乘32×64，FP32同槽累加后FIX为BF16 NZ。随后Y=BF16(M @ Corr)，Hnew=BF16(Gamma @ H + Kresᵀ @ Y)，O=BF16(Qplus @ H + A @ Y)。所有MMAD的FP32累加及BF16 FIX时机与H4 B2已测结构相同，但比原Native存在BF16(-beta*Kplus)、BF16(betaV)舍入差异，必须重新通过原CPU FP64/mixed，不能要求attention逐字节等旧算法或推断已有H4通过即可。

beta sigmoid、safe gate lower=-5、prefix及exp2继续原保护；norm epsilon=1e-6，inverse用原单块求解。禁止放宽比较器。额外FP32末态strict仍单列，不以attention通过宣称全接口支持。原八槽Native H8 B1实际因子控制独立编译、精度/与cd71位等后用于实际Kplus对照；它不是CPU预制因子。

## 2. Stage与资源

| Stage | 单元 | 输出/依赖 | 主要空间 |
| --- | --- | --- | --- |
| 初始化 | 全40 AIV | 每band零态、完整8槽epochs、I128零阵和I32；全核join | GM workspace、UB16KiB |
| Prepare | 40独立S0 AIV | 原raw输入→score/projection factors、beta/Gamma，在线-betaK/BV | UB188KiB+128B、唯一shared record |
| Score | 4 AIC | 等FactorOdd，三角score FP32；FIX真实退休后SolveOdd | L1 200KiB、L0A/B各32KiB、L0C128KiB |
| Solve | 同一S0 owner | 等SolveOdd，原Solve32→M/A，MTE3退休后SolveEven | 同一UB，GM M/A |
| State/Output | 16 AIC | 每head两个独立band共享因子，各自完整Corr/Y/H/O | L1 144KiB、L0A64/B56/C128KiB |

S0 UB半开区间（KiB）：[0,32) packed Gamma临时；[32,34) rows；[40,44) 两bank beta/Gamma metadata；[44,112)当前prepare/scale/solve临时；[112,180)原第二work bank；[180,188)固定Gamma Gather索引；[188,188+128B)固定beta Gather索引。Prepare和Solve串行复用work区，metadata与持久索引不重叠。ScaleCubeCorr输入rawV用32B单位srcStride=(8-1)*8=56，行宽128列；BV保存完整32×128，每band读取时srcDValue=128、dValue=64，不能当压紧64列。

state L1半开区间（KiB）：[0,8) -betaK；[8,16)Qplus；[16,24)Kres；[24,26)M；[26,28)A；[28,30)I32；[30,32)空；[32,36)BV后原位Corr NZ；[36,40)空；[40,44)Y NZ；[44,48)空；[48,80)Gamma NZ（off-diagonal只初始化一次，八个对角fractal每chunk更新）；[80,112)H0；[112,144)H1。64列H每份实际16KiB，保留原32KiB槽距。old/new交替，全L1 FIX_MTE1/FIX_MTE2原保护完整保留。

L0A：[0,8)-betaK、[8,16)Q、[16,24)Kres转置、[24,26)M、[26,28)A、[28,30)I32、[32,64)Gamma。L0B：[0,16)H、[32,36)BV/Corr、[40,44)Y；其余保留间隙。L0C：[0,8)E/O、[32,40)Corr/Y、[64,96)GammaH/Hnew，互不覆盖；下次C复用保留FIX_M保护。这里未提前E或GammaH，也未挪动任何GM/L1 DMA跨FIX保护。

GM字节账：

| 区域 | offset | bytes | 所有权 |
| --- | ---: | ---: | --- |
| 8head×8完整因子/metadata槽 | 0 | 11862016 | 每slot唯一S0 owner，score及两个band共同读 |
| 16独立consumer scratch | 11862016 | 2949120 | 每band独立；导出时真实末态快照 |
| FREE/Factor/Solve epochs | 14811136 | 115712 | NativeSlots8Layout真实地址 |
| Gamma epochs | 14926848 | 8192 | 原同scope代际，完整初始化 |
| 零I128+I32 | 14935040 | 34816 | 初始化后只读 |
| 合计 | 0 | 14969856 | T不增长 |

record沿用原180KiB字段：Qscore/Kscore±/Qplus/Kplus/Kres各8KiB，M/A共4KiB，BV8KiB，score8KiB，State位置packed Gamma4KiB，其余原保留区。head内8个record后才是8个1KiB metadata，不能按record+metadata交错。两个band只重复读因子、不重复Prepare。S0 GM raw输入每job一次，score读三8KiB因子；每band读Kplus/Qplus/Kres各8KiB、M/A4KiB、BV4KiB、Gamma4KiB，H递推驻L1，生产attention只写本band32×64 BF16输出。没有Corr AIV或中间D/Corr GM往返。所有factor/score/M/A GM桥均在单个FULL内部计价。

### 同步、自审与回退

每slot由NativeSlots8Layout定位，aivCount=32。初始化FREE所有32索引、Factor/Solve每head两索引、Gamma全部为0。worker先等该slot两个band的偶数FREE达到旧epoch，再Prepare；真实score因素MTE3退休后FactorOdd，BV/Gamma全部写入并退休后FactorEven。score只读独立Qscore/Kscore字段，不受随后Kplus原位-beta覆盖影响；score FIX_S退休后SolveOdd。owner Solve写完M/A且MTE3_S退休后SolveEven。state先等FactorEven，再等SolveEven并搬完Kres/M/A；其全部record读取经过MTE2_S真实退休后只发布自身偶数FREE。直到两个band全部FREE，后代S0才可复用。score已先于SolveEven完成，故FREE也覆盖其最后读取。

S0每次Prepare→Solve后才进入+5个chunk的下一job；不预等未来槽。+5小于8，不能套用H4 +10的lookahead假设。score每核只按自身f顺序，state每band只按chunk顺序。最后任务不再申请未来record；所有pipe排空。export=false无尾部全核barrier/状态快照，export=true诊断在真实末态FIX快照后全核join、band0的AIV1依次读两个band并scatter到head完整128×128 FP32；它只用于诊断，不扩大正式接口范围。

CPU检查直接include实际schedule和epoch地址头：7个长度×12种乱序调度共84次无死锁、唯一生成、所有band输出覆盖及双读者FREE检查；512个实际使用epoch地址不重叠/越界，workspace和stride核对通过。该CPU模型不证明真实设备DMA退休，后者由原事件与小例/多wrap/实际中间量/poison原精度继续检查。

设计自审：H8独立命名与guard，固定B2，完整40S0/4score/16state，未修改H4/B4实现。builder记录真实family，独立validator只扩geometry/工作区，输入工厂、CPU FP64、原mixed、poison、warm/repeat/C64顺序保持原代码；profile只切换该validator文件名，原±2秒守卫不变。依次32→672→16384原精度与真实K/BV/Gamma/I32审计，再短模型正反完整Task；局部收益才扩长模型及最终八项。任何失败保留原件、回退cd71，不修改原CPU或阈值。
