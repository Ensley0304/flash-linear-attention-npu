# 预生成状态仿射矩阵：新的私有实验设计

规则V2，工作流03，独立自审；当前仅真实NPU因子CPU可行性，尚无完整NPU state-map前向或收益。
F/B/状态投影分量probe的20random首测及六组640job均已通过；它们不是完整前向。
默认G5仍保留。CP完整双摘要已实现但一项预取后的完整倍率仅1.19，不能靠其3.5%小收益
宣称1.8。此方案直接改变递推链，必须重新原CPU FP64/mixed，不要求逐位等同旧数学。

## 数学与契约

沿已在NPU验证的W/U生成：W=BF16(M BF16(beta*Kplus))，U=FP32(M BF16(beta*V))。
attention仍Y=BF16(U-W Hbf)、O=BF16(Qplus Hbf+A Y)，scale/gate/norm/输入工厂不变。
新增B=FP32(Kres^T BF16(U))、F=FP32(diag(gamma)-FP32(Kres^T W))，
状态改为Hnext=BF16(F Hbf+B)。F存BF16一种，或Fhi=BF16(F)、Flo=BF16(F-Fhi)两份。
dual版本Hnext=BF16((Fhi Hbf+Flo Hbf)+B)，两次MMAD在零初始化L0C上累计；
B由Vector加，不预装L0C任意初值。CPU map_float仅作误差上限参照，不声称A3原生FP32 Cube。

这是数值重排：不保留旧Y/Delta的所有舍入断点，F量化也改变逐key gamma。
不能从实数分配律推导精确等价；单BF16和dual必须分别测，双路保留精度/速度回退。
输入/输出/attrs遵循PROMPT，最终原始q/k/v/g/beta/A_log/dt_bias在线单launch。
先私有dense B1/H4或8/K=V128/32对齐，其他形状/varlen未实现前仍原G5。
原目标attention-only；辅助FP32末态strict mixed仍单独报告，未验收不宣称支持导出接口。

## 已有CPU证据（不是NPU精度或性能）

analyze_wu.py新增--variants map_bf16,map_dual,map_float，默认旧五种分析不变。
本窗口真实短/长H4因子：map_bf16原FP64 NRMSE约0.004166/0.004297，
map_dual约0.004148/0.004242，全部原mixed通过。
额外g-=8及非零初态也重新用原FP64/mixed，报告另列，不能替代目标case。
非零态初始化需BF16舍入；旧实验W/U对第一步gamma误用原FP32初态已修正，
新压力报告v2为准，旧v1不与零初态NPU baseline计算可比倍率/误差结论。

## 完整实现路径与生命周期

选择低阶AscendC，在已核A3/CANN9.3.0.P009上实现；不新增安装或改共享环境。
第一步分量probe上传真实NPU Kres/gamma及CPU由实因子计算的BF16 W/U，只验证新的F/B及
F H+B原语。它没有把CPU W/U叫作NPU W/U；上游NPU W/U已有独立640job证据，
最终FULL仍需真正在线生成并重新验收，分量不能替代端到端。
F/B的核心乘法均是原Delta相同M128/N128/K32几何，标准ND FP32 Fixpipe。
state乘法M128/N128/K128，L0A32KiB、L0B32KiB、L0C64KiB；dual分两次复用A，
前次MMAD读取真退休后才覆盖，FP32累计；B在Vector FP32相加后CAST_RINT为BF16。
新helper显式分配/释放事件，不复用裸event0，避免重现CP seed merge首错。
zero/random/basis非零态、符号/diag/布局、FP64 dot标准FP32累计误差界和BF16舍入逐uint8
都要证明。组件上传的因子仅诊断，绝不纳入最终性能。

完整原型从在线Prepare/S2接WU/F/B生成，所有产品在各head四槽record中，由当前producer唯一写。
H4先考虑16P+4H、H8沿12P+8H，总20组已验证常驻能力。比例是设计选择，性能须实测。
generation完成前不发布SolveEpoch；consumer先做state乘法/FIX并让AIV更新/写下一state，
再利用同一份旧H的L1/L0B做W H、Qplus H、Y与attention输出。
旧H最后一次Cube读完前不得覆盖其L1/L0B；GM state用前/当前record，FREE按最后读退休发布。
输出不能被遗漏或推到下一launch，启动/稳态/排空均在同一MIX内闭合。

不能把producer的F/B临时区与上一record仍活跃的state/输出alias。现有180KiB scratch可作
F FP32临时区（原Delta 64KiB），但Fhi/Flo/B/W/U须有独立不可覆盖的产品字段；
最终record字节数/metadata/flags/guard均由新的契约和driver共同冻结后再编码。
UB/L1复用要逐阶段证明，不能假定producer的StateUb空闲。gamma对角生成先做正确分量，
完整性能阶段必须审视每job标量逐元素成本，不能因一个未优化临时生成器就否决整体方案。

## 风险、计量和回退

可能将消费者D→correct→Y→Delta→state改为一或两次state MMAD+Add，缩短串行交接。
但额外producer β/W/U/F/B和更大的产品流量可能变成供给瓶颈；不从删除的组件数估计FULL收益。
先完整实现，再trace-off同chip/context/input G5及内部控制A/B/A、反向、完整C64三task逐调用和。
原八项fresh CPU/mixed、poison/finite、弱gate/非零态及最终ATK/公开适配缺一不可。
math变化不拿旧版本uint8作为唯一准入；布局/舍入未变的子组件仍严格逐uint8定位。
任一精度/同步/性能失败不切换cases.json，保留原G5及相应失败SHA；未实现范围明确回退。

当前probe布局：每job输入W/UBF16共16KiB，产品Fhi32KiB/Flo32KiB/B FP3264KiB，
诊断Ftemp/Fraw/Hproduct FP32各64KiB及Hnext BF1632KiB。每组L1=120KiB、L0A/B各32KiB、
L0C64KiB、UB132KiB，低于本目标已核资源界；有完整20组stride循环及旋转通知。
MapDot128显式拥有六类TPipe事件，dual先零初值MMAD、再同C累加，未做任意L0C初值搬运。
checker严格检查F对角/符号、hi/lo RNE和Hnext自身舍入逐uint8，以及K32/K128或K256
标准FP32 dot上界、poison/finite。产品全部真实写入，不以随机未初始化值通过。
probe对象SHA256=349175b0426c7111cc39edd5b9a7db082fecd6870b1d41a68c8cfcd00570253b。

单BF16/dual各自random/zero（含负零）/basis六组，每组640job，共3840个实际job，
覆盖同组32次复用及通知旋转；全部dot界、对角符号、RNE、poison/finite通过。
raw/source/object包SHA256=dbb84d21102f5b15b1582c10b48dc7fc5b0f521e3d79add705ba37ada78cd22d。
运行时ACL属性101/102/201在physical15实际返回20/20/40（status均0），
对应官方9.3 acl_rt.h的AICore/Cube/Vector数，已存round-04，未靠增加到24核作假设。

## 完整三阶段初版的设计（现已实现，结果见下节）

先做一个完整单launch、三phase版本便于隔离数学和consumer：在线PrepareAll生成全T因子，
20组在线生成全T W/U/F/B，再各head完成完整state+attention；三个phase都在计时内。
products必须由空GPU内存真实写入，不能把本probe的CPU W/U输入搬进FULL。
BF16模式产品可紧凑为Fhi32KiB/B64KiB/W8KiB/U FP3216KiB=120KiB/job；
dual另加Flo32KiB=152KiB/job。完整workspace/产品offset要独立契约，不复用component的128KiB布局。

consumer考虑复用已验证ConsumerL0Slots的D/E/output：L0C前64KiB放D/Y/E，后64KiB放
新的128x128状态乘积；L0A扩到64KiB，原D/E槽在低26KiB，新的F输入用高32KiB，
L0B保留旧H的32KiB及output Y槽。MapEvents与原slots分配事件合计不超过各类8个，需实核。
先用F H产生新state产品并通知Vector Add B/量化/写GM，同时Cube用旧H的L1快照做W H、
Qplus H及attention。GM新state不得破坏旧H的L1/L0B；Y ready须在state和Y两次MTE3真退休后，
让下一chunk读取新state。输出Y的L0B必须单独预载，不能用省掉的Delta MMAD暗中承担它。

完整初版若慢，不代表streaming方案无效；确认原CPU/mixed、产品dot与真实阶段成本后，
将同一generator/consumer接四槽流式P16H4/P12H8，严格证明generation/FREE闭环。
该三phase初版也不能被当作最终1.8目标已完成，最终仍要八项新鲜完整验收。

## 完整在线 NPU V2 / 矩阵累加 V3 / 低秩 V4

`chunk_kda_fwd_32_map_full.h` 和私有14参入口现已实现上述完整三阶段单MIX。
所有原始输入、Prepare、W/U/F/B、递推和输出都在一次launch内，products不是CPU上传。
V2的32/672 token边界及H4/T16384原模型均fresh原CPU FP64/mixed通过；原模型
NRMSE=0.00416574222。真实在线W/U/B/F抽样首8+末20job通过标准FP32 dot与BF16舍入界。
输出/末态对G5不同属数学变体，未冒称逐bit；strict FP32末态mixed仍辅助单列。

V1单chunk曾挂住，只终止本窗口已核PID，未重置卡/服务。实际SDK的TPipe在arch2201
AIC预占M_MTE1的0/1/2，ConsumerL0Slots另占5个，额外MapEvents原有第9次分配错误。
V2把状态乘法输入退休改用单独M_S事件，原slots预算正好8，功能恢复。不能从这一定位
推断其它新结构均无同步问题。

V2的同核诊断三阶段中位周期为32791/44132/172588，state+attention占约69%。
该trace对象额外同步，只用于阶段定位，未作Task加速比。V3将B存BF16，用I×B初始化
L0C后累加F×H，直接BF16 Fixpipe新态，省去Vector读取整个状态乘积并加B。
V3的672-token及H4短原模型fresh原精度、poison/finite通过，原模型NRMSE=0.00422659478；
在线产品审计通过。其墙钟约4.2ms只作诊断。同context V2/V3/V2 msprof采集出现foreign
PID落在±2秒保护窗，整次作废，没有可接受Task倍率。默认G5选择未变。

进一步的V4保留低秩：B=Kres^T BF16(U)，R=BF16(gamma H+B)，
Hnext=BF16(R−Kres^T BF16(W H))，attention仍为QH+A BF16(U−W H)。
省去F的物化与对角处理；新舍入必须独立验精度。CPU真实因子短/长/弱门控加非零初态
原mixed通过，NRMSE=0.00423541/0.00443237/0.00664956。完整NPU低秩入口已编译，
首次672-token poison失败，V4/V5诊断不能接受精度/性能结论；后续V6见下。
低秩consumer和生成器均完整实现，不是只做组件；尚未接四槽流式池。

原始结果、失败、对象/source SHA、作废profile原CSV与guard见`evidence/round-05-state-map-full`。
完整V1/V2/V3 source/object/profile包在本地outputs，SHA256为
`3b8e9f2b5f3987e3c189a3fd60da49b032d154a002fe41a56c2a884be736d4f2`。
最终八项、反向同场计量、流式实现与正式ATK仍未完成，goal保持active。

### 低秩 V6 已闭合完整模型精度和有效同场计量

V4单chunk原精度及对G5逐uint8通过，多chunk poison失败；真实在线产品审计通过，
差异从后续状态读取开始。V5仅补D cast→Y覆盖的Vector barrier仍失败。
V6仅增加TPipe分配的FIX_MTE2事件，在新态Fix后等待，保护下一chunk AIC的MTE2状态读。
原consumer的晚Y通知隐含了此依赖；低秩Y/D通知提前到状态Fix之前，不能沿用这个隐含保证。
FIX_M只保护M，AIV等待state-ready也不保护AIC自己的下一条MTE2。V6随后672token及H4短
模型fresh原CPU FP64/mixed、poison/finite通过，模型NRMSE=0.00423541463。
实际W/U/B的FP32 dot/BF16界及negative K逐uint8（含符号位）检查通过。

physical15同context矩阵累加V3/低秩V6/V3，trace-off Task中位为
4137.340/3617.020/4134.400µs，改善14.3%；PID guard通过。
完整C64三task逐调用和中位2408.940µs，C64/V6=0.666001，仍慢，不采用。
仅一个方向/一项，不是全八项目标验收。原始CSV、guard、装载库身份在round-05。
V6 trace仅诊断，三阶段中位31845.5/43638/110514 cycles；V3为31622/43233/136519。
producer阶段几乎没缩短，不能只从删除F乘法的数量推断供给吞吐。

V6完整source/object/profile/context包SHA256：
`b081ab25fff32012c1db85d27a7c90accd5d29139a0d0a92cc5af55a47c9e3e9`。
所有从entry引用到的本地项目源码bytes均与V6编译快照一致。额外归档的三个非依赖CP/repair
header与本地不同，回执明确记录，不把整个headers目录一概宣称为当前git快照。
V6精度所用旧validator从版本差异逆变换后SHA完全匹配报告516d1ca5...，单独保留；
性能版另加导入后连续2.1秒空闲观测，原±2秒foreign保护窗不变。

### 下一步完整流式实现的约束

不把较慢三阶段原型当作整个State-map方案失效。当前已知消费者和供给都需改进。
先接原四槽租约/FREE闭环，使Prepare/Solve/W/U/B在同一producer的流水中生成，
避免全T因子再次从GM读回以及重复metadata/负K转换。沿用原owned两AIV交替准备下一job，
当前owner解三角并做32行beta，保留另一AIV下一job预取，不能直接插入需要两AIV同时参与的
现有Generate调用而破坏owner协议。两条路径的20组全部init一次，之后不做全局逐job barrier。

先闭合P16H4/P12H8的完整在线入口，再据阶段成本决定value列分片；若分片，则每个producer
产品的FREE必须收齐所有消费band，H/输出列offset、B/U带stride读取及FIX_MTE2逐band独立。
不能用只实现半套的供给或消费者推断完整流水性能。准备阶段现在可能成为供给瓶颈，若重用
早期S2 batch，须以这个新瓶颈和真实FULL计量解释，不能重复旧的“Vector更快所以FULL更快”。
