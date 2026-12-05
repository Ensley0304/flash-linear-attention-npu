# PR1493 双摘要的 KDA BF16 实因子版本

方案规则V2，工作流03；独立自审。使用ascendc-operator-design整理完整契约，
用户已授权实现和实测。完整NPU原型V2已通过H4短/长dense原精度；
已得到V4对V2的一项有效配对FULL计量，增益约3.5%、C64倍率仅1.19，未采用。

## 契约与证据

目标保持PROMPT八项原输入/属性/CPU FP64/mixed，最终单MIX launch中包括全部在线Prepare、
摘要、seed合并和replay。原始q/k/v与g/beta/A_log/dt_bias入口不变，不上传预先因子。
先实现dense H4、K=V128、T正32倍数，初态0或可选FP32，输出BSND BF16。
H8、varlen及公开接口在对应实现和验收前仍走原G5，不把dense成功外推。
平台是已核实A3 Ascend910_9362、CANN9.3.0.P009，低阶AscendC Cube/Vector，
沿已编译/实测的slots、Bulk LOAD与ND Fixpipe，不引入CATLASS或额外launch。

源码证据：本树repair_prepare.h/repair_segment.h可复用完整在线因子与递推；
PR1493冻结dc30180的chunk_fwd_h_cp.h规定首段真seed1、仅中段F/G、末段只replay。
CPU analyze_cp.py用本窗口真实NPU29KiB因子和原D/Delta BF16选择，未替换CPU参考。
H4短、长六段均replay对顺序模拟逐bit一致，原mixed通过；长例顺序模拟与NPU有
NRMSE0.000266差，表明CPU不是bit-exact硬件仿真。弱gate g-=8额外压力下，
seed NRMSE约0.0062、replay对FP64约0.00594，仍通过原mixed，但并不逐位相同。
因此必须承认BF16非仿射误差，不能宣传精确代数等价。

## 阶段与数值

每chunk沿原链D=Kplus H、Ccorr=BF16(beta*(V-D))、Y=BF16(M Ccorr)、
Delta=Kres^T Y、H'=BF16(gamma H+Delta)，D/Delta桥按case准确选择。
首段用真初态完成输出并保留seed1；不算F0、不重放首段。
中间段G从0/真V开始，F从I/零V开始，均走实际BF16递推边界。
合并seed[s+1]=BF16(F[s] seed[s]+G[s])，乘法Cube FP32累计，加法Vector FP32，
后段从合并seed重放并产生真实attention输出。合并不是把U塞进L0C初值。
summary无输出时跳过Qplus/E、A/output矩阵链，F还跳过V的GM读取；
不能只抑制最终写而继续所有无用MMAD。

每phase仅H*(S-1)独立job。H4/S6=20组常驻；summary组g对应s=g/H、head=g%H，
replay对应s=g/H+1。首段summary一遍，中段两遍，最后段不summary。
每阶段全20组参加真实完成后的SyncAll，idle组也参加；不等待非resident组。
相同组的F/G串行复用scratch，事件全部消费并Release后才建立下一TPipe。

## 内存与同步设计

在线Prepare沿repair_prepare的20组调度，完整T因子GM[(chunk*H+head)*29KiB]。
Prepare完成全局barrier后只读，直到最后replay退休才可复用或释放。
每组原180KiB GM递推scratch、200KiB L1、26KiB L0A、56KiB L0B、128KiB L0C、
180KiB UB均来自已验证layout/slots静态断言，不把技能通用例子当本SoC资源事实。
F/G/seed各为BF16[MaxJobs,128,128]（每条32KiB），每条唯一组写入，后phase只读。
GM workspace布局必须由独立CP契约和driver共同冻结，禁止复用repair的checkpoint偏移。
输入/output/所有workspace不alias；量化BF16由明确CAST_RINT/对应Fixpipe完成。

merge每head一组，按四个M32/N128/K128切片计算F seed，L0A8KiB/L0B32KiB，
FP32 product[H,128,128]各64KiB；避免用26KiB L0A装32KiB完整F。
两个AIV各负责64行G+product和BF16 seed写回。ND→NZ、MTE2→MTE1→M→FIX、
FIX→AIV读取与MTE3→全局barrier都要真退休。跨组不以同核flag冒充全局可见性。
summary/replay leaf维持D→Ccorr→Y/Delta→state信用，最后一次state读/写退休后才结束。
identity仅本AIV独占64行初始化，Scalar SetValue后用S_V保护下一流水读取。

## 适用与回退

| 条件 | 当前行为 |
|---|---|
| 已验证原G5 cases.json | 继续保留最优实际路由 |
| CP dense H4/S6原型 | 仅私有entry，未验收前不启用 |
| H8、varlen、非32倍数或资源不满足 | 原路径；后续单独完整实现和验证 |
| CPU/NPU原mixed失败、poison不稳或同步失败 | 不采用候选，保留完整失败证据 |
| 弱gate | 不依靠shape或seed固定截断宣称正确；独立压力实测并列明范围 |

## 性能假设与验收

目标来自缩短每head串行长度，不是把计时外因子或多launch成本藏起来。
prepare barrier、两次摘要、merge barrier、replay与大因子GM流量都真实存在。
已有repair leaf没有G5全部future预取；初版很可能受此拖累，不能预宣称1.8×。
先实现完整算法并测trace-off FULL；用同组阶段端点定位成本，不跨核相减或相加作下界。
若慢，依据主要成本优化叶子/合并/供给，不能只实现半套便否决全部CP。

检查顺序：短边界与非零态/poison/有限值→原短dense CPU/mixed→长dense与弱gate→
同chip/context/input A/B/A及反向、逐调用完整C64三task和→H8/varlen完整适配→
八项fresh原CPU/mixed及正式ATK/实际路由。每个对象保存entry、源码snapshot与SHA。
任何skip-fp64、CPU模型、组件计时、wall或被foreign干扰的采集都不算最终达标证据。

## 当前实现、错误修复与下一变量

cp_contract.h冻结PrepareBytes=14900608、ScratchOffset同值、FOffset=18587008、
GOffset=20684160、SeedOffset=22781312、ProductOffset=24878464、FinalOffset=25402752。
V2 workspace=25927040B；V3起另留20*128B阶段端点，合计25929600B，其他偏移不变。
29KiB因子另按T/32*H实际分配，每次launch在线重算；未计时外预备。

V1六段×单chunk首测在seed merge报507015/L0A读写冲突，PC=entry+0x3d34。
保留源码/对象/plog。V2把merge的六类raw event0改为TPipe Alloc/Release事件，
其余数学不变，随后192/3072 token边界、原H4短/长dense全部通过poison、finite、
原CPU FP64/mixed；原两模型输出/末态均对G5逐uint8一致。
最后一次merge额外按FP64 dot及标准FP32累计误差界检查product，并逐uint8检查seed舍入。
原辅助FP32末态strict mixed依旧单列失败，不把attention通过说成导出接口已通过。
修复因果已由功能复测支持；没有进一步声称已证明底层raw event冲突的全部内部原因。

短/长wall约2.23/15.34ms仅诊断，首轮msprof因foreign落入完整计量窗±2s拒绝，
没有合法Task倍率或采用结论。V3单独编译阶段端点，仅在同核求Prepare/摘要/merge/replay
周期差，不跨核减、不包装为最终速度；经历A3外部EP16等待后已采回。

V4独立变量为下一chunk输入预取，KDA_CP_PREFETCH默认false，显式--prefetch启用policy2。
所有因子在Prepare阶段已完成；当前Delta真发布后，在HReady前将下一bank的Kplus/Qplus/Kres
搬L1并调用原G5 PreloadNextInputs占用独立AD/AE/AK L0槽。下一chunk只搬当前state，
真实LOAD完成由MTE1_M保护；当前AD/AE/AK最后读后才可预取，末chunk无多余缓存。
summary无输出时不预取Qplus/AE；Begin/End/Release保持原slots信用。未改任何数学边界，
但必须对V2逐uint8并fresh原CPU/mixed，再进行完整A/B/A，不以编译成功作收益证据。

CPU F完全归零诊断显示长例head0有BF16最小subnormal残留，head3也有未归零段；
因此没有仅凭强gate假定F很早为0，更没有实现固定长度截断或宣称该剪枝可获益。
V3真实NPU F已读回，短例最大值都非零；长例head0约4.59e-39、head3约9.18e-41，
head1/2为0。慢head有subnormal残留，未推进F必然早零的裁剪。

V3同核四阶段周期中位：短30991.5/47823/1440/25481，
长213429/352190/1440/188733（Prepare/summary/merge/replay）。摘要及replay约70%，
merge不是主要成本。这些周期仅定位，不转换为接受的Task倍率。
V3两模型输出/末态仍对G5逐uint8，skip-fp64为null，不新增精度通过宣称。

V4的96chunk/原短模型对V2输出/末态逐uint8、fresh原CPU/mixed通过。
physical15同context V2/V4/V2，五样本中位2093.120/2022.480/2094.380µs，
预取仅约3.5%；同一轮完整C64=2401.780µs，倍率1.18754，未达到目标，不采用。
PID guard已通过，仍未做反向或其他case，不把一项结果泛化。原G5正确性记录与
真正CP2计时baseline identity分开列明，解析器对两者均使用准确entry和block数。
