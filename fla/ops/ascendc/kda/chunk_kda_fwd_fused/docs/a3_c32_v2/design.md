# ChunkKda C32：910_93 前向融合设计

> 历史总体草案 checkpoint；2026-12-04 当前固定资源 V128 输出延后增量见
> [A5 对齐与生命周期审查](fixed-v128-lag-a5-alignment-2026-12-04.md) 和
> [本轮设计](pool-output-lag-design-2026-12-04.md)。9e982f0d/P12 是已验支线，
> 本轮主对照固定 H8 原 P8+C8/16MIX，不把加 producer 的收益计为核内对齐。
> 用户当前八项验收目标为相对 C64 完整前向至少1.8×；尚未达成。
> 下文早期资源/状态与测试记录不是最新生产版结论，按关联增量证据解读。

> **验收范围**：[四个固定性能 case](performance-cases.md)，每个 case 独立达到 C64 V2 完整前向耗时的 50% 以下。

> 方案设计规则版本：V2（本地 `03-方案设计.md` 的 R01—R21）
> 文档版本：V2，2026-12-01，设计评审稿
> 状态：结构选择已确认；空间/同步/CP/性能门禁尚未通过。本文不是现有 A5 的逐指令说明，也不是已实现算子的验收报告。

> 当前分支增量与主线差异核对见 [implementation-status.md](implementation-status.md)。Arch22 的 S0 局部子步骤与 S2 前代已开始编码并做隔离测试，但完整融合 kernel、CP 输出合同及四 case 精度/性能门禁未闭合，本设计仍不是可启用的完整 kernel。

> **实现采用的静态布局已按 [design-errata.md](design-errata.md) 修订。** 下文 S0/S1 四张 P 及 164 KiB GM/UB、168 KiB L1 表是原 V2 草案，不能直接按表编码；其它 stage 功能分界仍有效。

## 1. 目标

### 1.1 已确认的方案与边界

本方案使用 **C32**，对标现有 **C64** 前向调用。目标是相同有效输入和输出语义下，候选耗时不超过基线50%，即至少2×加速。不得将C64当成候选chunkSize。接口与输入域见[api.md](api.md)，测试与证据见[validation.md](validation.md)。

固定以下结构：

- Prepare=S0/S1/S2，FwdH=S3—S7，Finalize=S8a/S8b；原S9取消，功能分界不混入相邻阶段。
- **C32 完整前向只允许一次融合 kernel launch。** Prepare/FwdH/Finalize 和 S0—S8b 都是同一次 AIC/AIV 混合执行内部的逻辑划分；输入预处理、initial/final state 与最终输出布局也在这次 launch 内完成。不得将任一 stage 拆成独立 kernel，不得增加转置、输出适配或初始化 launch。局部 Vector 探针仅用于指令验证，不是热路径实现。
- state在UB以BF16双buffer保存，更新乘加使用FP32，更新后cast回BF16。每AIV的两份state共32KiB。
- 一个group包含四个连续chunk；group是展开和索引分组，不是barrier。group0收尾期间允许group1准备进入。
- 当前一个AIC与两个AIV协作处理一个head，不引入多head核内流水。
- 按整块stage依赖交接，不引入A5部分ΔS发布、部分state提前更新。S2是用户已接受的宏观Vector stage，可包含多个Vector步骤；不据此承诺910_93能复用A5 VF接口。
- 每层每类对象最多两代，不允许在存活期间移动UB/L1中的数据。UB、GM、L1分别管理FREE。
- 不修改现有公共ABI；保留CP路径的外部语义。当前全融合局部DAG不能自动替代带阶段间通信的CP调用链。

本分支已进入局部编码和隔离验证；完整单 launch 融合实现仍未完成。

### 1.2 模型case、基线及验收口径

正式模型为 B1、N∈{4,8}、S∈{16384,131072} 的四个组合，K=V128。完整登记见api.md及performance-cases.md；不再从PCP推导或再次缩小这些输入shape。CP通信语义另行核对。

首轮 C64 基线已在 Ascend910_9362 上按相同输入记录三段 kernel Task Duration，见 validation.md；CP 边界和候选实现仍未闭合，不能承诺目标可达。

性能判定采用同条件 `msprof op_summary` 的 `Task Duration(us)`。C64 基线的三个 kernel 逐次相加构成一次调用样本；C32 候选每次调用必须恰好一条融合 kernel 任务，若出现额外计算 kernel 即不满足本方案。CP 通信用另一项端到端指标报告，不能在候选删除通信后与保留通信的基线比较。预热/采样和命令详见 validation.md。

### 1.3 任务分配及可达性分析

定义 `CG=1` 为每工作项的head数。注意 **CG不是group4**：前者是head轴，后者是时间轴的四个chunk。

同一head存在state递推，故 `Nbase=B`，`Nwork=B*ceil(N/CG)`。工作项 `w` 映射 `b=w//N, hv=w%N, hk=hv`，无GVA。AIC按 `w=blockIdx; w<Nwork; w+=blockDim` 执行完整序列；两个AIV始终属于同一工作项。

代入B1/N4/CG1：Nwork=4，20或24个可用AIC均启动4组/8个AIV；N8时启动8组/16个AIV。每组一个head、一轮任务、无head尾部。CG=2/4会进一步减少工作组，当前不采用；核内多head不能自动解决整卡利用率。

|S|C32 chunks/head|group4/head|C64 chunks/head|
|---|---:|---:|---:|
|16384|512|128|256|
|131072|4096|1024|2048|

每个case的2×目标尚无实测支撑；H4和H8均有空闲核风险。C32减少求逆规模但将递推交接次数翻倍。

按矩阵乘2MNK FLOP计算，当前C32每chunk的Cube工作如下（不含Vector求逆）：S1两次=524288；S3=1048576；S5=262144；S6=1048576；S8a=1048576；S8b=262144，合计4194304 FLOP。C64同公式每chunk10485760 FLOP；按相同token数，C32 Cube总工作约为C64的80%，不能仅靠矩阵乘减少推导2×。BF16精度、同步、Vector求逆、启动和基线瓶颈才可能决定其余收益。

因此本稿可达性状态为 **待同口径基线和设备证据确认**。若CP与单head关键链构成瓶颈，正式实施前须重新评审融合边界或分核方案，不能将局部流水改善直接宣称2×。

### 1.4 参考来源与解释范围

- [PR833](https://github.com/flashserve/flash-linear-attention-npu/pull/833)当前工作流将Stage/资源/同步设计归入CANNBot03。本文参考其结构与本地规则；未执行外部CANNBot全流程、未声称workflow complete。
- 本地 `gdn-cp-main/docs/agents/03-方案设计.md` V2，以及 `reference/03-solution-design/complete-design-example.md` 的详设深度。示例头部标记V1，其章节/容量不能覆盖V2规则与910_93架构。
- A5源码快照 `b517e2cd`：`fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32_{vec,matmul}.h`，用于核对数学依赖、BF16 state和跨group组织。
- 该算子现有host注册只声明ascend950，不能据此宣称已有910_93支持。
- [官方L0C→L1 Fixpipe](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/Fixpipe_L0CToL1.md)支持A3；目标安装版本仍待确认。
- [官方2201/3510数据通路区别](https://asc.gitcode.com/api/SIMD-API/c_api/data_move_guide/overview/data_path.html)。910_93采用DAV_2201；名义L1=512KiB、UB=192KiB/AIV、L0A/B各64KiB、L0C128KiB，实际可用量需PlatformAscendC和框架预留确认。

## 2. Stage 0—8b完整详设

### 2.1 符号、数学边界与shape

以单个head的chunk j为逻辑计算单元，C=32、K=V=128，有效token数m≤32；所有地址单位除特别标注均为KiB，区间左闭右开。`@`是矩阵乘，`⊙`是广播逐元素乘。S表示输入序列长度；H_j表示进入chunk时的state，不把H与head数N混用。

设归一化后的输入为Q、Kmat∈R^(C×K)，Vmat∈R^(C×V)，beta∈R^C。门控激活得到每token每K通道的自然对数衰减ell，G_i=sum(t≤i)ell_t，gamma=exp(G_(m−1))。

```text
Qplus_i = scale * Q_i ⊙ exp(G_i)
Kplus_i = Kmat_i ⊙ exp(G_i)
Kminus_i = Kmat_i ⊙ exp(-G_i)
Kres_i = Kmat_i ⊙ exp(G_(m−1) - G_i)
B = Kplus @ Kminus^T
Araw = Qplus @ Kminus^T
L = tril(diag(beta) @ B, -1)
M = inverse(I + L)
A = tril(Araw, 0)
D = Kplus @ H_j
Ccorr = beta[:,None] ⊙ (Vmat - D)
Y = M @ Ccorr
Delta = Kres^T @ Y
H_(j+1) = gamma[:,None] ⊙ H_j + Delta
E = Qplus @ H_j
Z = A @ Y
O_j = E + Z
```

这里是实数域语义，BF16 cast位置见每stage；不能视为舍入等价证明。Q/K归一化的epsilon、raw gate激活、beta变换、exp/exp2转换及下界语义必须与唯一CPU标杆和调用路径冻结，不能将其他GDN公式替代。使用exp2时须显式将自然对数G乘log2(e)，不能混用底数。

**已证实阻塞项：** 现有 C32 路由允许 `lower_bound=-5`；若一个 chunk 内每步接近 -5，则末行 `-G` 接近 160，超过 FP32 `exp` 有限上界约 88.72。因此这里的独立 `Kminus=K*exp(-G)` 不能作为完整允许值域上的 S0 实现。正式实现需与 C64/CPU 标杆对齐，改为有界的按通道因子分解或其他等价稳定形式，随后重算 P、UB/L1/GM 预算与 S1 输入；不能直接照抄以下 S0/S1 静态地址。BF16 state 跨 4096 个 C32 chunk 的舍入传播也须单独验证。当前数值门禁未通过。

### 2.2 依赖总图与结果表

```mermaid
flowchart LR
 S0 --> S1 --> S2 --> S5
 S0 --> S3 --> S4 --> S5
 H[输入 state] --> S3
 S0 --> S8a
 H --> S8a
 S5 --> S6 --> S7
 H --> S7
 S0 -->|gamma| S7
 S2 --> S8b
 S5 --> S8b
 S8a -->|L0C 累加初值| S8b
 S8b --> O[Fixpipe 输出 O]
 S7 --> X[state 经 GM 到 L1]
 X --> Next[下一 chunk S3 / S8a]
 S7 -.->|metadata FREE| Future[后两代 S0]
```

S8b改为 `Oacc = E + A @ Y`，E在L0C累加，不再单独产生Z和S9。S8b必须等S8a；S6与S8b无结果依赖，但共享Cube。Fixpipe cast和写出是Cube结果交接，不另列Vector stage。

|stage|单元|结果/驻留|AIV映射|
|---|---|---|---|
|S0|V|四种P、beta/gamma|两个AIV按token各16行；完整beta复制到各自metadata|
|S1|C|B/Araw→GM|仅S2 owner接收完整score|
|S2|V|M/A→GM→L1|owner=j%2，单AIV完成完整32阶求逆|
|S3|C|D→GM→UB|每AIV16行|
|S4|V|Ccorr→GM→L1|每AIV16行|
|S5|C|Y→L1|无Vector步骤|
|S6|C|完整Delta→GM→UB|每AIV按K持64行|
|S7|V|新state BF16→GM→L1|每AIV按K持64行|
|S8a|C|E FP32驻L0C|无Vector步骤|
|S8b|C|在E上累加局部项，最终O→GM|无S9|

这是参考A5后的设计选择，不是照搬A5指令。S2 owner与工作流R01双半片映射、E留L0C与R07默认L1驻留存在明确偏离；本版将它们列为专项设计例外，不能标记R01/R07原样满足。S2仍沿用用户允许的多步宏观Vector stage例外。

### 2.3 公共空间、地址与所有权

#### L1固定布局

记代际bank b=j%2。表中a为区间起点，s为单份大小，具体bank区间为 `[a+b*s,a+(b+1)*s)`；均为BF16 NZ兼容布局，数据生命周期内地址不移动。

|L1区间|对象×份数|单份大小|最后消费者|
|---|---|---:|---|
|[0,16)|Qplus×2|8|S1/S8a输入读取|
|[16,32)|Kplus×2|8|S1/S3输入读取|
|[32,48)|Kminus×2|8|S1输入读取|
|[48,64)|Kres×2|8|S6输入读取|
|[64,68)|M×2|2|S5输入读取|
|[68,72)|A×2|2|S8b输入读取|
|[72,88)|Ccorr×2|8|S5输入读取|
|[88,104)|Y×2|8|S6/S8b全部输入读取|
|[104,168)|state×2|32|该版本S3/S8a全部读取|
|[168,512)|空闲候选区|344|不自动分配第三代|

额外物理转置副本必须显式预算，优先用L1→L0转置加载。上述shape均为16倍数，矩阵主体无需尾维扩展；实际API对齐要求仍需复核。L1保留M/A的第一遍GM读取，不能省略Vector结果的必经交接。

#### 每AIV UB布局

每AIV独立192KiB，state按K各64行，S0/S4按token各16行，S2由owner处理完整chunk。所有地址单位KiB、左闭右开。

|区间|对象|生命周期|
|---|---|---|
|[0,32)|BF16 state两份，每份16|S7旧state读完且相关MTE3结束后释放对应版本|
|[32,40)|V两份，每份4|首次读取→S4末次使用|
|[40,44)|metadata两份，每份2|S0写入→S2/S4读beta且S7读gamma均结束|
|[44,104)|工作槽0，60|本槽全部DMA和Vector使用完成|
|[104,164)|工作槽1，60|同上|
|[164,192)|连续余量28|框架/API预留待确认；不增加第三代|

metadata bank=j%2；每AIV的2KiB内固定beta FP32[0,128)字节、完整gamma FP32[128,640)、其余控制预留。两个AIV对完整beta作一致计算，明确登记这128B原始输入的重复读取；gamma由完整gate前缀得到。S2 owner直接使用本地完整beta。

工作槽以FREE分配，地址u=44+60*w。所有相对区间无位置搬移：

|stage|槽内区间（KiB）|峰值目标|
|---|---|---:|
|S0|Q/K半片[0,8)，完整gate[8,24)，四输出[24,40)，FP32临时[40,56)，小量[56,57)|57|
|S2 owner|完整score[0,8)，L/M/保留工作矩阵[8,24)，BF16 M/A[24,28)，归约临时[28,36)|36|
|S4|D[0,8)，Ccorr[8,12)，临时[12,28)|28|
|S7|Delta[0,32)，FP32更新临时[32,48)|48|

164KiB是固定预留最高地址，不是编译实测峰值。S2非owner不持有本chunk score，不执行重复求逆，可执行其他就绪任务，但两代metadata与工作槽仍须独立检查。

**两代约束明确采用等待，不增加GM metadata中转：** S0(j+2)须等两AIV的metadata(j) FREE，其中gamma最后消费是S7(j)。LOAD与S0分开；LOAD也占用工作槽，优先保留能执行S4/S7的槽。不得把后续预取填满两个槽再等必须使用同槽的递推任务。

#### L0固定布局

|空间|区间KiB|用途与释放|
|---|---|---|
|L0A|[0,8)、[8,16)|两个左操作数槽；MMAD末次读取后释放|
|L0B|[0,32)、[32,64)|两个右操作数槽；允许跨stage保留state或Y，见下文|
|L0C|[0,16)、[16,32)|E/Oacc两代；S8a写入，S8b原位累加，最终Fixpipe完成才释放|
|L0C|[32,48)、[48,64)|两个短结果槽，分别可存D/Y16或一对score8；Fixpipe完成释放|
|L0C|[64,128)|完整Delta单槽64；Fixpipe写GM完成即释放，不等S7计算|

总L0C128KiB；Delta仅一份，符合“最多两份”。由于下一chunk S6必须等待当前S7和下一S3/S4/S5，单Delta不会阻塞连续Delta生产。短结果不足时等待，不借用未释放的E槽。不依赖存活数据迁移。布局地址及NZ尺寸、Fixpipe对齐须目标编译验证。

L0B输入复用采用引用计数：state第一次装入后同时服务S3/S8a；两者读完释放，最多32KiB。Y8KiB服务S6/S8b，只在二者右操作数物理布局兼容且最后读取确认后释放。S1还需要另一槽，因此state与Y不能同时占满两槽再等待S1；先完成旧state的两个消费者，必要时放弃L0保留、从仍驻L1的输入重载。该回退不增加GM读。stage公式保持独立，复用不承诺任何stage强制提前。

#### GM workspace记录布局

每head两record，每record164KiB，字段均256B对齐。`base=workspace+((b*N+hv)*2+j%2)*164*1024`，uint64地址；字段独立FREE。

|字段|区间KiB|大小|交接|
|---|---|---:|---|
|P|[0,32)|32|S0两AIV→AIC；四子字段各8|
|MA|[32,36)|4|S2单owner→AIC；M/A各2|
|Ccorr|[36,44)|8|S4两AIV→AIC|
|score|[44,52)|8|S1→唯一S2 owner|
|D|[52,68)|16|S3→两AIV|
|Delta|[68,132)|64|S6→两AIV|
|state|[132,164)|32|S7两AIV→AIC|

删除E、Z和备用meta字段。H4 workspace1312KiB，H8为2624KiB，不含系统workspace、输出和CP缓冲。GM字段读完后释放；UB结果仍存活不延长GM副本生命。初始state转换与最终FP32 state输出保持原接口契约。

### 2.4 Stage 0：Vector，输入准备

输入Q/K/V和门控定义来自api.md。Q/K按token半片归一化，按2.1构造四种Cube输入；FP32进行激活、cumsum、exp、归一化，再cast BF16。每AIV输出16×128的四份矩阵，写P字段各自token区间。V推迟到S4前读取，不让S0无谓长期占V槽。

使用S0工作槽区间，beta/gamma写固定元数据区；未释放metadata bank时不能执行S0。P写GM完成后，工作槽FREE；AIC可以分别读取就绪且目的L1 FREE的字段。S0前置是输入、工作槽及元数据槽就绪，无state依赖。

gate完整chunk的读入和cumsum涉及跨token半片。候选为两个AIV各读取完整gate，计算自己输出需要的前缀；这产生一次跨AIV冗余读取和部分重复计算，须作为R10/R16例外评审。不能假称两个独立半片前缀天然相同。尾chunk以有效m计算gamma，padding不参与归一化或exp风险运算。

### 2.5 Stage 1：Cube，KK/QK得分

`B=Kplus[C,K] @ Kminus[C,K]^T`，`Araw=Qplus[C,K] @ Kminus[C,K]^T`。操作数BF16，累加FP32；L1引用[0,48)各自bank，L0A/B按前节owner分配；转置由加载布局表达。两次GEMM内部串行，无相互结果依赖。

Fixpipe将两张32² FP32结果各4KiB写score字段；唯一owner AIV在score READY且工作槽FREE后搬入完整8KiB到UB，不直接L0C→UB。输入最后读取后分别释放对应L1引用，但Kplus/Qplus还被S3/S8a使用时不能释放整个对象。

### 2.6 Stage 2：Vector，完整mask及三角逆

owner=j%2，一次读入完整B/Araw（8KiB），不再让两个AIV各自计算半逆。owner从自己的metadata读完整beta，构造FP32严格下三角L和A。每个head使用相同映射；跨group继续按绝对chunk编号轮换。

正确性基准算法为单位下三角前代：初始化M=I，对i=0..31，计算 `M[i,:]=e_i-sum(k<i,L[i,k]*M[k,:])`。sum是Vector广播、乘加、归约，不调用Cube；每行依赖先前完整行。L/M各4KiB，原score8KiB、额外两工作矩阵8KiB、输出4KiB、临时8KiB合计36KiB。一次装入完整输入，内部多步Vector运算；没有跨AIV中间求逆交换，也没有分pass重读GM。

此算法用于闭合正确性与空间；正式优化可将其替换为已验证的A5分块向量求逆移植，但不得未经等价、临时量和性能验证就假设A5耗时。前代可能较慢，列入性能门禁。

输出M/A cast BF16写MA；仅owner发布MA_READY，AIC不能等待不存在的第二份READY。写完释放工作槽，beta引用结束；metadata整bank仍等S4及S7。另一AIV可执行独立任务。尾部不存在的chunk不产生owner任务或等待。

### 2.7 Stage 3：Cube，输入state投影

`D=Kplus[C,K] @ H_j[K,V]`，BF16操作数、FP32累加。L1 Kplus[16,32)和state[104,168)选择对应版本；输出D16KiB经GM到UB。S3必须等待上一chunk S7的state发布，或启动initial state就绪。它不依赖当前S1/S2。

AIC输入L0最大左8KiB/右32KiB，结果16KiB使用L0C短结果槽。D两个AIV分别搬16×128 FP32=8KiB到S4工作槽；完整结果READY不等于两个AIV已读取完成，GM FREE需等待两者。

### 2.8 Stage 4：Vector，修正输入

`Ccorr=beta[:,None]⊙(Vmat-D)`，FP32运算，输出BF16。每AIV读取自己的V一次到V驻留bank，D在工作槽[0,8)，输出[8,12)，临时[12,28)。beta由S0对应代际驻留区读取。

两AIV完成Ccorr写GM后发布完整C READY；AIC读入L1[72,88)相应bank。S4结束后V可FREE；beta解除S4引用，但metadata整bank仍须等S2的beta及S7的gamma引用结束。工作槽需额外等待Ccorr MTE3读完。

### 2.9 Stage 5：Cube，计算Y并片上驻留

`Y=M[C,C] @ Ccorr[C,V]`，BF16输入、FP32累加，Fixpipe cast BF16写L1 Y[88,104)。M在[64,68)、Ccorr在[72,88)，输入就绪必须同时满足，但两路GM→L1之间无数学依赖。

本版仍按组合S5输入装载，不提前占用独立L0A；图中两路搬运可合组展示，不表示同一MTE2同时执行。M、Ccorr末次输入读取后分别FREE。Y直到S6/S8b全部读完才FREE，不经GM。

### 2.10 Stage 6：Cube，state增量

`Delta=Kres[C,K]^T @ Y[C,V]`，BF16输入、FP32输出128×128。使用L1 Kres[48,64)、Y[88,104)，完整Delta64KiB写GM。两个AIV按K各读64×128 FP32=32KiB到S7工作槽。

本版不按value tile提前发布Delta；必须完整GM结果就绪后接收、完整S7执行。Kres末次读取后FREE；Y仍可能由S8b读取，不能过早覆盖。

### 2.11 Stage 7：Vector，更新state

`H_next_f32=gamma[:,None]⊙float(H_j)+Delta`，每AIV更新64×128；FP32乘加后cast BF16到另一个state bank。旧state在固定[0,32)中按版本访问，Delta用工作槽[0,32)，临时[32,48)。更新前等待新state槽FREE；更新后，旧state Vector引用及gamma元数据引用结束。

新BF16 state经两AIV写GM→AIC读L1完成，才允许下一S3/S8a。不能仅凭S7计算结束发出L1 READY。若上一chunk的S8a仍读某个旧L1 state，它的引用必须先结束才允许覆盖该L1 bank。

初始state GM FP32转BF16会引入舍入；final state BF16转FP32不会恢复丢失精度。首次输入及最终输出必须按相同基线契约验证。

### 2.12 Stage 8a：Cube，历史项驻L0C

`E=Qplus[C,K] @ H_j[K,V]`，BF16输入、FP32累加，写L0C `[16*b,16*(b+1))`，b=j%2。只等S0、旧state和E槽FREE，不等S5/S7。旧state与S3共用L0B时，两个消费者完成后释放L0B引用；L1旧state按相同消费者计数。

E不Fixpipe到GM，也不进UB。记录E_READY(j)给S8b；不得在S8b前清零该L0C累加区。不让远期S8a挤占当前S5/S6已就绪的Cube执行机会。

### 2.13 Stage 8b：Cube，累加局部项并输出

`Oacc=E + A[C,C] @ Y[C,V]`，BF16乘数、FP32累加。输入来自S8a/S2/S5；使能累加、不初始化覆盖E。A/Y位于L1原bank，可复用S6的L0B Y。优先S6推进state；S8b可与S7在不同单元重叠。

最终Fixpipe从E所在L0C按接口布局转换BF16写O，完成后E槽FREE。scale已包含Qplus，不重复缩放。Fixpipe 必须在本次融合 launch 内直接覆盖实际输出 stride；若目标 API 无法实现所需布局，本候选在该布局下不能启用，不得以额外转置 kernel 规避。

### 2.14 原Stage 9：取消

不再执行Vector E+Z，不保留E/Z GM或UB区。数学仍为O=E+A@Y，但MMAD累加顺序与原独立求Z再Vector相加不保证逐位等价，增加专门精度对照。初始、尾部、最终state行为不变。

### 2.15 搬运汇总

每chunk全head、两AIV合计，排除原始输入/输出、初始化、末state、CP和对齐开销：

|对象|GM写KiB|GM读KiB|保留位置|
|---|---:|---:|---|
|P|32|32|L1多消费者|
|MA|4|4|L1至S5/S8b|
|Ccorr|8|8|L1至S5|
|score|8|8|仅S2 owner UB|
|D|16|16|UB至S4|
|Delta|64|64|UB至S7|
|state|32|32|UB/L1分别维护|
|Y|0|0|L1至S6/S8b|
|E/Oacc|0|0|L0C至最终输出|
|总计|164|164|328KiB/chunk|

相对V1的392减少64KiB/chunk；Y留L1额外相对落GM方案节省16KiB，不能再次计入此次64。原始gate/beta重复读取另计。L0B复用节省的是L1→L0，不计成HBM收益。四case核心逻辑中转：H4/T16K=656MiB，H8/T16K=1312MiB，H4/T128K=5248MiB，H8/T128K=10496MiB。L2命中与实际事务需实测。

### 2.16 同步与连续调度

|逻辑资源|数量/初态|释放与通知|
|---|---|---|
|UB work|每AIV两槽/FREE|全部V/MTE2/MTE3结束|
|state/V/meta|每AIV每类两代|分别等待末次读；meta包含S2/S4/S7引用|
|GM字段|7字段×2/head/FREE|MA单owner发布；P/C/state两AIV发布；score单owner消费；D/Delta两AIV消费|
|L1对象|9类×2/FREE，初始state例外|全部消费者MTE1结束|
|L0A/B|各2/FREE|全部MMAD输入读取结束|
|L0C E|2/FREE|S8b最终Fixpipe结束|
|L0C short|2/FREE|结果Fixpipe结束|
|L0C Delta|1/FREE|Delta Fixpipe写GM结束|

这些是逻辑引用而非独占硬件flag。实际event编号、复用和配额尚待目标平台核对，不能声称硬件同步验证通过。

```text
初始化所有FREE；初始state在UB/L1准备完，发布state_READY(0)。
循环跨group执行；group边界不加barrier。
  发射前检查全部输入READY及输出FREE；不带锁等待同槽生产者。
  S0(j): 等两AIV meta(j%2) FREE以及各自work可用；
         写P到GM，两分片完成才供AIC读L1；meta留UB。
  S1(j): 写score；仅owner=j%2读入并执行S2。
  S2(j): 单owner写完整MA，发布一次READY；无第二AIV等待。
  S3/S8a: 等state(j)；尽量共用L0B，E保留L0C。
  S4: 两AIV写C；S5等待完整C和MA到L1。
  S5: Y经Fixpipe到L1；供S6/S8b使用。
  S6: 完整Delta到GM；两AIV读UB；释放Delta GM/短寿命L0C。
  S7: 更新双buffer state；释放gamma引用；满足S2/S4引用后meta FREE。
      state经GM完整读入L1后，下一S3/S8a READY。
  S8b: 等E/A/Y；L0C累加、Fixpipe最终输出，释放E。
  后续S0仅在metadata FREE后启动；预取不得用尽递推必需work槽。
  优先递推已就绪工作，其次释放阻塞槽的消费者，再发射远期Prepare。
尾部排完有效输出/final_state；不存在的chunk不发布、不等待。
```

LOAD距离上限不能替代生命周期证明。保守首版只在可立即接S0或不占递推所需槽时预取下一chunk；不保留两个远期LOAD锁死工作槽。MA owner局部就绪不代表另一AIV的无关任务必须同步。

### 2.17 新版依赖泳道图与限制

见[新版依赖泳道图](pipeline-v2.svg)及[阶段依赖说明](pipeline-v2.md)。图表示可重叠窗口和必须等待，不按等宽格估算时间。旧等宽图与 drawio 保留在原设计输出目录的 history-v1 中，未归档进本开发分支；旧生成器的通过结果不适用于 V2。

可重叠：S6/S8b所在Cube阶段与后续Prepare Vector，但S0(j+2)必须等S7(j)释放meta；S8b(j)与S7(j)可重叠；一个AIV的S2与另一AIV独立工作可重叠。不可重叠：同一Cube上的任何两次GEMM；未等state交接的下一S3；未释放L0C E槽的后两代S8a。

保持完整Delta再S7、不加第三代、不改变CP边界。此版消除了E/Z中转，补齐metadata和S2逻辑分工；没有证明全流水无死锁或2×性能达标。

### 2.18 数值、规则例外与进入实现门禁

四个正式case均32对齐；其他tail、空序列、varlen走既有回退，未确认的接口不静默支持。gate激活、epsilon、beta处理和exp(-G)溢出边界必须与标杆冻结。BF16 state长序列漂移、S2求逆误差、L0C改变累加顺序分别验证。

V2闭合了算法层面的S2映射、metadata两代等待、E固定地址及GM字节预算；尚缺目标编译与全部异步交错验证。R01的S2单owner、R07的E留L0C、R12的多步Vector以及S0 gate/beta重复读取均显式列为设计例外，不宣称严格逐条满足原工作流。其余双代、无存活数据搬移、同head策略一致约束保持。

进入实现前仍须确认：实际CANN和可用空间/事件配额；输出Fixpipe布局；CP调用边界；数值域和精度合同；四case同口径基线与关键路径下界。参考源码为b517e2cd的arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32_matmul.h中历史项及iter_out累加、chunk_kda_fwd_32_vec.h中完整chunk求逆。A5实现事实与本版A3选择不能混同。

修改记录：V1见history-v1；V2取消E/Z GM与S9，S2单owner，meta严格两代，L0C固定分区、L0B多消费者复用，更新四case与预算。未修改kernel、host或公共ABI。
