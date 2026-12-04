# B：同 head、分阶段 L0 槽位流水

实验底座268fde00；数学/输出延后一代9afa2b23。默认关闭的SlotPipeline策略，
独立于BulkCopy；本轮测原策略、A-only、A+B。只改consumer AIC；producer分工、
两AIV、物理组数、UB/GM布局和数值断点不变。不是双head；任务排空后才绑定下一任务。
此处保留实现前设计；最终分层结论和证据见 [results](l0-slot-pipeline-results-2026-12-04.md)。
B=SlotPipeline 开启时使用已验证的批量装载原语；本轮支持原版(false,false)、
A-only(true,false)、A+B(true,true)，不把B称作旧装载粒度。
两类AIC均声明扩大后的TBuf，只有consumer使用新地址/事件；producer计算不变。

## 依赖

```mermaid
flowchart LR
 P[Prepare factors] --> D[D=Kplus*state]
 S[BF16 state j] --> D
 D --> V[Ccorr=BF16 beta*V-D]
 M[Prepare M] --> Y[Y=BF16 M*Ccorr]
 V --> Y
 P --> K[Kres transpose load]
 K --> DL[FP32 Delta=Kres^T*Y]
 Y --> DL
 DL --> S7[FP32 update and BF16 state j+1]
 S7 --> N[D j+1]
 S --> E[E=Qplus*state j]
 P --> E
 E --> O[O=BF16 E+A*Y]
 Y --> O
 A[Prepare A] --> O
```

REPLAY_H无E/O分支，不能拿输出作为H内的独立工作。H可用窗口为：D MMAD期间
预装独立Kres；state等待期间预装真实ready的下一chunk Kplus。FULL另外有D MMAD
与E左输入装载、D Fixpipe与E MMAD、Delta Fixpipe与O MMAD的独立窗口。
同一M管的MMAD仍FIFO，下一D的state输入仍等完整StateReady；Y仍等完整Ccorr/M。

## 实际存储（范围为字节，KiB=1024）

A3目标CATLASS AtlasA2与实机SDK：L0A64KiB/L0B64KiB/L0C128KiB，L1512KiB，
每AIV UB192KiB。B分配A26KiB、B56KiB；C仍128KiB，L1仍200KiB、UB180KiB。

| 真实区间 | 内容/dtype/layout | 生产与最后读 | 释放/下次覆盖 |
| --- | --- | --- | --- |
| A[0,8K) | Kplus 32x128 BF16 L0A | MTE1；D MMAD最后读 | AFree[D] M→MTE1；可预装next Kplus |
| A[8K,16K) | Qplus 32x128 BF16 L0A | MTE1；E MMAD最后读 | AFree[E]；下一E载入前wait |
| A[16K,24K) | Kres^T 128x32 BF16 L0A | D期间MTE1；Delta MMAD最后读 | AFree[K]；下一Kres载入前wait |
| A[24K,26K) | M或A 32x32 BF16 L0A | MTE1；Y或O MMAD最后读 | AFree[Small]，两种角色串行消费 |
| B[0,32K) | state 128xV BF16 L0B（V64实际16K） | MTE1；FULL为E/H-only为D最后读 | BStateFree M→MTE1，next state载入前wait |
| B[32K,40K) | Ccorr 32xV BF16 L0B | MTE1；Y MMAD最后读 | 下次D前state链已证明前次Delta/Y完成 |
| B[40K,48K),[48K,56K) | Y两代32xV BF16 L0B | Y Fixpipe完成后MTE1；Delta和O最后读 | 新Y装入前的Y FIX→MTE1已保证同M管此前O完成 |
| C[0,16K),[16K,32K) | E两代FP32 NZ | E MMAD；O累加后Fixpipe最后读 | CFree[Ebank] FIX→M，下一E覆盖前wait |
| C[32K,48K) | D FP32 NZ | D MMAD；D→GM Fixpipe最后读 | CFree[D]，下一D MMAD前wait |
| C[48K,64K) | Y累加FP32 NZ | Y MMAD；Y→L1 BF16 Fixpipe最后读 | CFree[Y]，下一Y MMAD前wait |
| C[64K,128K) | Delta 128xV FP32 NZ | Delta MMAD；Delta→GM Fixpipe最后读 | CFree[Delta]，下一Delta MMAD前wait |

L1两代不变：Q/Kres/Kplus等48–96K，M96–100K、A100–104K，Ccorr104–120K，
Y120–136K，state136–200K；各自bank由原j%2决定。完整区间沿layout.h，不将GM
四槽称为L0双缓冲。Kplus/Kres首次由factor-ready约束；next因子沿原producer epoch
等待及MTE2搬运，绝不新增S2-before-D等待。A在M/A-ready后才进入L1；旧A/Y最后
消费者O(j-1)仍在覆写前完成其MTE1读取或保留于独立L0槽。

GM仍4x180K记录+metadata，state/D/Ccorr/Delta桥未改；因子只读回放仍全T唯一地址。
两AIV私有BF16 state常驻及FP32更新不变，没有A5直连假设或额外launch。

## 事件（实际AllocEventID，不手选数字）

* TPipe在DAV2201预留M_MTE1的0/1/2；本类再分配5个（4个A槽+BState），正好
  使用其余5个额度。没有旧consumer helper的硬编码事件与它共用；producer另核不变。
* MTE1_M：D/E/K/Small/YB-ready共5个；M_FIX：D/Y/Delta/O0/O1共5个；
  FIX_M：D/Y/Delta/E0/E1共5个。各event类型独立pool，均≤8。
* MTE2_MTE1一个用于已有GM→L1的真实完成；FIX_MTE1一个用于Y写L1完成后
  才允许任何后续L1读，FIX_MTE2一个防止未来L1写越过Y写入。均动态分配。
* BeginTask对输入free和Cfree各发1个初始credit；每次load消费一个Afree，最后
  MMAD读后补一个；每次C新生产消费Cfree，最后Fixpipe读完后补一个。E的credit
  从E生产一直保留到O(j)写出，不能在E MMAD结束时补。
* Kres load的ready在Delta消费；YB-ready在Delta消费，O以同M管FIFO及只读Y
  延续使用，不另消费同一个token。Kplus预装只消费D-free，实际D加载state后才
  发D-ready（MTE1 FIFO涵盖预装），避免跨chunk孤立ready。
* EndTask在最终O排空后等所有freecredit，并仅在任务边界PIPE_ALL；全部ready
  token已逐一消费。下一任务重新seed，内核尾ReleaseEventID；不留下跨task代际。

## 四chunk发射表（标明合法重叠，不代表已测成功）

| 时段 | H-only | FULL附加工作/最后消费者 |
| --- | --- | --- |
| j0启动 | Load Kplus/state→D MMAD；其M在途时Load Kres独立A槽 | 同时Load Qplus独立A槽；D Fixpipe→D-ready；E MMAD |
| j0中 | 等Ccorr/M→load M/Ccorr→Y MMAD→Y Fixpipe；严格等Y写L1→load YB→Delta MMAD/FIX | E留C；非lag O在Delta FIX期间装A并发O MMAD；输出FIX后按原位置发Delta-ready |
| j0尾 | Delta-ready后原next-factor ready/MTE2→预装Kplus1；与S7/state等待重叠 | lag不提前输出；YB0/E0/A0保留至O0 |
| j1 | 等完整state1后D1；Kres1在D1 M期间装；Y1→Delta1 | E1；Load A0并O0，读YB0/E0；新Y1用YB1；所有共享Small A由free保护 |
| j2 | 同前，Kplus2已预装，state2不可提前；YB0复用时O0已在先前M序列完成 | E0复用前等O0 Fixpipe完成；在Y2前发O1，保留E2/YB0 |
| j3排空 | D3/Kres3/Y3/Delta3；无next预取；真实S7/末态完成 | O2后最后O3排空，两个E bank都归还credit，再Drain |

独立在途不是“两个MMAD并行”：D M期间Kres/E的MTE1，D FIX期间E M，Delta FIX
期间O M，及state等待期间next Kplus的MTE1。H-only只有第一和最后两种输入窗口，
以及拆分完成等待后不再无理由排干独立队列的机会。收益上界仅为这些可覆盖装载和
完成区间，不把A-only的所有stage elapsed当可消失；先H-only实测再决定FULL。

## 与参考及旧失败的区别

C64高速H参考其InitBuffers/AllocEventID、M_MTE1输入free、M_FIX结果就绪及
FIX_M结果槽退休，不采用head-pair调度或W/U公式。A5 arch35参考同head内
启动/稳态/排空和多代最后读释放，不采用A5的L0C→UB/UB→L1能力。
独立fwdh-first只读参考相同事件模式，不迁入FP32 state或其数学。

旧state L0B复用只是一次少搬运、没有独立输入bank，收益混杂；这里state复用只是
更大Load/Issue/Store/Retire协议的一部分。旧Delta提前只动通知；本方案的Delta/O
具有真实不别名A输入、共享只读Y、不同C槽和M/FIX队列重叠。D不分半，state不分半。
最关键的directed-Y负例已纳入硬约束：**Y Fixpipe未完成前不允许任何后续MTE1
读取L1**，即使Kres地址不同。Kres提前装在D阶段，绝不重试Y FIX期间读Kres。

## 验证

先固定矩阵/唯一编码/随机BF16、2/3/5/9代复用的最小设备MIX probe，显式14参数
sync-base；验证MTE1与D GM Fixpipe及D MMAD并发、Y L1排他栅栏、E/Delta/O退休。
再真实短H、同输入逐位旧/A/B和非零初态；quartet仍零初态。动态分配event receipt
和实际对象的LOAD/MMAD/FIX/事件反汇编留存。

H8 long dense/H4 long dense/H8 long varlen先原/A/B/原配对warm2/repeat5，无trace
Task Duration。真正核心收益后才FULL八项直接FP64和完整C64对照。独立GM稀疏trace
记录issue与真实完成、槽/代际；插桩对输出/末态逐位核验，计时使用无trace对象。
当前文档为实现前设计；后续修订及每层完成状态写独立results，不将探针收益当整核。

## 未改动的其他存储与最后消费者

| 层/字节区间(KiB) | 内容与有效字节 | 生命周期/最后消费者 |
| --- | --- | --- |
| L1 [0,48) | producer score factors | 原S1，consumer不使用 |
| L1 [48,64)/[64,80)/[80,96) | Qplus/Kplus/Kres，各2×8KiB BF16 NZ | factor-ready及MTE2完成后载入；对应E/D/Delta的MTE1读完才可复用原bank |
| L1 [96,100)/[100,104) | M/A，各2×2KiB BF16 NZ | solve-ready后MTE2；Y/O的MTE1最后读，A保留至lag O |
| L1 [104,120)/[120,136) | Ccorr/Y，各2×8KiB BF16 NZ；V64每bank4KiB | Ccorr由两AIV写GM后汇合；Y由FIX写入，严格FIX→MTE1/MTE2后读取 |
| L1 [136,200) | state，2×32KiB BF16 NZ；V64每bank16KiB | StateReady后GM→L1；D/E的MTE1读，原跨chunk bank不变 |
| UB [0,32) | 每lane私有BF16 state，V128有效16KiB/V64有效8KiB | 跨chunk驻留，S7更新后BF16断点，写GM供AIC；B未改变 |
| UB [32,40)/[40,44) | 原V预取/metadata；有效字节随分片缩减 | 原S4/S7最后读，既有lane分工不变 |
| UB [44,112)/[112,180) | 两份68KiB原Work scratch | 原producer/consumer角色私有，B不增UB |
| GM 每record [0,48)/[48,52) | BF16因子/M-A | 原factor/solve epoch；最后读完成后原FREE协议 |
| GM [52,60)/[60,68) | BF16 Ccorr/FP32 score | Y输入搬入/求逆最后读，原协议 |
| GM [68,84)/[84,148)/[148,180) | FP32 D/Delta、BF16 state | D→S4、Delta→S7、state→下一D/E；整块真完成通知不提前 |
| GM 环外metadata | 四份1KiB及128B stride epoch | 原双lane完成与代际协议；任务边界初始化/drain不变 |

只读回放为每(seq,head,chunk)独立29KiB记录，不与上述可变ring别名。
FULL仍四record；H-only保留原idle producer组和相同consumer映射，不能将其作为所有重分核的下界。
