# 双 head 交错的完整驻留流水

下一主要结构变量，尚未实现或宣称速度。保留已经通过的V6 packed-Gamma/Y-full
单head路径为私有对照；V7逐行V批搬没有净收益，V8首轮Task被foreign guard拒绝。
V6单方向原完整C64/C32=1.655374，仍未到八项1.8目标。

H8用P16/C4，每consumer轮流服务两个真实head；H4可P18/C2。producer的原始输入、
Prepare、Score、Solve、packed Gamma和四槽协议仍全部在线。每head独立slot/epoch和
180KiB consumer scratch，最后读者闭合后才释放，不把两个head共用一个epoch。

每consumer对一个chunk先投影head0、head1，再分别完成两个head的Y/状态/输出：

```
D0/E0 -> D1/E1 -> Gamma0 H0 + Y0/Delta0/O0 -> Gamma1 H1 + Y1/Delta1/O1
```

D1可以覆盖Vector Corr0；Gamma1等可覆盖Corr1。两条H链相互独立，每个head的chunk
顺序不变。增加producer数量和隐藏真实Corr往返是收益假设，不能从组件重叠直接算收益。
每head的H会在投影和Gamma MMAD各读一次L0B，额外L1->L0搬运是明确成本，须FULL实测。

L1=208KiB：共享K/Q/Kres/M/A/Corr/Y 0..48K、Gamma48..80K；head0 H80/112K，
head1 H144/176K，各两代32K。packed Gamma的非对角区只初始化一次零，八个对角块
在实际读取前重写。L0A64K、L0B56K沿用单head配置；L0C128K分E0=0..16K、
E1=16..32K、D/Y32..48K、state64..128K。不能同时保留两个64K新state，因此Gamma
状态MMAD放到各自finalize中。每个Project末等M_MTE1再覆盖旧L0输入；D-FIX真退休
后才能让另一个head复用D/Y L0C。每个finalize末等state/O FIX，才复用state累加器。

事件沿单head的MapEvents6个加FIX_MTE1、FIX_MTE2、MTE2_S，M_MTE1只有一个自分配
加TPipe预留3个，不引入slots的额外5个。所有局部L1 Fix前的MTE1读取和MTE2写入必须
完成，Fix后全局禁止任何下一L1读写越过FIX_MTE1/FIX_MTE2。E0/E1在相应O Fix前保持活。
同组的两head使用本组ordinal=2*chunk+localHead的D/Corr flag计数；两AIV都以相同次序
消费与发布。初始化两head各一次flag4；可选辅助末态各一次flag5，最后chunk不死锁。

先H8/32、672及短模型原FP64/mixed、poison/finite与V6严格uint8，再同context guarded
完整Task及C64三task和；然后H4和长模型。varlen/cu还需真实实现和fresh验收，不外推。
该候选必须是完整raw14 MIX，无CPU上传因子。新方案无收益时查真实供给和复用代价，
保留V6，不把两head未闭环的半套实现当作结构失败或目标完成。
