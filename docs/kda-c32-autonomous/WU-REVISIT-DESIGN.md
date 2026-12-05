# W/U 数值与在线融合重访

方案规则V2；本轮从03进入，独立自审。目标仍为原八项单launch完整1.8×，CPU模拟不作达标证据。

原链为 D=Kplus@H，Ccorr=BF16(beta*(V-D))，Y=BF16(M@Ccorr)。
候选为 U=FP32(M@BF16(beta*V))，W=BF16(M@BF16(beta*Kplus))，
Y=BF16(U-FP32(W@H))。W为正，不把负号放到betaK的生成；减法由Vector执行。
此方案改变Ccorr的舍入断点，必须重新用原CPU FP64和原mixed验证。CPU实因子模拟已通过
H4短dense和额外长例，但没有NPU新W/U精度结论，旧0.4655不作为新候选的数学否决。

## 首步：隔离真实 U/W 与非零态投影

使用本窗口真实NPU Prepare缓存，保留其M、Kplus、beta。每个MIX负责独立chunk/head，
两个AIV各处理16行betaV、betaK；AIC做M@betaK、M@betaV，再做W@非零H。
U、W FP32诊断值均由标准ND Fixpipe写GM；额外输出W BF16供真实W@H读取。
不使用旧有错误的L1→L0C任意初值搬运，不把U直接预装到L0C。

GM：每MIX180KiB scratch沿用既有字段，D区保存betaK，Ccorr区保存betaV；各MIX独占。
每逻辑job24KiB产品（W BF16 8KiB，U FP32 16KiB），56KiB诊断（W/D FP32、Y/betaV/betaK BF16）。
产品在本job最后一次读取退休后才完成；下job只复用scratch，不覆盖前job产品。
两个AIV的beta/输入从本job的不可变metadata读入，不复用先前/未来chunk的beta bank。

UB[0,64KiB)：beta[0,64B)、rawK[1,5KiB)、rawV[5,9KiB)、work[9,17KiB)、
rowScale[17,17.5KiB)、betaK[18,22KiB)、betaV[22,26KiB)、U[26,34KiB)、
D[34,42KiB)、Y[42,46KiB)，其余为空。阶段先后复用work，实际输出地址独立。
L1=200KiB、L0A=8KiB、L0B=32KiB、L0C=128KiB；使用原ND→NZ/Bulk LOAD的合法路径。
MTE2→V、V→MTE3、MTE3→S→AIC、MMAD→FIX、FIX→MTE2均有真完成边。
所有scratch消费和Y落盘结束后AIV发done，AIC消费后才进入下job。
跨核flag按15次计数旋转，640job覆盖同核多次回绕；没有全局barrier和非resident等待。

校验：两种poison，betaK/betaV与CPU逐uint8，W BF16与NPU FP32 W的RNE逐uint8，
Y与NPU FP32 U-D的BF16逐uint8。U/W/W@H分别按FP64 dot及FP32累计误差上界
gamma_k=sum舍入上界 k*u/(1-k*u) 验证，避免用NRMSE掩盖布局/符号错。
zero（含±0）、random、basis非零H独立列出。它是上传因子的分量诊断，绝不充当FULL计时。

## 后续完整在线路径

分量通过后，把U/W生成接在在线Prepare的S2之后，用producer空闲Cube算力承担。
consumer保持原state/Delta/output边界，真实替换D→Ccorr→Y为W@H→U-D；
保留原路径编译期回退。当前约束下 producer供给可能变慢，因此净收益必须由FULL
同session A/B/A证实，不能把删除一个Y MMAD/FIX直接算成完整加速。
若额外producer工作成为关键路径，按实测评估P12/调度；不能把原P12收益归到W/U。
需完整覆盖启动/稳态/排空、M/A/W/U最后读、FREE信用和原varlen任务复用。
最终必须fresh八项原CPU/mixed、正式ATK及实际路由，不能以本分量或CPU模拟替代。

在线实现的信用补充：非owner必须在可能等待未来slot FREE之前，发布当前W/U的dummy输入
token，使owner能完成当前真实beta输入及W/U并释放消费者。W/U输入使用独立6/7号flag，
结果使用8/9号；不得与0/1号未来score dummy token合并。否则未来score通知能提前满足
当前W/U等待，读取尚未生成的beta输入。2-chunk用例已暴露这一设计错误，V3仅修复通知域，
数学不变。消费者当前和future预取均等待W/U完成epoch，仍在最后读退休后释放前代slot。

## 实测与异步候选

分量zero/random/basis各640 job通过，包括betaK/V逐uint8、W/Y自身cast边界和
FP64 dot的标准FP32累计误差上界。不是最终FULL证据。
V3已完成在线单launch，七个边界长度（含非零态）及原H8短dense CPU FP64/mixed通过；
正式FULL中位2977.920µs，P12控制前后2424.148/2422.268µs，C64完整3032.321µs。
数学链可用，但增加的producer工作使其慢于控制，不采用。

V4开关KDA_WU_AIC_READY默认false。producer AIV写完真实beta输入就继续下一任务；
AIC在显式FIX_S退休后成为SolveEpoch唯一写者，消费者依旧只读完成epoch。
V4七个边界与完整H8短dense均对V3输出/末态逐uint8一致，并重新通过原CPU/mixed。
两次physical12采时因外部PID落入真实计量时窗（含±2s）而拒绝，未挪用作收益。
physical14干净重测2931.262µs，P12前后2461.791/2463.911µs，C64=3019.060µs，
仍慢，不采用。score-order0的V5同精度通过，2991.660µs，控制2509.270/2508.890µs；
也不采用。V5导入等待期间曾见foreign，计量前已退出；measurement-guard记录全观测与
实际时窗，时窗及其±2s中无foreign。未回溯接纳之前作废的两次采集。

V6仅合并beta操作数的16行两次搬运为32行一次：raw[0,8KiB)、work[8,24KiB)、
rows[24,25KiB)、result[26,34KiB)，均相对WorkUb，S2 scratch最后读已退休。
每元素Cast/Mul/Cast顺序相同，repeat32、stride16合法，无新增GM空间；同步与槽信用不变。
KDA_WU_BETA_BATCH默认false，私有build_wu_pool.py --aic-ready --beta-batch。
V6七边界及完整H8短dense对V4输出/末态逐uint8通过，fresh原CPU/mixed通过。
首次FULL采时遇到外部EP16任务落入测量窗，按guard拒绝；尚无有效性能结论。
