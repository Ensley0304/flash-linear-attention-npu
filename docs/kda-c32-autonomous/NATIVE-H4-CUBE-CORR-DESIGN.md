# H4 dense：40路供给、八槽与多value分片的完整Cube Corr

状态：完整B2/B4均已编码并通过A3 CANN编译，共享job/value覆盖CPU37040次通过；B2两项原CPU FP64/mixed、实际操作数审计和正反原守卫均通过，短2.849–2.860×、长2.862–2.866×。B4首32-token发生507015/L0C读写冲突，不采用、不宣称通过。原Native H4 V64 ginput约1.63–1.64；八槽完整正确，配对仅0.5–1%净益。目标仍两个H4 dense及最终全八项，而非仅微调通知。

复用已在H8 cu实际通过原精度且超过1.8的数值链：S0产生BF16(-beta*Kplus)和BF16(beta*V)，Cube负D加I32@BV形成Corr，再原Y/Gamma/Delta/H/O。BF16舍入变化必须重新过H4原FP64/mixed；不要求旧Native输出uint8相同。新增核心机制是40个独立S0 AV同时供给，移除所有Corr AV与D/Corr往返，使更多状态Cube可用。

初版H4 dense、None初态、单seq、原属性。用一个完整kernel支持Bands2（V64，P12/C8）和Bands4（V32，P4/C16），所有40AV均S0。先Bands2对照已验Native八槽，再只改Bands4验证几何；不能只改一个Band常量却沿用错误Free/导出/源stride。原四槽和已获益六候选均保留。

四head各8槽，每slot180KiB和1KiB metadata。沿共享NativeSlots8Layout，aivCount=2*H*Bands。Factor偶/奇及Solve只用head*2字段；各band消费同一原head因子，Free按consumer=head*Bands+band使用唯一偶数位，S0重用前必须等齐该head所有band。没有Corr AV读者，AIC最后record MTE2_S后释放自身band Free；所有band Free齐才允许覆盖。Gamma按head/8slot独立。原语义、全T输出和每条H链L1驻留保持。

真实job f=head+4*chunk。AIV worker=2*group+lane，f=worker+40*n，head恒为worker%4。下一job同head相隔10chunk，大于8槽，因此未来Free必然依赖当前Solve，不做无效未来检查；用40个独立AIV的单job流水。Score AIC f=group+P*n，共享同一job解码。初版按原case的score-order产生全部原score/projection，再真实发布ScoreOdd；不能提前FactorEven让负beta-K尚未写完的消费者进入。在线metadata/Gamma/负beta-K/BV全部退休后才FactorEven，原SolveScore32写M/A后SolvedEven。

BV是原完整32x128，消费band从record[Ccorr+band*Columns]用Nd2Nz(srcDValue=128,dValue=Columns)装到L1；不能把source stride错当Columns。Kneg/Qplus/Kres仍32x128。I32在L1/L0A空闲[28,30)KiB；完整Corr在L1[32,32+32*Columns*2)，M/A和其余L1布局与原Native一致。所有Cube Mmad.n及Fixpipe有效列使用Columns=64或32，原H/D/E/Y/Delta/O的value列均生成，无重复/遗漏。

初始化在start SyncAll前由consumer MIX两AV分别写其scratch初始state的64行零块（64*Columns BF16），同时完整清8槽epoch。不能沿原Native Consume(Vector)初始化，因为新AV不再进入该分支。group0两AV初始化Gamma零矩阵，lane0在线生成I32。export=true各consumer最后H以ND写scratch，末尾SyncAll后每head一个AV遍历所有band/两64行半块转FP32，按128列原final stride散写；export=false无额外snapshot/尾barrier。

保留8*181KiB/head、180KiB/consumer、7232B flags/head/band、1024B Gamma/head、32KiB零阵和2KiB I32：Bands2 workspace7502336bytes；Bands4为9034752bytes。S0 UB原188KiB，若独立开常驻beta索引再加128B，固定worker%4合同须共享CPU证明；初版保持ginput、原prefix以便对照实际旧Kplus槽审计。

先实际共享job/consumer/slot地址覆盖和完整CANN编译。32、672及原16384全部原CPU FP64/mixed、poison/finite，实际每head末8槽负beta-K（对照已验Native八槽的实际Kplus）、beta-V、Gamma/I32严格审计，再同chip真实完整C64三task与C32单MIX配对正反。Bands4单独重做上述门禁。其他shape/属性/导出未通过接口继续正确回退；不能用CPU索引或组件重叠代替FULL结论。
