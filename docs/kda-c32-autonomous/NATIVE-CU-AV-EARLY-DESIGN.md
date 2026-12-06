# S0前看流水提前真实score输入退休

两job机会前看完整原精度通过，短H8 cu正向从1808.02对照降至1736.46us（1.61294×完整C64），反向刚完成，待归档。继续保留旧路径。

下一主要变量是score真实输入的发布点：V1/V2 FactorEven等全部projection因子完成后才同时放行score与state。新独立完整候选使用现有G4 score-first模板，在两半Qscore/KscorePlus/KscoreMinus真正MTE3_S退休后，发布未占用的FactorOdd作为ScoreReady；score AIC只等Odd。S0随后生成原projection因子、beta/gamma metadata并发布原FactorEven/Gamma。state AIC仍只等Even，无提前读取未完成Kplus/Qplus。

采用原PrepareFactors32的ScoreOnly1/2及原G4ProjectHalf，原Gate/Norm/BF16 score/projection数学不改，不上传CPU产品。因子UB片段、四槽信用、当前S0两bank beta与下一job的覆盖关系沿机会前看设计。ScoreReady的所有task/slot起始零由原Initialize两AV分工写入，Free仍证明Cube/Corr最后读者已退休；新epoch不与Free/Solve共用地址。

全部S0/score/Corr/H/O实现后，先224/672，再原16384原CPU FP64/mixed、poison/finite、strict已验机会前看输出/态、末槽审计，最后同chip完整Task+C64正反。不得从提前发布或组件重叠直接宣称净收益。

实际闭环已完成：上述精度与实际审计全过，原正反guard通过，完整1.659–1.674×，比机会前看底座净改善2.3–2.6%。见round-33，未直接切换公开路由；其后ginput与CubeCorr结果分轮记录。
