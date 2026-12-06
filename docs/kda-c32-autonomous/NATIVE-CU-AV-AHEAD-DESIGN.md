# H8 cu独立S0两job机会前看

V1完整32S0/8Corr已过原精度，短cu仅1.552–1.555×。V2有效退休诊断中state本核Solve等待中位45.8%、Corr7.4%；S0的score等待12.8%，原Prepare51.95%、solve19.98%。这些局部elapsed不能相加成硬下界；它们支持测试S0解耦当前score等待，而非宣称必然收益。

新私有候选复用V1全部Cube、Corr、初态、输出、Gamma、4slot/24task布局，仅改变S0发射：每AV保留至多两个真实job，bank=n%2；当前job因子发布后，若下一job的两份Free代际都已退休，则在线准备下一job并发布真实Factor/Gamma，再等待并解当前score。未来Free未就绪时不能等待它，直接完成当前solve。n单调前进，下一job若已准备就不重复Prepare。

每job仍用原GatePrefix、Norm、Factors、score、SolveScore32、BF16 M/A及原Y/Gamma/Delta。metadata beta/gamma的两bank分别驻留，score及solve工作区可复用；Prepare下一job不得覆盖当前bank beta。最多两job没有增加slot或改变Free最后读者，沿现有真实epoch。无跨核barrier、CPU产品、提前结束或少输出。

新入口只支持H8原3段、零初态、单band128，其他继续正确回退。独立header/entry保留V1最优与trace-off复现。先224/672原CPU及strictV1，再原T16384完整精度、实际末槽审计与同chip正反Task+C64；不以局部等待或半套实现判整体收益。

实际完整结果已完成：224/672/16384原精度、strict前版、实际末槽审计均过，正反guard通过，完整1.613–1.625×，相对前版约4.1–4.8%净益。原始证据round-32；后续早score/ginput/CubeCorr分别独立迭代，不混入本轮归因。
