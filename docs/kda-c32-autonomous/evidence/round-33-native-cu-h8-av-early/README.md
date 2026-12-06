# 完整S0流水提前真实score输入发布

全部224/672/原T16384通过原CPU FP64/mixed attention、poison/finite、strict机会前看参考输出/辅助态与实际三段末槽审计。score只读取FactorOdd完成的真实score因子，state仍等FactorEven；没有提前消费未写完的projection输入。正反原±2秒PID守卫通过。

正向候选1676.320us，对照1718.920/1718.120us，C64完整2805.620us=1.673678×；反向1680.320/1684.980us，对照1723.440us，C64完整2795.420us=1.663624/1.659023×。相对上一版净改善2.3–2.6%，仍未达1.8，不外推长case或dense。公开路由不变。

完整原始包SHA：`c3535e56083dd81a92187e064c978b095478dfc8421243b7a4c272a42d45ac97`。实际对象、冻结源码、PT上下文、原CSV/PID守卫在包内；`archive.json`记录入Git字节对应的原始路径/hash。
