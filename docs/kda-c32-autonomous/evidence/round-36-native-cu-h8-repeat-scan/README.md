# round-36-native-cu-h8-repeat-scan

完整五级repeat prefix重新通过224/672/16384原FP64/mixed、poison/finite和实际Gamma；求和顺序改变，不要求strict前版。原guard正反过：C321620.160us，C64完整2788.960us=1.721410×；反向1.726337/1.725313×。对照约1625–1630us，净改善约0.3–0.7%，收益小且有新舍入点，暂不作为最快架构主路径。关闭repeat重编对象逐字节等原gate-input对象。

原始包SHA256：`bed9f695130f1efc5417290498218f6a90f788627ed3423cb2908c43063eb5c0`。完整对象/PT/原profiling保留在本地忽略包及A3私有目录；manifest记录入Git原始字节与包内路径。task-summary统计占位target_accepted=false保留，精度/守卫/最终验收分开认定。
