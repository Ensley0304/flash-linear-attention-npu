# round-42-native-h8-dense-fifth-target

第五个候选在正反计量均略过1.8，H8/T16384 dense：原Native+batch+ginput+single-Free+repeat prefix，完整单MIX。仅相对round-41单独开启五级repeat prefix，重新32/672/16384原CPU FP64/mixed、poison/finite及实际Gamma审计均过；求和顺序变，不要求strict旧prefix。

正向1676.600us、完整C643026.680us=1.805249；反向1678.760/1677.740us、完整C643025.980us=1.802509/1.803605。原±2秒PID守卫全过，全部五样本/C64三task逐call求和/实际加载身份保留。

相对single-Free约1.2–1.3%净益。余量仅约0.14%，最终fresh八项必须重新确认并继续争取余量，不能视为稳定的最终交付。5/8候选达标，公开route仍G5，最终正式路由/ATK未完成。H8长同对象实测1.7975–1.7986，未达标，不外推；相应原始结果仍需单独归档。

原始包SHA256：`db153ff041172f27cdf4a2ddcf444e2ccb4122c1c5dde389a69c9cb19c68c01a`。manifest保留原始路径与字节hash，完整对象/PT/原始profile在本地忽略包与A3任务私有目录。统计占位target_accepted=false保留，不能等价最终八项验收。
