# 八项达标候选，尚未最终交付

八项均在A3上以完整C64三task逐call先sum再median、C32单次完整MIX测量，正反原±2秒PID守卫通过。全程原输入、原CPU FP64及原mixed attention。原始统计占位、辅助FP32末态旧strict失败、B4硬件失败分别保留，不宣称全接口已通过。公开route仍旧路径，goal active。

| case | 完整候选 | 已测正反倍率范围 | 精度 |
| --- | --- | --- | --- |
| h4-t16384-dense | native_h4_cube_corr | 2.8491–2.8600× | 原FP64/mixed通过 |
| h4-t16384-varlen | native_cu_parallel | 1.8412–1.8439× | 原FP64/mixed通过 |
| h4-t131072-dense | native_h4_cube_corr | 2.8620–2.8655× | 原FP64/mixed通过 |
| h4-t131072-varlen | native_cu_parallel | 1.8914–1.9017× | 原FP64/mixed通过 |
| h8-t16384-dense | native_resident | 1.8229–1.8311× | 原FP64/mixed通过 |
| h8-t16384-varlen | native_cu_cube_corr | 1.8306–1.8348× | 原FP64/mixed通过 |
| h8-t131072-dense | native_resident | 1.8087–1.8132× | 原FP64/mixed通过 |
| h8-t131072-varlen | native_cu_cube_corr | 1.8198–1.8219× | 原FP64/mixed通过 |

`final-candidate-builds.json`按family/配置区分七对象、八case；同key不合并不同架构。`build_final_candidates.py`从当前源码重编，冻结receipt只供编译参数，重编七对象均逐字节等各自已测对象。`final-direct-v1-*`八项fresh原CPU/mixed和G5/C64正反计量已全部通过，每项最低1.824511–2.855504×，完整表见[round53](evidence/round-53-final-direct-fresh-eight/README.md)。后续仍需正式接口接入、实际路由、正确回退、ATK、workspace/setup和源/二进制身份归档；不能把八个原型达标当目标完成。
