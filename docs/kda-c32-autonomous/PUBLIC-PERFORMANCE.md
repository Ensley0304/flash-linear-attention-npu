# v4公开接口冻结基线八项完整性能

下表保留round60/v4原始基线；最新H8双band正式候选见[round61公开八项表](PUBLIC-H8-B2-PERFORMANCE.md)。两批分别使用当次C64计时，不拼接倍率。

2026-12-06，A3 Ascend910_9362 / CANN9.3.0.P009，正常Python chunk_kda_fwd → 原Stable → aclnnChunkKdaFwdV2 → 七个内部OpType。公开包对应冻结cd71七配置；H8仍是原B1，并非91be9f555峰值双band版本。新一批使用相同私有v4 wheel/run，未改变内核数学。

B1/K=V128/H4或8/T16384或131072，BF16 q/k/v、FP32 gate原输入，seed20261201，None初态、output_final_state=false；varlen仍为cu=[0,T/8,3T/8,T]。

C32为一个在线完整Prepare+H+attention MIX task，20AIC/40AIV。每组warm2/repeat5，在同一进程/同chip按C64/C32/C64，再C32/C64/C32运行。每次C64连续Prepare/H/Finalize先sum，之后取五call median；下表C32取第1组，C64取第0组，范围来自四个正反配对。原±2秒PID守卫通过，trace关闭。没有把旧轮C64与本轮C32拼接。

| case | C32完整 μs | C64完整 μs | 正反C64/C32范围 | 同步host wall μs | 用户workspace bytes |
| --- | ---: | ---: | --- | ---: | ---: |
| h4-t16384-dense | 848.555 | 2458.154 | 2.8969–2.9194× | 986.060 | 7502336 |
| h4-t16384-varlen | 1100.050 | 2093.251 | 1.8707–1.9029× | 1396.260 | 10453760 |
| h4-t131072-dense | 6837.776 | 20118.667 | 2.9404–2.9451× | 6961.410 | 7502336 |
| h4-t131072-varlen | 8833.477 | 17124.088 | 1.9385–1.9419× | 9476.060 | 10453760 |
| h8-t16384-dense | 1630.037 | 3121.008 | 1.9124–1.9147× | 1776.760 | 7471616 |
| h8-t16384-varlen | 1514.648 | 2910.769 | 1.9208–1.9240× | 1825.570 | 20880896 |
| h8-t131072-dense | 13097.930 | 24778.722 | 1.8907–1.9006× | 13219.690 | 7471616 |
| h8-t131072-varlen | 12043.076 | 23116.749 | 1.9179–1.9195× | 12730.220 | 20880896 |

host wall包含公开API分配/launch/同步；不包含导入、设备初始化和输入分配，不用于计算上表倍率。workspace是原共享plan的显式用户区，不含CANN系统区，也不等于进程峰值显存。本轮未测峰值显存。

8whole、48head、384个序列首1/2/4/8chunk窗口全部通过原CPU FP64/原case508 mixed；NF0。公开输出全部与冻结cd71直调实际输出uint8相等。64份原始输入storage SHA等独立验收原件，其中56份实际传入NPU的输入均另做copyback核SHA；第8份initial诊断输入只保留来源，公开调用仍是None。actual和原CPU golden保存后重新读回核storage SHA。公开输出由接口分配，因此没有伪称public poison。

688条原始task：8case×(2正确性C32+21计时C32+63计时C64三阶段)。由原CSV严格顺序核86行/case，未滤掉额外数学launch。全零/漏head0负控制均被原比较器拒绝。七种实际OpType和每项加载库SHA见PUBLIC-PERFORMANCE.json及原始证据。

## C64阶段

阶段median只用于分析；不能把这些median相加替代上表逐call sum后median。

| case | Prepare μs | H μs | Finalize μs |
| --- | ---: | ---: | ---: |
| h4-t16384-dense | 490.031 | 1874.893 | 91.170 |
| h4-t16384-varlen | 489.092 | 1528.787 | 76.792 |
| h4-t131072-dense | 3662.494 | 15595.720 | 858.254 |
| h4-t131072-varlen | 3688.351 | 12580.562 | 852.995 |
| h8-t16384-dense | 943.606 | 1959.324 | 222.538 |
| h8-t16384-varlen | 951.005 | 1736.906 | 223.317 |
| h8-t131072-dense | 7350.465 | 15787.241 | 1667.633 |
| h8-t131072-varlen | 7347.425 | 14099.610 | 1668.673 |

公开包C64库/加载路径也来自本轮新测量，不能把相对旧轮的倍率变化全部归因于C32。C32与旧基线输出相同，不在本轮宣称新算法提速。H8双band峰值研究版另见../kda-c32-peak/PERFORMANCE-DATA.md；其正式接入仍待完成。

## 回退、资产和待办

KDA_A3_C32_NATIVE=0另做H4短dense正常公开调用，实际路由回原ChunkKdaFwdFused（4AIC/8AIV），原FP64/mixed、4head/16窗均过；其输出与native存在舍入差异，未要求uint8相同。这里只验了disable回退，不冒称所有改属性/非零初态/导出末态已验。

原辅助FP32末态strict仍八项失败，不能路由到新native导出接口。3固定种子ATK候选已可生成（20261201/2/3），默认八项与旧生成器逐字节相等；24项只改变id/seed。ATK、MSS/完整确定性、改属性回退、峰值显存/setup及新H8正式接入尚未验收，goal仍active。

[原CSV/精度/加载身份/档案SHA](evidence/round-60-public-eight/README.md)、[全部派生计时样本](PUBLIC-PERFORMANCE-SAMPLES.csv)、[逐项分组/加载库SHA JSON](PUBLIC-PERFORMANCE.json)。完整原件远端native-public-eight-v1，输入上下文/实际输出/CPU golden及wheel/run在round60-public-eight-full-evidence.tar.gz；逐member SHA和gzip尾验证回执同证据目录。

```bash
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/kda_c32_autonomous/run_public_eight.py \
  --contexts /data/<冻结输入根目录> --input-receipts /data/<原独立CPU回执根目录> \
  --python /data/<实际私有venv>/bin/python \
  --expected-package /data/<实际私有venv>/lib/python3.12/site-packages/fla_npu \
  --output /data/<新目录>
```
