# H8双band正式候选：公开接口八项完整性能

2026-12-06 round61，A3 Ascend910_9362 / CANN9.3.0.P009。正常Python chunk_kda_fwd → Stable → aclnnChunkKdaFwdV2 → 七个内部OpType，仍为精确原模型guard。v5只升级H8 dense为已验91be9f555双V64 CubeCorr；其余六个native配置对象逐字节相同。完整wheel的28个.o只有一个改变，C64六个对象均等v4。

新run SHA256 980913c01e1bbbce3fae63ed0491a3131275cbeb4dbe78900d69bf2cc4899f9e；新wheel SHA256 fd1b88f278187f23ce35c31bafc3ad159912dd8931be7b367f457345a018f19d，782条RECORD hash/size及七个实际安装.o核对通过。安装仅在native-public-venv-v5，v4/共享包均未覆盖。

原B1/K=V128/H4或8/T16384或131072，BF16 q/k/v、FP32 gate，seed20261201，None初态/output_final_state=false；varlen保留cu=[0,T/8,3T/8,T]。本轮8whole/48head/384序列起始窗原CPU FP64/原case508 mixed全过、NF0，公开attention全部等峰值直调控制uint8。64份原始输入storage SHA等独立验收原件，56份实际device输入另copyback核SHA。actual+原CPU golden+原G5实际output已保存/读回核storage SHA。

C32是在线完整P/H/O单个20AIC/40AIV MIX。C64每call连续P/H/Finalize先sum，再取五call median。trace-off、warm2/repeat5，每case同机同chip，先C64/C32/C64再C32/C64/C32；另插入精确原G5 FULL的before/after/middle控制，实现同进程G5/C32/G5和C32/G5/C32。DUT始终是正常公开API，原G5只是独立private 14参hardware-sync-base控制；其实际输出也通过同一原CPU FP64/mixed，未用预制因子。所有原±2秒PID窗口通过。前七项物理2，末项实时避开外来占用后使用物理10；每项所有对照均在该项同一chip。

| case | C32完整 μs | C64完整 μs | C64/C32正反范围 | 原G5/C32正反范围 |
| --- | ---: | ---: | --- | --- |
| h4-t16384-dense | 846.335 | 2461.613 | 2.9031–2.9136× | 2.3490–2.3578× |
| h4-t16384-varlen | 1103.970 | 2089.830 | 1.8788–1.8930× | 1.4311–1.4377× |
| h4-t131072-dense | 6841.575 | 20086.350 | 2.9359–2.9370× | 2.2279–2.2284× |
| h4-t131072-varlen | 8843.116 | 17158.144 | 1.9403–1.9434× | 1.6433–1.6486× |
| h8-t16384-dense | 1376.762 | 3122.388 | 2.2542–2.2729× | 1.8303–1.8490× |
| h8-t16384-varlen | 1509.149 | 2909.070 | 1.9252–1.9367× | 1.5259–1.5376× |
| h8-t131072-dense | 10590.540 | 24713.809 | 2.3017–2.3345× | 1.8852–1.9112× |
| h8-t131072-varlen | 12001.420 | 22894.617 | 1.9070–1.9094× | 1.7172–1.7178× |

本轮864条原task：184次公开C32、176次原G5 FULL、168次C64三task完整调用；168次中120次为正式样本。每项严格核108行及顺序，未滤掉额外数学launch。单独首个H8短代表批另有86条task，不混入本轮864统计。完整最小/中位/最大和全部五样本由JSON/CSV保留。

## Workspace、分配峰值和setup

workspace列是canonical kernel用户区，不含CANN系统前缀；H8 dense由7,471,616增到14,969,856bytes，供16条V64 state链、4 score AIC和40 S0 AIV。峰值增量是torch NPU allocator在两次正常公开调用期间的max_memory_allocated减输入驻留量，包含赋值前仍存活的上一次输出和allocator舍入，排除了之后的G5/C64；不是整进程HBM峰值，也不等于纯workspace。

首/再次调用wall在导入、设备初始化、输入上传之后计时，包含该次公开API的分配/装载/launch/同步，不是全进程冷启动。稳态同步wall也处于task-time=l0采集环境，不用于算kernel倍率。

| case | 用户workspace bytes | native分配峰值增量 bytes | 首调 wall μs | 再调 wall μs | 稳态同步wall μs |
| --- | ---: | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 7502336 | 58721280 | 208336.530 | 1275.830 | 983.230 |
| h4-t16384-varlen | 10453760 | 60818432 | 212571.970 | 1756.100 | 1421.120 |
| h4-t131072-dense | 7502336 | 293602304 | 203087.730 | 7424.160 | 6954.690 |
| h4-t131072-varlen | 10453760 | 295699456 | 231149.890 | 10356.450 | 9516.970 |
| h8-t16384-dense | 14969856 | 98857984 | 208102.360 | 1802.190 | 1497.110 |
| h8-t16384-varlen | 20880896 | 104858624 | 200343.780 | 2106.080 | 1834.160 |
| h8-t131072-dense | 14969856 | 568620032 | 249575.120 | 11078.140 | 10712.450 |
| h8-t131072-varlen | 20880896 | 574620672 | 249106.120 | 12958.410 | 12618.970 |

## C64各阶段

阶段median用于分析，不能相加代替上表逐call sum后的median。

| case | Prepare μs | H μs | Finalize μs |
| --- | ---: | ---: | ---: |
| h4-t16384-dense | 486.671 | 1888.171 | 87.991 |
| h4-t16384-varlen | 486.431 | 1516.048 | 88.852 |
| h4-t131072-dense | 3671.793 | 15564.803 | 855.674 |
| h4-t131072-varlen | 3689.771 | 12607.239 | 858.094 |
| h8-t16384-dense | 941.925 | 1957.904 | 225.378 |
| h8-t16384-varlen | 956.725 | 1737.806 | 219.058 |
| h8-t131072-dense | 7345.685 | 15693.511 | 1673.213 |
| h8-t131072-varlen | 7074.961 | 14159.203 | 1665.453 |

## 机制、回退和复现

H8数学头和schedule从91be9f555逐字节移入；30个递归依赖只新增两个头，其余等原正式树。共享因子每head/chunk仅产生一次，两个band各有独立state/槽与最后读FREE，128列原stride和A3全L1 FIX等待全部保留。本轮没有实现E/GammaH跨FIX前移，也未把部件收益当作FULL收益。

构建先保存旧H8.o及本任务的H8/shared源复制和binary完成标记，再真正重编H8标准目标；六对象要求等旧SHA。首次漏刷新共享src_copy的预处理失败、第二次遗留compile_stop.flag退出均保留，第三次成功。仅移动本任务build内的标记，不删共享缓存。旧v4 wheel/run/venv与cd71七对象保持不变；可以选择v4包回退，KDA_A3_C32_NATIVE=0仍保留原Fused路径。改属性/非零初态/导出末态均不得进入新native。

三种子ATK/MSS、完整确定性和其它属性回退尚未验收。原辅助FP32末态strict仍8失败，不宣称全接口通过；公开输出由接口分配，未声称public poison。整进程HBM峰值和包括Python/NPU初始化的全进程冷启动仍未测。goal保持active，下一步先收齐这些证据，再继续varlen等上限探索。

[v4冻结基线表](PUBLIC-PERFORMANCE.md)、[峰值直调表](../kda-c32-peak/PERFORMANCE-DATA.md)、[本轮原CSV/构建/实际加载身份与归档回执](evidence/round-61-public-h8-band2/README.md)、[全部派生样本](PUBLIC-H8-B2-PERFORMANCE-SAMPLES.csv)、[分组和加载库SHA JSON](PUBLIC-H8-B2-PERFORMANCE.json)。

```bash
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/kda_c32_autonomous/build_public_h8_band2.py \
  --configured-build /data/<私有已配置build> \
  --baseline-proof /data/<冻结v4>/build-proof.json --output /data/<新build证据目录>
python scripts/kda_c32_autonomous/run_public_eight.py \
  --contexts /data/<round58原context根> --input-receipts /data/<独立原CPU回执根> \
  --python /data/<v5私有venv>/bin/python \
  --expected-package /data/<v5私有venv>/lib/python3.12/site-packages/fla_npu \
  --g5-baseline-build /data/<准确原G5七对象build> --output /data/<新验收目录>
```
