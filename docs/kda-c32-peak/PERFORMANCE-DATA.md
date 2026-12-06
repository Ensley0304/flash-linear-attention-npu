# 当前八项完整性能：H8双band版本

A3 Ascend910_9362 / CANN9.3.0.P009，原B1/K=V128/FP32 gate、BF16 q/k/v，seed20261201。varlen保持cu=[0,T/8,3T/8,T]，None初态，生产output_final_state=false。冻结基线cd71a56c不变；新私有选择只更换H8 dense两项，另外六项对象逐字节相等。

下表来自round58 fresh八项；C32为在线Prepare+H+O一次20AIC/40AIV MIX。C64为每call连续Prepare+H+Finalize先sum，再取五call median；trace关闭、warm2/repeat5，正反配对，全部原±2秒PID守卫通过。不同批次C64也实测，不与旧表拼倍率。

| case | C32完整 μs | C64完整 μs | 正反C64/C32范围 | 同场cd71/C32 |
| --- | ---: | ---: | --- | --- |
| h4-t16384-dense | 841.815 | 2416.958 | 2.8592–2.8711× | 相同对象 |
| h4-t16384-varlen | 1110.089 | 2039.777 | 1.8331–1.8544× | 相同对象 |
| h4-t131072-dense | 6855.615 | 19611.598 | 2.8547–2.8607× | 相同对象 |
| h4-t131072-varlen | 8816.778 | 16651.275 | 1.8755–1.8886× | 相同对象 |
| h8-t16384-dense | 1377.902 | 2999.700 | 2.1770–2.2062× | 1.1988–1.2235× |
| h8-t16384-varlen | 1530.727 | 2810.158 | 1.8358–1.8376× | 相同对象 |
| h8-t131072-dense | 10687.911 | 23759.584 | 2.1573–2.2230× | 1.2064–1.2387× |
| h8-t131072-varlen | 12213.498 | 22540.725 | 1.8455–1.8456× | 相同对象 |

八项attention原FP64/原case508 mixed通过，另有48个head与384个各序列首1/2/4/8块窗口全部通过；64份实际输入存储SHA等独立验收基线。实际output/state非有限均0，两种poison稳定。全零及漏head0负控制均被原比较器拒绝。actual+原CPU golden已保存并重新读回核storage SHA。这里是开发方自验，没有冒称协调端独立验收。

辅助FP32末态原strict仍八项失败；正式ACLNN/Stable路由、ATK、峰值显存和setup成本尚未验收，goal保持active。正式适配分支112b66f8仍对应原cd71七配置，不能把新私有H8结果写成已经接入公开包。

## Workspace与host wall

workspace为显式kernel工作区，不是进程峰值；同步host wall含Python/launch/同步，不含编译、对象装载和输入分配，不用于计算倍率。H8新workspace从7,471,616增至14,969,856bytes，换取双band完整state链。

| case | workspace bytes | 同步host wall median μs |
| --- | ---: | ---: |
| h4-t16384-dense | 7502336 | 894.360 |
| h4-t16384-varlen | 10453760 | 1153.730 |
| h4-t131072-dense | 7502336 | 6920.150 |
| h4-t131072-varlen | 10453760 | 8869.630 |
| h8-t16384-dense | 14969856 | 1428.860 |
| h8-t16384-varlen | 20880896 | 1580.550 |
| h8-t131072-dense | 14969856 | 10733.430 |
| h8-t131072-varlen | 20880896 | 12270.470 |

## C64各阶段

这些阶段median只用于分析，不能相加替代完整C64逐call sum的median。

| case | Prepare μs | H μs | Finalize μs |
| --- | ---: | ---: | ---: |
| h4-t16384-dense | 435.576 | 1886.311 | 96.270 |
| h4-t16384-varlen | 431.897 | 1523.008 | 86.251 |
| h4-t131072-dense | 3253.515 | 15510.168 | 846.195 |
| h4-t131072-varlen | 3257.394 | 12542.765 | 852.974 |
| h8-t16384-dense | 840.416 | 1940.426 | 219.298 |
| h8-t16384-varlen | 848.635 | 1735.347 | 225.477 |
| h8-t131072-dense | 6493.151 | 15606.179 | 1652.515 |
| h8-t131072-varlen | 6791.801 | 14093.010 | 1656.194 |

## 原始证据与重跑

[600条派生样本CSV（含40条host wall）](PERFORMANCE-SAMPLES.csv)、[逐项统计/路径/实际tensor SHA JSON](PERFORMANCE-DATA.json)、[round58证据入口](evidence/r58-fresh-eight/README.md)。16批有效原始CSV共732条task，复核112次有序C64三task求和；额外12条是4次H8配对进程的G5正确性调用及reference末态IsFinite/All检查，位于计时组之前，未计入C32/C64倍率。原流程计时边界/包含工作量未改变。

最后一项首次计时被真实外来PID守卫拒收，失败批保留，表中只用新的正反补跑；没有改±2秒守卫或替换原失败证据。

```bash
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/kda_c32_autonomous/build_peak_candidates.py --output /data/<私有目录>/peak-build
python scripts/kda_c32_autonomous/run_peak_eight.py \
  --selection /data/<私有目录>/peak-build/peak-build-index.json \
  --baseline-build /data/<原G5私有目录>/baseline-build \
  --output /data/<私有目录>/fresh-eight
```

脚本先真实重编全部七个cd71控制并要求byte-equal，再独立重编新H8要求等实测0d1653a6；六配置选原对象，H8选新对象。设备实时查占用，避开0/13，不预占、不杀他人进程。每项实际采集、原CPU FP64/mixed/head/window、正反完整计时顺序执行；CPU黄金是原发布策略FP64计算→FP32比较，原阈值不改。`--original-input-receipts`可额外逐存储核对已验基线。

私有选择回退H8时使用peak-build-index.json中的baseline_receipt（409fdbfa）；原六配置已保持原SHA。这里只支持列出的原模型，其他属性不得进入该私有入口。
