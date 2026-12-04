# Bulk L1→L0：方案 A 实测收口

已实现和实测，未实现双 head、槽位流水或其他数学变换。结果是：**递推核心
小幅变快，完整融合没有足够明确的净收益，不提升任何默认/按 case 快路由**。
八项仍使用原融合回退，1.8× 目标未完成。BulkCopy 保留为编译期实验策略。

底座 `5e7546ad`，数学/输出延后底座 `9afa2b23`，分支
`codex/kda-c32-bulk-l0-a3`。实现只批量化 D/E、Y、Delta 的 L1→L0 装载。
地址、MMAD、Fixpipe、原 PIPE_ALL、ready/free、分组、四槽和数值断点未变。
参见[布局证明](bulk-l0-design-2026-12-04.md)。S8b 装载未改。

## 先修复私有直调初始化

原 13 参数对象本轮重现 507015，未修改原脚本也失败；五个 fresh 默认策略对象
与原五对象 SHA256 完全相同。独立最小 MIX 诊断证明：无 SyncAll 正常，加入
SyncAll 失败，显式设置硬件同步基址后正常。现对照双方均用相同 14 参数私有
入口初始化，详见[因果诊断与 ABI](replay-explicit-sync-base-2026-12-04.md)。
没有移除同步或额外启动 kernel；原对象/原始结果保留。此次不将历史耗时拼入
新表，也不据这个故障抹除历史已通过的数值记录。公共接口/C64/CP 未改。

## 环境、精度与口径

A3 Ascend910_9362，CANN 9.3.0.P009，`root@199.211.3.2`；实际
Phy-ID15 = NPU7/Chip1。每行采前、采中、采后记录 PID 与父子链，八行全部有效，
没有归属不明或外部进程。C32 为独立 direct-ACL `.o`，未安装 wheel/覆盖 OPP。
C64 沿第一步实际 strace 证实的路径；包、库、全部 OPP 文件哈希及搜索顺序本轮
再次核对一致，仅 manifest 新增了解析后的 bins 字段。

B1/K=V128；seed=20261201；三段变长 `cu=[0,T/8,3T/8,T]`。正确性导出末态，
正式计时双方关闭可选末态导出。每次调用从相同初态开始。所有正式 Task Duration
无 trace、Release `-O2`、预热2/采样5；旧→新→旧为每一行 FULL 的 A/B/A。
C64 完整时间是每次调用三任务之和，再取中位数。wall 另存，不代替任务时间。

设备布局探针 24 项逐位一致并通过 CPU 对照；真实 H 的 H1/H4、2/3/5/9 chunk
随机非零初态 8 项及零初态 quartet 4 项通过，覆盖跨四槽与排空。quartet 不宣称
新增非零初态支持。正式八项 FULL/HO 输出和末态、新 H 末态全部逐位等于旧版。
计时关闭末态后的 FULL/HO 输出也逐位一致。

直接 Python FP64 的输出 NRMSE 范围 0.00413550–0.00422833，末态
0.00340300–0.00357075；输出 maxabs≤5.40479e-5，末态 maxabs≤6.03806e-4，
八项 nonfinite 均为0。新旧逐位一致，故诊断数值相同。CPU 源文件 SHA256 为
`fe350a6ac48d045ee32175e37e6e4fe8fed18872c86d7c9ab73c8d1477812a39`，
与本仓相同。只直接调用其 FP64 函数，没有运行 ATK。原脚本未定义正式阈值，
因此这里报告逐位门禁与 FP64 诊断，不自设阈值称正式验收。

## H-only A/B/A

单位 us，表中均为 Task Duration 中位数。两侧保持相同完整 T 只读因子流、
consumer 映射、GM 桥与 idle producer 组。它仍是固定映射的反事实诊断。

| case | 旧 H | 新 H | 再次旧 H | 新/旧 | 新/再次旧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H8/T131072 dense | 20883.423 | 20464.571 | 20884.843 | .97994 | .97988 |
| H4/T131072 dense quartet | 15787.825 | 15608.168 | 15785.964 | .98862 | .98874 |
| H8/T131072 varlen | 18397.853 | 18012.300 | 18388.293 | .97904 | .97955 |

H8 两项有约2%的核心收益。H4 约1.1%，其样本范围重叠更多。所有五样本、
min/max、wall、Block/Mix 均在下述 JSON/原始 CSV 中，没有将静态指令减少当提速。

## FULL 八项

单位 us、中位数；括号列为新 FULL/第一次旧 FULL。所有原始样本/min/max
和第二次旧版比值见机器记录。每次 C32 完整调用为1个 MIX task/1次 launch；
C64 完整调用为其原3个任务。没有候选预处理、输出适配或末态转换 launch。

| H/T/路径 | 旧 FULL | 新 FULL | 再次旧 FULL | 新/旧 | C64 full | C64/新 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4/16384 dense | 2125.917 | 2108.818 | 2126.937 | .99196 | 2431.671 | 1.1531 |
| 4/16384 varlen | 1791.544 | 1796.384 | 1790.684 | 1.00270 | 2054.099 | 1.1435 |
| 4/131072 dense | 16902.802 | 16825.784 | 16911.522 | .99544 | 19822.864 | 1.1781 |
| 4/131072 varlen | 14926.522 | 14933.061 | 14927.581 | 1.00044 | 16760.366 | 1.1224 |
| 8/16384 dense | 2981.241 | 2985.400 | 2983.520 | 1.00140 | 3038.619 | 1.0178 |
| 8/16384 varlen | 2610.647 | 2611.468 | 2611.867 | 1.00031 | 2818.905 | 1.0794 |
| 8/131072 dense | 24006.141 | 23979.721 | 24003.000 | .99890 | 23914.502 | .9973 |
| 8/131072 varlen | 21027.720 | 21022.980 | 21021.040 | .99977 | 22035.401 | 1.0482 |

H4 dense 显示0.5–0.8%中位数下降，但有样本范围重叠；其余无完整净收益。
保守保留所有 case 的原路由，不以核心百分比外推 FULL，不启动双 head。
没有宣称新 FULL 为统一更快版本。

## 分段解释与局限

独立 GM、schema V2 按 `(seq,head,group,lane)` 的稀疏 trace 已覆盖 H4 long
dense 与 H8 long varlen；六模式均核验输出/末态逐位不变。以下为各自 lane
本地 elapsed 的采样中位数，单位 tick，不是纯 busy，不可相加成任务下界。

| case/模式 | D load+完成 | Ccorr/M-A汇合等待 | Ccorr load+Y完成 | Delta完成 | state等待 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H4 FULL 旧→新 | 33→31.5 | 37→37.5 | 21→20.5 | 23→23 | 47.5→47.5 |
| H8 varlen FULL 旧→新 | 47→44 | 57→62 | 25→25 | 36→36 | 73→73 |
| H8 varlen H 旧→新 | 47→45 | 66→67 | 26→26 | 36→36 | 88→88 |

H8 varlen 两 AIV 的 S4 为约35–37 tick；在线 solve 等待中位数 lane1≈11、
lane2≈1，移除在线 Prepare 的 H 为0。Delta 后至 state 真正完成约53 tick，
新旧基本不变。最慢逻辑组和两 AIV 的逐 lane span/采样记录均存 JSON；当前
没有采集硬件 COREID，所以不将逻辑组称为已定位的物理核。

观察支持“部分装载节省被后续汇合等待吸收”，不足以把整个等待归给 S2/Prepare。
FULL 同时包含两 lane S4、求逆就绪及其他调度影响；factor-ready 等待中位数
仍约1 tick。没有 producer service time 数据，不宣称已单独证明生产侧吞吐瓶颈。
Y/Delta/state 完成链未因装载指令减少而明显缩短。H4 插桩 wall 的下降比正式
Task Duration 大，说明扰动会改变调度；绝不以 trace wall 替代正式表。

下一步若考虑方案 B，必须先证明独立 L0 槽和真实可覆盖工作，而不是再删屏障、
移动通知或重复旧 L0B 复用。当前只收口 A；没有实施 B、双 head 或新 state 格式。

## 证据与复现

本地完整包：`outputs/chunk-kda-c32-design/bulk-l0-20261204/`。下载、解包并
校验完成。远端同名工作根为 `/data/codex-kda-c32-bulk-l0-20261204`。

* `bulk-l0-evidence.tar` SHA256 `eb8b04f295aa576905fd35907454cc3c21d5fcdffb596e434b4e65a767703dc1`
* 内含 `source-bulk-l0-v1.tar` SHA256 `8a9facf75f9ba4e950f6f7b5454f9f7726aef363f3fe621fa4ad81c1d2184cde`
* `core-sync-profiles/`、`full-sync-profiles/`：原始 op_summary、全部样本、FP64 JSON、占用/PID归属
* `bulk-build/*.s`：十二份固定布局反汇编；`.o`、构建日志与原/新对象均保留
* `trace-comparison/`：独立 trace bin、逐模式逐位结果和解码 JSON
* [已校验机器汇总](evidence/bulk-l0-verified-results.json)：八项完整样本/min/max/比值、精度、trace

正式无 trace 对象 SHA256：旧 FULL `d780712db690de2a146b600fc38374608f7f65798a5b99577aeddcae49016869`，
新 FULL `7b58b523e56ddfc10ac54f0a994bb13adcdbcb36b60f7f97c4840f281a0014e9`；
旧 H `26a16e6a0bd005e878cd98396ccf57d1bf216c572c4ab675ba0cca4a40afb54a`，
新 H `9d717e71cfccf8eecac316dea95fc7b17cf9ca1836f3ddf95c2e9116115481a0`。
其余 shim/HO/trace/原13参数对象见 `final-evidence/artifact-sha256.txt`。

核心与八项完整采样命令（先 source P009 set_env.sh，处于独立工作根）：

```bash
REPLAY_SYNC_BASE=1 REPLAY_BUILD_DIR=replay-sync-build bash tests/compile/build_c32_replay.sh
REPLAY_SYNC_BASE=1 BULK_FULL=1 bash tests/compile/build_c32_bulk.sh
REPLAY_SYNC_BASE=1 ASCEND_RT_VISIBLE_DEVICES=15 bash tests/compile/run_c32_bulk_short.sh
ASCEND_RT_VISIBLE_DEVICES=15 python tests/profile_chunk_kda_c32_bulk.py \
  --old replay-sync-build --bulk bulk-build --sync-base --card 7 --chip 1 --output core-sync-profiles
ASCEND_RT_VISIBLE_DEVICES=15 python tests/profile_chunk_kda_c32_bulk.py \
  --old replay-sync-build --bulk bulk-build --sync-base --card 7 --chip 1 --full \
  --reference-dir /data/codex-kda-c32-output-lag-20261203/repo/tests/atk/chunk_kda_fwd \
  --output full-sync-profiles
```

实际 Python 为 `/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python`。
离线复核用 `tests/report_chunk_kda_c32_bulk.py <解包根> <汇总JSON>`；会验证外层包、
源码包 SHA、24布局项、12短例、八项精度/计数/采样，以及两组 trace 的逐位门禁。
