# cd71a56c独立复核检查点

直调检查点固定为`cd71a56c69763b5a7d1179a50de0a6a16a34fbe4`。七对象保留在A3 `/data/codex-kda-c32-autonomous-a3-20261205/final-candidates-v1/`，各配置map-build及final-build-index保留原SHA。round51/53原包、原始CSV、输入工厂、原CPU参考和mixed比较器不改写。正式OPP接入使用独立产物，不替换这七个对象；独立复核期间不启动新数学/段表试验，本方NPU任务避开物理13，未知PID一律避开。

round53使用原validator完整执行CPU FP64/mixed，但没有传`--dump-context`。因此**round53没有落盘的inputs、actual output/state或CPU golden张量容器**；判定时的这些张量存在于进程内存，进程已经退出。JSON精度回执及原始性能证据已保留，不将较早PT冒称round53张量。

更早的实际候选raw PT保留在A3 `/tmp/codex-kda-c32-autonomous-a3-20261205/`，用于原操作数审计；以下均是更早批次，不是round53：

| case | raw PT文件名 |
| --- | --- |
| h4-t16384-dense | native-h4-cube-corr-b2-short-v1.pt |
| h4-t131072-dense | native-h4-cube-corr-b2-long-v1.pt |
| h4-t16384-varlen | native-cu-parallel-h4-short-v1.pt |
| h4-t131072-varlen | native-cu-parallel-h4-long-v1.pt |
| h8-t16384-dense | native-gate-preindex-h8-short-v1.pt |
| h8-t131072-dense | native-gate-preindex-long-h8-long-v1.pt |
| h8-t16384-varlen | native-cu-cube-corr-h8-short-v1.pt |
| h8-t131072-varlen | native-cu-cube-corr-h8-long-v2.pt |

raw容器键：`case`、`inputs`、`candidate_output`、`candidate_state`、`baseline_output`、`baseline_state`、`pool_workspace`、`pool_layout`等。`inputs`顺序为q/k/v/g/beta/A_log/dt_bias/随机initial占位；目标实际hasInitial=0，原CPU参考的initial_state=None。没有CPU golden保存键。压缩context不含完整输入；H4旧compact的Kplus四槽索引残留已单独修复并以round52 raw/compact重放证明，旧包不改写。

运行身份：任务Python `/data/codex-kda-c32-autonomous-a3-20261205/venv/bin/python`，Python3.12.16、torch2.10.0、torch-npu2.10.0、ATK26.9.24、NumPy1.26.4，CANN `/usr/local/Ascend/cann-9.3.0.P009`。这些版本由2026-12-06T03:05:23Z现场metadata读取。C64实际包及映射库逐SHA见每个`final-direct-v1-<case>-task/result.json`的`c64_runtime_identity`；package为`/root/a3_fla/lib/python3.12/site-packages/fla_npu/__init__.py`，不把当前源树当已加载C64库。

实际回执：`/data/codex-kda-c32-autonomous-a3-20261205/artifacts/final-direct-eight-acceptance-v1.json`；现场保留范围/环境/进程快照：同目录`independent-review-checkpoint-20261206-v1.json`。该快照时本方没有活跃NPU进程或runner；后续仅有正式OPP CPU构建，PID/starttick以新的现场快照为准。旧v1/v2构建日志均保留，未在共享环境安装产物。

原CPU参考：任务source下`tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py::_reference_impl`；原比较入口`tests/kda_mixed_tolerance.py`及原ATK JSON。独立复核方会自行采集新的actual容器并独立重算原CPU参考；该采集不是新性能批次，本窗口不替其运行八项。

2026-12-06T03:09:46Z现场：CPU构建主PID1059550/starttick6529406，bash PID1059755/starttick6529502，及其cmake/gmake/g++子树；本方NPU进程为空。完整现场快照在A3 artifacts/independent-review-checkpoint-20261206-v2.json。
