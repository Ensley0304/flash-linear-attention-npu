# C32正长度T泛化：开发者阶段交付

本阶段已完成，等待独立代码/路由/关键用例复核。当前验收范围为 **1<=T<=131072的任意整数**，B1、H4/H8、K=V128、BF16 q/k/v、FP32 g/beta及原模型开关。保留了已有空输入兼容分支，但T=0不再是本轮要求，不继续为其扩展或优化。

100个正长度请求全部通过原CPU FP64与原case508 mixed attention：100 whole、600 head、11040个序列首尾/尾块窗口，attention非有限0。90项实际native（其中40项Tail）、10项完整C64后备；另有两个native请求的非连续输出canary实际选中完整C64。56项进行了完整稳态性能实测，其余44项为短流水、上界或接口精度/路由检查，不宣称它们有稳态倍率。

[100项路由/精度/耗时CSV](evidence/round-63-native-tail/final-positive/performance.csv)、[1680次测量调用及逐task耗时](evidence/round-63-native-tail/final-positive/measured-samples.csv)、[100项cold wall/CPU参考/setup/workspace](evidence/round-63-native-tail/final-positive/setup-and-workspace.csv)、[机器可读总账与实际张量路径/SHA](evidence/round-63-native-tail/final-positive/stage.json)。

14种native family均有实际SDK workspace查询回执，见[逐family workspace](evidence/round-63-native-tail/final-positive/measured-native-family-workspace.csv)。setup表中未单独query的case留空，不冒充实测；allocator峰值与cold wall仍逐case记录。

实际路由规则如下。支持T的连续区间，未添加8K/12K等离散白名单。

| 条件 | 实际路径 |
|---|---|
| dense（或cu=[0,T]），1<=T<=131072，满足原native属性guard | T%32=0保留原family；否则一发C32 Tail |
| 三段严格正span且ceil(span2/32)>=ceil(span0/32)+ceil(span1/32) | 各span对齐保留原family；任何span有尾块选C32 Tail，逐序列处理 |
| 其他合法cu、空span、初态/末态、非连续输出、显式native=0等 | 完整C64适配；重建内部64块索引与Aqk，不泄露C64中间返回值 |
| 违反原C32固定epsilon/开关/shape契约 | 保持明确拒绝 |

H4 dense及H4/H8 cu仍以16K为保守短/长family分界，H8 dense保留B2。各新长度已测所选family，但未宣称这个切换阈值全局最优。native范围仍是无初态、attention-only；没有将未验证的native末态导出开放。

Tail只暂存每个序列最后1..31行原始q/k/v/g/beta，补足32行，完整块直接读原输入；全部数学Prepare/H/O在线完成。原20AIC/40AIV角色、槽位/epoch/FREE和A3全L1 FIX保护保留，尾块结果在全核排空后只复制有效行。整个native前向仍一条真实MIX task，没有增加整条数学预处理launch，没有整条输入padding，没有上传CPU golden。H8三段尾缓冲相对原user workspace增加1,183,744bytes（约1.129MiB）；SDK系统前缀及实际workspace另见CSV。

CPU实际运行818263个路由/config/layout检查和6256668个real/virtual scheduler jobs。NPU矩阵包含1/15/16/17/31/32/33/65，2/3/7/8/9/21块，8K/12K/24K/32K/64K及原16K/128K，8191/8193/16383/16385/131071，16416/131040、各span有尾块、同一T切换cu，以及T131072、cu=[0,1,2,T]的4098个虚拟块。两种输出/workspace poison及首尾/stride-hole canary保持，原始输入NPU回读SHA相等。两个初态+末态空span后备请求的末态逐字节等独立完整C64，初态不变；其辅助FP32末态对CPU FP64的旧strict比较仍为False，单独记录，不能称全接口FP64精度通过。

所有性能均在同一case的同chip/session/原始输入下对照，trace-off、warm2/repeat5，六组C64/C32交替。C64每次有序Prepare/H/Finalize三task先求和，再取组中位数；最低倍率纳入五个相邻组比率[0/1,2/1,2/3,4/3,4/5]。下表C32/C64耗时是首对组中位数；各组样本和同步wall分列在CSV。5974个主矩阵raw task全部保留并核算，未过滤cold/warm/canary。长采集设备/主机时间戳有偏差，使用同步串行完整调用的精确task数量和有序名称核算，保留原始时间戳，不放宽时间窗口或冒称严格timestamp containment。原±2s干扰守卫保持；首批22项守卫全部过，随后在下一项imports前出现外来PID而中止，只补未运行6项，未重采样已接受项。

本地第二套解析再次直接读5974条原CSV，核对2820次公开调用、1276个C64有序三元组、1680次测量及全部56项中位数/五个倍率，逐项一致，无漏行或重复行，见[raw复算回执](evidence/round-63-native-tail/final-positive/independent-raw-recalculation.json)。这属于本方自审，不冒称协调亲验。

原八项全部逐字节等冻结R58/H8-B2输出，最低完整倍率1.8722×。

| Case | chip | C32完整 μs | C64完整 μs | 最低相邻倍率 |
|---|---:|---:|---:|---:|
| h4-t16384-dense | 4 | 823.744 | 2452.011 | 2.9160× |
| h4-t16384-varlen | 4 | 1095.738 | 2069.918 | 1.8722× |
| h4-t131072-dense | 4 | 6815.903 | 20033.540 | 2.9377× |
| h4-t131072-varlen | 4 | 8916.822 | 16919.402 | 1.8972× |
| h8-t16384-dense | 8 | 1386.672 | 3135.877 | 2.2588× |
| h8-t16384-varlen | 8 | 1517.290 | 2951.601 | 1.9453× |
| h8-t131072-dense | 8 | 10593.048 | 24773.025 | 2.2978× |
| h8-t131072-varlen | 8 | 12041.679 | 22971.921 | 1.9073× |

新增20项对齐长度。H4 8K var最低1.7858×，照实保留，不宣称新增所有T都达到1.8×。

| Case | chip | C32完整 μs | C64完整 μs | 最低相邻倍率 |
|---|---:|---:|---:|---:|
| h4-t8192-dense | 4 | 422.992 | 1195.356 | 2.8243× |
| h4-t8192-varlen | 4 | 551.609 | 1003.459 | 1.7858× |
| h4-t12288-dense | 4 | 598.848 | 1810.724 | 2.9898× |
| h4-t12288-varlen | 4 | 814.884 | 1510.310 | 1.8471× |
| h4-t24576-dense | 4 | 1277.094 | 3744.465 | 2.9261× |
| h4-t24576-varlen | 4 | 1671.427 | 3145.537 | 1.8775× |
| h4-t32768-dense | 4 | 1702.486 | 5006.980 | 2.9316× |
| h4-t32768-varlen | 4 | 2228.316 | 4230.595 | 1.8986× |
| h4-t65536-dense | 4 | 3417.972 | 10047.219 | 2.9385× |
| h4-t65536-varlen | 4 | 4434.152 | 8507.030 | 1.9106× |
| h8-t8192-dense | 4 | 704.966 | 1517.091 | 2.1520× |
| h8-t8192-varlen | 4 | 747.685 | 1393.952 | 1.8589× |
| h8-t12288-dense | 4 | 1024.520 | 2312.675 | 2.2560× |
| h8-t12288-varlen | 4 | 1129.578 | 2169.296 | 1.9187× |
| h8-t24576-dense | 4 | 2086.658 | 4660.527 | 2.2325× |
| h8-t24576-varlen | 4 | 2268.075 | 4313.654 | 1.9019× |
| h8-t32768-dense | 4 | 2785.245 | 6180.197 | 2.2094× |
| h8-t32768-varlen | 4 | 3022.519 | 5767.344 | 1.9030× |
| h8-t65536-dense | 8 | 5321.853 | 12427.892 | 2.2712× |
| h8-t65536-varlen | 8 | 6026.579 | 11736.706 | 1.9448× |

22项尾块完整性能。最低约1.80024×，余量很薄，只是这一批测量结果，不作为稳定提升结论。早期同一进程17项smoke中极不均衡H4 cu长例仅约1.718×，保留在原始smoke报告，未隐藏或拿组件替代完整计时。

| Case | chip | C32完整 μs | C64完整 μs | 最低相邻倍率 |
|---|---:|---:|---:|---:|
| h4-t8191-tail-dense | 8 | 420.671 | 1186.356 | 2.8001× |
| h4-t8191-tail-varlen | 8 | 557.109 | 1009.160 | 1.8114× |
| h4-t8193-tail-dense | 8 | 411.352 | 1198.236 | 2.8961× |
| h4-t8193-tail-varlen | 8 | 561.968 | 1015.480 | 1.8052× |
| h4-t16383-tail-dense | 8 | 848.143 | 2407.031 | 2.8322× |
| h4-t16383-tail-varlen | 8 | 1118.497 | 2062.199 | 1.8407× |
| h4-t16385-tail-dense | 8 | 848.943 | 2425.112 | 2.8538× |
| h4-t16385-tail-varlen | 8 | 1086.059 | 2054.899 | 1.8504× |
| h4-t131071-tail-dense | 8 | 6857.803 | 19987.581 | 2.9142× |
| h4-t131071-tail-varlen | 8 | 8901.182 | 17118.058 | 1.9231× |
| h4-t8192-ragged-spans | 8 | 563.169 | 1013.840 | 1.8002× |
| h8-t8191-tail-dense | 8 | 699.826 | 1511.270 | 2.1595× |
| h8-t8191-tail-varlen | 8 | 758.265 | 1418.291 | 1.8689× |
| h8-t8193-tail-dense | 8 | 701.026 | 1520.309 | 2.1570× |
| h8-t8193-tail-varlen | 8 | 755.785 | 1430.031 | 1.8849× |
| h8-t16383-tail-dense | 8 | 1373.293 | 3109.418 | 2.2476× |
| h8-t16383-tail-varlen | 8 | 1523.729 | 2930.342 | 1.9191× |
| h8-t16385-tail-dense | 8 | 1365.193 | 3119.178 | 2.2688× |
| h8-t16385-tail-varlen | 8 | 1528.349 | 2903.082 | 1.8963× |
| h8-t131071-tail-dense | 8 | 10610.428 | 24680.607 | 2.3251× |
| h8-t131071-tail-varlen | 8 | 12106.279 | 23045.440 | 1.9034× |
| h8-t8192-ragged-spans | 8 | 757.984 | 1419.492 | 1.8625× |

6项完整后备性能（预期接近完整C64，不作为native加速）。

| Case | chip | C32完整 μs | C64完整 μs | 最低相邻倍率 |
|---|---:|---:|---:|---:|
| h4-t33-empty-state | 2 | 77.992 | 44.616 | 0.5694× |
| h4-t8192-cu-schedule-fallback | 2 | 873.393 | 874.432 | 0.9993× |
| h4-t8193-explicit-env-fallback | 2 | 1192.681 | 1198.500 | 1.0029× |
| h8-t33-empty-state | 2 | 95.311 | 52.635 | 0.5402× |
| h8-t8192-cu-schedule-fallback | 2 | 1229.937 | 1236.837 | 1.0046× |
| h8-t8193-explicit-env-fallback | 2 | 1514.668 | 1513.631 | 0.9983× |

实际代码与对象身份：数学/host核心提交4a1b41acefd1091e34883359811fe1e1e22c9861，分支codex/kda-c32-t-generalization-a3。169份编译输入/实际CANN src_copy与该Git提交逐字节匹配，见[源到Git映射](evidence/round-63-native-tail/compiled-source-to-git.json)。远端源码树Git HEAD仍a8e6783+明确记录的WIP，wheel版本标签也含该旧HEAD；不冒称编译树HEAD就是本地提交。完整闭包和逐文件SHA给出二者真实对应。

最终独立环境为/data/codex-kda-c32-t-generalization-a3-20261206/venv-v7g，Python3.12.16、torch/torch_npu2.10.0、CANN9.3.0.P009、A3 Ascend910_9362。14个native对象（7原+7Tail），包内35个设备对象；原28对象全部逐字节等round61/e878公开H8-B2。cd71a56c协调已验直调基线7对象也已再次按协调独立重编SHA读回确认仍在原位置，见[旧基线保留回执](evidence/round-63-native-tail/final-positive/frozen-cd71-seven-still-present-v7g.json)，没有替换它们。

最终run SHA 468795761056e2a88ad5f9453352305d8b054c9559577a3c99d9a70a663189d2；wheel SHA d558e89a1bd233d5ec6ef057d6812d94c414c358e14980269a1a38c4866eaff8。标准CANN全部14项OpInfo/binary索引及852条RECORD核对通过，[包证明](evidence/round-63-native-tail/package-v7g/package-proof.json)含35对象和实际安装路径。构建、wheel安装仅使用私有目录/venv，共享关键依赖未改。

原始交付归档在本地outputs/chunk-kda-c32-design/autonomous-t-generalization-20261206/round63/v7g-positive-T-stage-metadata-and-package.tar.gz及远端同名文件，48,177,592bytes，SHA 2de81d22e8a48065025a72861212bb0e84c8967f85e90c2ac8f78f3ba9a3a2cf。1954个成员均已本地完整读取、逐文件SHA校验及gzip EOF/CRC校验；其中17份原CSV包含5974条主矩阵task及额外455条smoke task。所有100份实际输出/原CPU FP64 golden容器、所有原始输入bank再次流式读取文件SHA，准确远端路径及tensor-storage SHA在stage.json，不只信一份误差JSON。实际大张量仍保存在/data/codex-kda-c32-t-generalization-a3-20261206及冻结历史输入路径下；归档包含原始精度回执/比较器身份、采集脚本、guard、raw CSV、包和对象，不假称归档已包含全部大张量。

可用summarize_public_t_stage.py从保留的远端目录复算总表，用export_public_t_aux_tables.py从归档复算1680次测量及100项setup/workspace表；全部五个矩阵和精确源码/构建/加载证明随evidence交付。旧失败、首版时间戳解析失败及受外来PID阻止的未开始项均保留，没有改原CPU函数、原case508规则或阈值。

本次是开发者自验阶段交付，未将其写成协调亲验；ATK与MSS专项未运行。新kernel/正式路径不因本阶段结束标记整个长期goal完成。已确认本方NPU任务全部退出、芯片占用释放，停在此可恢复检查点，等待独立审查后再继续性能优化。
