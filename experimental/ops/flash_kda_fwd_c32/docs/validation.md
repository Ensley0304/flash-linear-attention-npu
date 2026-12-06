# S3 experimental 迁移验证

2026-12-07，A3真实20 AIC/40 AIV的实现与设备门禁已收口，A3范围已协调独立接纳；A2补块见[a2-validation.md](a2-validation.md)，待接纳剩余范围。FINAL20尚未开始。
本阶段只迁移工程、描述符和公开错误处理，未修改S2数学、事件、槽数或CorePlan分工。

## 最终候选与调用链

- 生产源码：`54db4f4c2c0450e315875cafc1a9658ba98c804c`，分支`codex/flash-kda-fwd-c32-experimental-a3`。
- 实验wheel：`flash_linear_attention_npu_experimental_a3-0.1.0.dev0+9c537b2012b6-py3-none-linux_aarch64.whl`。
- wheel SHA256：`47016313b87dd879641d01a0c1b0cf723b5d8f8e4ad2118450f0dd9c3fe43242`，RECORD为957行，956项有哈希，均核验。
- 单packed数学ELF SHA256：`31165f3edff416e25520c7f3c3872baf1a88e090acbf72a0e08818fa58311e28`，逐字节等v7；内含28个SDK key，实际默认20选key0..13。
- 正式S2对照wheel SHA256：`ea593098c422ef97388ffaa595ffc1df7d789bc5034bb3ce09724b7dcdb358e4`。
- Python→实验Stable dispatcher→两段新ACLNN→单OpType `FlashKdaFwdC32`→Host能力/168B packet→模板key→全量C32。
  实验与正式包安装在独立venv-v8；逐case maps及dladdr证明实际provider分属各自vendor。
  strace的真实open及原CSV的selected kernelName连通同一packed ELF；没有通过正式KDA或C64回退。

14个whole/tail族的447头、61原文件经可逆重命名后逐字节等冻结9011数学来源。
实际完整SDK构建含20/24共28 key；仅20/40已上板，24/48未测，公开默认保持20。
SDK为CANN9.3.0.P009，设备Ascend910_9362/arch2201；实际UB196352/L1524032/L0A65536/L0B65536/L0C131072。

## 实际精度、路由与失败出口

`main-17-v8`：17个正常公开请求，覆盖全部14族和返回首族的动态cache；17 whole、96 head、1920个序列首/尾/tail窗口原case508 mixed全通过，attention非有限0。
所有输出与当次真实S2输出及已接纳S1/S2输出uint8相同；32组NaN/123 poison检查、input/output/workspace前后哨兵通过。
FP64是实际原输入对应的已验golden存储复用，不声称本阶段fresh重算；每个输入bank、golden容器和实际输出均保存文件及logical storage SHA；受限ZIP reader重新读取46个容器13,093,119,591字节、147个storage成员/164个tensor记录，逐项核对引用。额外offset补验容器另有独立index。
S2输出在新actual容器内与actual共享storage是经当次uint8比较后的无损去重，不是拿旧PASS代替执行。

首个8K例独立覆盖47个Python拒绝、54个ACLNN直接负向descriptor。workspace null/size减1/输入别名/输出别名/null executor逐poison验证；失败后同一准备句柄修正workspace成功。
额外`offset-device-v8`使用全部七个输入的512B前后哨兵和非零storage_offset连续view，实际输出/原mixed通过，输入parent与metadata不变。
同一补验真实拒绝不同NPU的dt_bias和workspace，同句柄改正device重试成功；正式先import再experimental的反向顺序及所有别名身份通过。
unsupported请求不隐式转dtype、不连续化、不新增数学预处理launch；错误码与目标SDK宏见errors.md。

## 完整性能

同A3/Phy14/session/原输入，ai-core=off、warm2/repeat5，正反顺序三轮；不插桩数学核。
856个原始task、548个完整调用、154个C64有序三元组、315个正式性能样本全部对账。
C64每调用连续Prepare/H/Finalize先sum再median；每个C32窗口只有一次完整实验task，尾处理全部计入。
下表是各组三轮median的范围，单位us；倍率为同轮C64完整median/新C32完整median。

| case | 新C32 us | C64完整 us | C64/新 | S2/新 |
|---|---:|---:|---:|---:|
| h4-t8192-dense | 408.772–411.012 | 1190.396–1197.376 | 2.897–2.923× | 0.995910–1.001955 |
| h4-t16384-varlen | 1098.938–1108.838 | 2075.958–2080.479 | 1.872–1.893× | 0.997092–0.997980 |
| h4-t131072-varlen | 8811.184–8876.063 | 17081.999–17087.099 | 1.925–1.939× | 0.999673–1.000436 |
| h8-t131072-dense | 10580.809–10940.341 | 24722.426–24736.966 | 2.260–2.338× | 0.997895–1.004149 |
| h8-t16384-varlen | 1511.010–1511.409 | 2903.782–2907.922 | 1.921–1.924× | 0.997777–1.000014 |
| h4-t16385-tail-dense | 824.184–826.744 | 2461.691–2468.931 | 2.983–2.996× | 0.997532–1.001189 |
| h8-t8193-tail-varlen | 755.385–761.564 | 1479.330–1482.310 | 1.946–1.959× | 1.004623–1.019143 |

S2/新范围约0.99591–1.01914，属于本轮迁移控制；数学相同，不宣称工程改名取得算法收益。
这些7项不是FINAL20，也不能替代最终同一experimental版本20项验收。

host wall独立计量，包含Python/dispatcher/metadata、缓存、workspace分配与同步，非kernel时长：

| case | 新入口warm wall三轮median范围 us |
|---|---:|
| h4-t8192-dense | 644.86–650.94 |
| h4-t16384-varlen | 1362.96–1369.31 |
| h4-t131072-varlen | 9073.84–9139.66 |
| h8-t131072-dense | 10806.32–11178.30 |
| h8-t16384-varlen | 1765.70–1768.71 |
| h4-t16385-tail-dense | 1039.68–1045.83 |
| h8-t8193-tail-varlen | 1006.13–1016.00 |

每case result.json保留实际workspace bytes、GetWorkspaceSize、workspace_prepare、launch_and_sync分段。
这些分段在poison诊断中采集，workspace_prepare包含初始化哨兵和故意错误调用，不作为普通allocator或生产setup独立耗时。
普通warm wall包含allocator成本，未做不可靠减法。原task CSV及所有call/sample均保留，不剔除慢样本。

## 复现与证据

远端根：`/data/codex-flash-kda-fwd-c32-s3-a3-20261207`。
本地完整交付：`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/flash-kda-fwd-c32-s3-20261207`。

- `main-17-v8/analysis/summary.json`、`measured-samples.csv`和原始`profile/**/op_summary_*.csv`；原guard、launch与逐case result。
- `actual-storage-index-v8.json`：每个实际张量容器/键/storage、无损alias、原输入和FP64引用；大型原件不重复复制。
- `source-build-package-v8-binding.json`与`build-v8-inputs.tar.gz`：编译源/Git、实际构建、wheel、maps字节链。
- `wheel-v8-verification.json`、SDK实际key映射、目标头/工具链、offset补验result和真实ELF open trace。
- `tools/run_migration.py`、`validate_public_migration.py`、`analyze_migration.py`复现设备/精度/全raw统计；`freeze_s3_handoff.py`只用stdlib重读归档存储，不创建NPU上下文。

正常build沿用experimental框架；必须在新私有环境安装实验wheel与已冻结正式S2对照wheel，保留二者独立vendor。
无trace正式性能与strace补充装载证据分离；补验不作为性能样本。

## 已知失败与未证明范围

失败版本、wheel、venv与日志原样保留：v2外来占卡导致guard退出；v3误拒普通format0；v4对SDK cache-wrap解引用导致SIGSEGV；
v5 flat storage InferShape失配；v6 SDK接受returned size减1；v7额外连续offset输入CreateView拒绝。分别修正到v8，未把这些失败批次当有效性能。
v7的主17项本身有效但非最终版本；最终表只取v8。SDK packed新opName导致的解析首错，以及归档wheel purelib前缀解析失败，均仅CPU修正后重读相同raw，不为parser重跑NPU。

Linux CPU契约/共享框架29测试通过；Windows同类framework临时短路径大小写判断失败保留，不为此放宽路径安全检查。
A2本阶段尚未编包/上板，不称两平台均通过；实际24/48、额外逐核ready/FREE因果诊断、ATK/MSS均待补。
原FP32辅助末态strict旧8失败仍单列，当前新接口拒绝末态和训练保存值，仅attention-only。
旧S2分支/私有v5包/原八项和全部原始资产保持可恢复；未经协调接纳不进入FINAL20，不标总体目标完成。
