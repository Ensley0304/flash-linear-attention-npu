# S3 A2跨平台补验

2026-12-07。A3真实20/40部分已经协调独立接纳；本A2补块实现和功能门禁已收口，待协调接纳S3剩余范围。FINAL20尚未启动。
生产源码保持A3已验54db/交付302d的字节，本分支只新增验证工具和说明，未改Host/ABI/内核数学、dtype、事件、槽或CorePlan分工。

## 实际范围

| A2软件栈 | 实际完成 | 精度 |
|---|---|---|
| 910B3，CANN9.2.0，Torch2.14.0+cpu / torch_npu2.14.0 | 完整28模板编译；正常Python/新ACLNN H4T1、冷/热cache、metadata、非零input offset、2 poison和workspace守卫 | 1whole / 4head / 40窗原mixed过；NF0 |
| 910B3，CANN9.3.0 weekly，Torch2.9.0 / torch_npu2.9.0.post9 | 完整28模板编译；17请求覆盖14whole/tail族，83次完整调用；冷/热/变T、cu、H、返回首族及legacy环境忽略 | 17whole / 96head / 1920窗原mixed过；NF0 |
| 另一台910B3，相同CANN9.3 runtime库SHA及相同A2 wheel | 真实双NPU输入/workspace/current-device拒绝，同句柄修正成功；全部7输入连续512B offset、Host metadata offset及哨兵 | 1whole / 8head / 80窗原mixed过；NF0 |

9.2只声明已实际运行的短例，不把另一栈的14族运行扩写为9.2全部实测。两台独立A2编译均包含20/24共28个实际SDK key；仅20/40上板，公开默认20，24/48仍待补。
实际Host查询arch2201/AIC20/AIV40、UB196352/L1524032/L0A65536/L0B65536/L0C131072。
原接口T1..131072及原生C32 tail保持；不使用旧正式KDA或C64后备。

## 包与实际加载

CANN9.2 wheel：`flash_linear_attention_npu_experimental_a2-0.1.0.dev0+a5bc1e2efe16-py3-none-linux_aarch64.whl`，SHA256 `394557bfcc2dca35f76c4b4bf3b9c61f811b970a04a56b04682274e68d2095df`。
其packed ELF SHA256 `de298f1d343b23127eb4fc839ca3ec756f9c54618c0dcb2d0d2562e13c55c998`。

CANN9.3 wheel：`flash_linear_attention_npu_experimental_a2-0.1.0.dev0+396bfcca4616-py3-none-linux_aarch64.whl`，SHA256 `bb0e47bbbe2028cd795f729f4acee46ceb246999223d481c498c83fa839cbd17`。
其packed ELF SHA256 `514999510a22f5f07dca18a010c38f21bcb4138ce93df13750952f19b12e0175`。

每wheel的RECORD精确为957行，其中956项有哈希，RECORD自身空哈希；956项zip及实际安装文件均逐项核对。
CANN完整编译输入、两份实际wheel、真实SDK头/编译器/运行库身份、源码854 tracked字节对Git302d、build/CPack/installed ELF、5个实验mapped库均保留。
双设备补验的两新ACLNN符号经dladdr定位实际私有provider，strace记录实际实验ELF open，文件SHA连通对应A2 wheel。

83个主表task全部对账，每个同步完整调用对应一task，selected key0..13全部覆盖。
本SDK导出的Task Type及OP Type列为N/A；MIX配置由实际模板MIX_AIC_1_2、packed元数据及raw Block20/Mix40共同核对，不捏造列值。
全部原task保留，未筛选；raw-host epoch未标定，按同步顺序及唯一身份逐行对账，不硬套时间戳containment。
主批原±2秒守卫不变，没有外来进程进入有效窗口。双设备trace为独立诊断，不冒充性能。

## 原输入与精度链

在A2用原执行器中未经改写的AST函数重建13组CPU raw输入，逐个logical storage SHA与已接纳原输入完全相同；不能只依据seed。
DUT前后实际NPU输入D2H均逐字节核对，输入/metadata不变。新bank容器file SHA与旧序列化版本可能不同，logical storage身份单独记录。
A2正常公开入口只接收七个raw数值输入；FP64、归一化q/k、因子或注意力参考没有上传给DUT。

主17项的真实actual.pt从A2逐字节复制到CPU复核区，file/storage SHA连通原A2文件，重新调用原case508比较器对原FP64逐whole/head/seq首尾及tail窗判断。
比较器模块SHA仍为`a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2`，阈值未动；FP64复用准确原输入对应的已验存储，未冒称本轮fresh生成FP64。
全部19个正例（17主例+9.2短例+双设备offset例）均与对应A3实际输出uint8相同；原mixed独立比较实际A2输出，不复制旧PASS。
主批32 poison，54个C直调负向、47个Python负向通过；额外9.2短例2 poison。全零/漏head负控制仍失败。
workspace null/size-1/输入或输出别名/null executor后同句柄改正通过；双NPU额外输入、workspace和current device错误实际返回161002，改正后同句柄成功。

## 原始材料与复现

本地交接：`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/flash-kda-fwd-c32-s3-a2-20261207`。

- `a2-162/evidence/main-17-v2/analysis/summary.json`及根目录`A2-162-functional-op_summary.csv`：83原task/83调用、实际key与全raw映射。
- `a2-162/evidence/actual-storage-index.json`：17实际输出/13输入bank容器与logical storage；原FP64引用在A3，分开读取验证。
- `CPU-reviews/`：真正读取A2复制actual的17+1+1原mixed收据及原模块/黄金引用SHA。
- 各节点`toolchain-evidence/`、两份`build-inputs.tar.gz`、wheel与源码/build/runtime字节绑定。
- `a2-183/`：真实双设备错误、offset、provider和ELF open trace及实际PT；SDK runtime两关键库与主A2逐字节同一。
- `prepare_a2_banks.py`、`validate_a2_public.py`、`run_a2_functional.py`、`analyze_a2_functional.py`、`review_a2_on_cpu.py`、`freeze_a2_functional.py`和`validate_a2_devices.py`为可复现验证入口。

这是功能迁移门禁，未运行warm2/repeat5性能循环、未加载不准确S2 A2包、未声明任何A2/C64或跨平台加速比。
raw时长保留作调用证据；A3已验性能和八项回退不改。最终性能矩阵留到S3全部接纳之后。

## 保留的失败与边界

- 第一台A2的9.3P008运行库缺libhccl，按现场完整9.2工具链运行；私有venv缺ensurepip采用without-pip，补齐私有psutil/packaging，未改系统。
- 9.2完整编译后wheel封装遇setuptools/旧packaging接口冲突，私有依赖修复后用正常实验framework重新封装已有有效.run，未重刷数学编译。
- msprof直接启动私有Python时出现ModuleNotFoundError，standalone另需显式vendor路径；原失败保留，后续使用显式私有解释器的shell wrapper及唯一vendor。
- 外来作业进入第一台A2的2号/4号卡，守卫在创建新上下文前退出；后续改用另一台健康空闲卡，不触碰外来进程/卡/服务。
- Torch2.9没有诊断属性allow_internal_format，仅测试工具按实际属性可用性处理；公开实现不变。
- msprof可在应用非零退出时返回0，新runner独立检查应用exit code和全部case回执；该失败批次不接纳。
- 一次CPU复核在实际PT复制结束前启动，只得到部分范围，未作完整17项结论；保留原日志，增加完整数量门禁，复制确认后重新实际读取全部17项。
- 双设备可见列表7,5在该运行栈aclInit报107001，改5,7后通过；首错在算子调用前，不归为内核精度或有效性能。

真实24/48、额外逐核ready/FREE、ATK任务/MSS仍待补；使用原ATK比较器不等于完成ATK ST。
辅助FP32末态strict旧8失败仍单列，新接口只支持零态attention-only，拒绝末态/训练保存输出。
有效NPU批次已结束，失败/阻塞批次分列，当前不保留本方NPU上下文。A3生产54db/交付302d/v8及S2回退保持冻结。待协调亲验A2范围，再下发FINAL20。
