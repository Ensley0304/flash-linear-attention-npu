# 已验完整候选接入现有ACLNN

状态：标准公开父包和原ABI门禁已通过；round59已在任务私有venv安装匹配当前Python/Stable与GetUserWorkspace的新wheel，并完成H4/T16384 dense首次公开设备原FP64/mixed及位等检查。其余公开模型、最终性能与ATK仍待验收。直调八项已在round53完成fresh原精度和正反完整性能；本阶段不能借直调对象SHA冒充新的OPP对象。

公开Python、Stable schema和aclnnChunkKdaFwdV2签名/返回槽位不变。策略位于现有L0 KdaChunkForwardFused，原L2已经校验chunk32的norm、beta sigmoid、safe gate、epsilon和中间量约束。只对A3 DAV_2201、已支持八shape、TND连续raw输入、FP32 g/beta/aLog/dt、None初态、无末态输出、原scale和lower_bound=-5采用新实现；其余组合继续既有Fused路径，不新增Python/Stable拦截。

七个已验配置存在同key不同family及不同编译宏，不能把历史key当唯一对象。用七个内部L0算子独立编译保持原编译边界，分别复用canonical NativeH4CubeCorr B2、NativeCuParallel、NativeResident preindex和NativeCuCubeCorr代码。每个薄入口的宏从已验配置生成；不复制数学实现，不开放新的aclnn符号。七个OPP对象必须分别固化实际入口、源码/二进制和路由记录。

内部算子接口仅q/k/v BF16、g/beta/aLog/dt FP32、optional host-value-dependent cu，输出attention BF16。数学属性固定为已经验证的norm epsilon1e-6、beta sigmoid、safe gate下界-5、scale=1/sqrt128，初态零且不导出末态。Host复核TND形状、dtype、cu及本配置H/T；共享纯C++ plan同时用于L0选择与各host tiling，拒绝错误内部路由。没有额外Prepare/变换kernel或CPU数学产品。

GM tiling开头保持已验6个uint64 Config（heads/chunks/dual/hasInitial/exportState/sequences），其后4个int64 cu边界；所有字段都是shape/调度元数据。原kernel读取GM tiling中的Config和cu，不在启动外生成因子。20MIX，workspace为原配置精确字节加CANN系统workspace前缀；硬件同步地址由标准CANN MIX生成包装管理，须实际最小运行确认。

先构建一个H4短dense内部OPP验证生成包装、workspace和同步，再补七配置及现有L0分支与构建依赖。每个内部入口最小host/精度/回退检查后，从正式公开Python→Stable→ACLNN→L0链路跑原八shape及三种固定种子ATK、确定性/内存范围，最后重新测公开链路完整Task与setup成本。保留原C64三task和冻结G5对象供对照；新包仅安装任务私有环境，不覆盖共享base。B4没有路由，其首case硬件失败保持未采用。

阶段检查点：round54保留标准MIX首错和编译；round55保留完整公开父包、原ABI门禁、实际七对象与模板CPU key核验。单选列表实际key均0，编译标识1..7不是运行时key。共享plan131检查、原生七内部op及父Fused静态检视0错误0告警；截至round55，公开包装尚未NPU执行；round59新增下述有限设备证据。用户现授权保留cd71a56c基线继续探索上限，正式适配检查点独立保留，不能将新数学候选混入此包。

正式上板前修正：SDK9.3.0.P009 dav_c220/kernel_operator_common_impl.h的GetUserWorkspace通过KFC系统workspace基址加RESERVED_WORKSPACE返回用户区。host本已分配系统前缀，旧七个薄入口却传raw workspace；现由生成器统一改为GetUserWorkspace再传canonical数学。v2包/对象保留，新标准对象与包单独重编。共享Python还带旧Ascend950-only限制，当前canonical Python/Stable的新私有wheel按标准root setup.py --opp-run构建，不通过运行时猴补丁绕过guard。

Round59实际链路：Python/新Stable/aclnnChunkKdaFwdV2/TryKdaChunkForwardNative/KdaC32H4DenseShort，2次独立完整20AIC/40AIV任务；attention逐uint8等原直调，fresh原CPU FP64/原case508 mixed通过，原±2秒PID守卫通过，未声称public poison。代表warm2/repeat5 C32 median845.435μs；C64三task逐call sum median2485.891μs（2.9404×），仅代表探针，不替代最终八项正反A/B/A。实际加载包位于native-public-venv-v4，msprof必须通过bash再exec以避免venv符号链接被realpath为共享解释器；包身份guard已证实拦住过错误解释器。完整证据见[evidence/round-59-public-first/README.md](evidence/round-59-public-first/README.md)。
