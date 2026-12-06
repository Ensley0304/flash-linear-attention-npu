# 已验完整候选接入现有ACLNN

状态：标准公开父包和原ABI门禁已通过，尚未安装或完成公开设备/ATK验收。直调八项已在round53完成fresh原精度和正反完整性能；本阶段不能借直调对象SHA冒充新的OPP对象。

公开Python、Stable schema和aclnnChunkKdaFwdV2签名/返回槽位不变。策略位于现有L0 KdaChunkForwardFused，原L2已经校验chunk32的norm、beta sigmoid、safe gate、epsilon和中间量约束。只对A3 DAV_2201、已支持八shape、TND连续raw输入、FP32 g/beta/aLog/dt、None初态、无末态输出、原scale和lower_bound=-5采用新实现；其余组合继续既有Fused路径，不新增Python/Stable拦截。

七个已验配置存在同key不同family及不同编译宏，不能把历史key当唯一对象。用七个内部L0算子独立编译保持原编译边界，分别复用canonical NativeH4CubeCorr B2、NativeCuParallel、NativeResident preindex和NativeCuCubeCorr代码。每个薄入口的宏从已验配置生成；不复制数学实现，不开放新的aclnn符号。七个OPP对象必须分别固化实际入口、源码/二进制和路由记录。

内部算子接口仅q/k/v BF16、g/beta/aLog/dt FP32、optional host-value-dependent cu，输出attention BF16。数学属性固定为已经验证的norm epsilon1e-6、beta sigmoid、safe gate下界-5、scale=1/sqrt128，初态零且不导出末态。Host复核TND形状、dtype、cu及本配置H/T；共享纯C++ plan同时用于L0选择与各host tiling，拒绝错误内部路由。没有额外Prepare/变换kernel或CPU数学产品。

GM tiling开头保持已验6个uint64 Config（heads/chunks/dual/hasInitial/exportState/sequences），其后4个int64 cu边界；所有字段都是shape/调度元数据。原kernel读取GM tiling中的Config和cu，不在启动外生成因子。20MIX，workspace为原配置精确字节加CANN系统workspace前缀；硬件同步地址由标准CANN MIX生成包装管理，须实际最小运行确认。

先构建一个H4短dense内部OPP验证生成包装、workspace和同步，再补七配置及现有L0分支与构建依赖。每个内部入口最小host/精度/回退检查后，从正式公开Python→Stable→ACLNN→L0链路跑原八shape及三种固定种子ATK、确定性/内存范围，最后重新测公开链路完整Task与setup成本。保留原C64三task和冻结G5对象供对照；新包仅安装任务私有环境，不覆盖共享base。B4没有路由，其首case硬件失败保持未采用。

阶段检查点：round54保留标准MIX首错和编译；round55保留完整公开父包、原ABI门禁、实际七对象与模板CPU key核验。单选列表实际key均0，编译标识1..7不是运行时key。共享plan131检查、原生七内部op及父Fused静态检视0错误0告警；公开包装尚未NPU执行。用户现授权保留cd71a56c基线继续探索上限，正式适配检查点独立保留，不能将新数学候选混入此包。
