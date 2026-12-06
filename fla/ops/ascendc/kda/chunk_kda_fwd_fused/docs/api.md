# ChunkKdaFwdFused接口

## 公开接口

本算子为内部L0，没有独立公开aclnn导出。Python继续使用fla_npu.ops.ascendc.chunk_kda_fwd，经原Stable接口和aclnnChunkKdaFwdV2 GetWorkspaceSize/Launch；公开参数、默认值、返回槽位及错误码见父算子的[API](../../chunk_kda_fwd/docs/api.md)，本次未修改这些签名。

## L0参数

KdaChunkForwardFused接收q/k/v、g、beta、a_log、dt_bias、optional initial_state，scale、lower_bound，attention与optional final_state目标，optional cu、executor和内部layout。张量dtype、布局、状态形状见[README](../README.md)。旧Fused OpDef的三个内部属性仍为layout、scale、lower_bound，没有新增公开字段。

A3原生选择只在父L2原参数校验之后启用，进一步要求TND [T,H,128] raw BF16 q/k/v、FP32 g/beta/a_log/dt_bias、原八模型、None初态、无末态、scale按FP32等于1/sqrt128及lower_bound=-5。dense的父层零成本reshape和cu=[0,T]沿用，三段cu必须精确匹配目标。共享plan同时用于L0选择和内部host tiling。

七个内部OpDef仅八输入q,k,v,g,beta,a_log,dt_bias,optional cu和一个BF16 attention输出；没有属性、状态或中间量。固定norm epsilon1e-6、beta sigmoid、safe gate(-5)、exp2 gate及原scale，所有数学数据由kernel在线生成。

## 返回与错误

成功返回父接口的原attention/可选输出策略。原生路径不提供final_state；请求末态、非零初态或其它合法属性时选择既有Fused路径。KDA_A3_C32_NATIVE=0只关闭新选择，不改变公开签名。

非法公开参数继续在原L2返回ACLNN_ERR_PARAM_INVALID。内部host对配置、shape、dtype、输出和cu不一致返回GRAPH_FAILED并报告结构化原因，L0 launch-list失败传播nullptr，父层传播实际执行失败；选中原生后遇到构建失败不静默回退。内部无公开aclnn接口，不能单独安装无公开ABI的内部包绕过原ABI校验。

## 构建与验证入口

构建父算子：bash build.sh --pkg --soc=ascend910_93 --vendor_name=fla_npu --ops=chunk_kda_fwd。七个内部OpDef、tiling、kernel和canonical头由依赖闭包包含。通过tests/atk/chunk_kda_fwd的原公开执行器验证；新OPP的公开设备验收尚未完成，状态不借用直调结果。
