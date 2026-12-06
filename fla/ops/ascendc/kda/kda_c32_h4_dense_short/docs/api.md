# KdaC32H4DenseShort内部接口

## 接口

这是固定配置的内部L0算子，公开Python仍为fla_npu.ops.ascendc.chunk_kda_fwd，经原Stable和aclnnChunkKdaFwdV2 GetWorkspaceSize/Launch调用；不新增aclnn导出或调用签名。参数名称、dtype/shape/ND格式及符号见[README](../README.md)。

## 参数与返回

八输入顺序q,k,v,g,beta,a_log,dt_bias,cu_seqlens，一个BF16 attention输出。无可选状态和属性。模板标识`H4DenseShort`（编译值1）只用于内部选择，不是新的用户参数；其SDK单选列表实际key=0，必须和OpType共同识别。公开条件不满足时回退原Fused；非法用户参数仍由原L2返回ACLNN_ERR_PARAM_INVALID，内部tiling契约错误为GRAPH_FAILED并向父层传播错误，不返回部分结果。

## 执行与状态

使用仓库build.sh --pkg --soc=ascend910_93 --vendor_name=fla_npu --ops=chunk_kda_fwd构建父入口及依赖。通过原tests/atk/chunk_kda_fwd公开执行器验证；不直接单独安装无公开ABI的内部包。原八模型公开链路精度与完整正反计时已跑；三种子ATK/MSS及全属性验收尚未完成。
