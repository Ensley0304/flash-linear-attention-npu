# KdaC32H4DenseShortTail内部接口

沿原公开Python/Stable/aclnnChunkKdaFwdV2进入，内部八输入q/k/v/g/beta/a_log/dt_bias/cu和一个BF16 attention输出，没有新增公开C ABI。共享plan选择`H4DenseTailShort`并保留实际cu；Config仍80bytes。无初态/末态导出，原属性guard保留；其它合法属性采用可靠后备。非法参数仍返回错误。

此候选尚待真实NPU精度、公开poison/canary、实际OpType/对象SHA和完整性能验收，不把对齐路径的旧数据当作Tail数据。
