# 错误路径与目标SDK证据

当前目标为A3 CANN9.3.0.P009。接口返回ACLNN状态与结构化EZ错误码分开，用户参数问题在根因层报告；L0/外层传播已发生的失败，不新增通用内部错误冒充用户错误。

实际include为`op_common/log/log.h`，原头SHA、宏完整正文/Arglist/REPORT_PREDEFINED_ERR_MSG编号记录在交付`SDK-error-macros.json`。Host/L0/L2的P009真实编译及最终包依赖链独立保留。下表官方920beta2资料URL只说明公开语义，目标版本是否有宏以P009实际头和编译证据为准。

| 编号 | 根因宏 | 语义字段（精确Arglist见目标头原件） | 官方语义来源 |
|---|---|---|---|
| EZ0004 | `OP_LOGE_WITH_INVALID_INPUT` | op_name,param_name | [公开资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0004-Invalid_Input.md) |
| EZ0008 | `OP_LOGE_FOR_INVALID_SHAPE` | op_name,param_name,incorrect_shape,correct_shape | [公开资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0008-Invalid_Argument_Tensor_Shape.md) |
| EZ0017 | `OP_LOGE_FOR_INVALID_FORMAT` | op_name,param_name,incorrect_format,correct_format | [公开资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0017-Invalid_Argument_Tensor_Format.md) |
| EZ0019 | `OP_LOGE_FOR_INVALID_DTYPE` | op_name,param_name,incorrect_dtype,correct_dtype | [公开资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0019-Invalid_Argument_Tensor_Dtype.md) |
| EZ0024 | `OP_LOGE_FOR_INVALID_VALUE` | op_name,param_name,incorrect_value,correct_value | [公开资料](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/maintenref/troubleshooting/docs/zh/error_code/Operator-Errors/EZ0024-Invalid_Argument.md) |

本算子未新增EZ0001/EZ0002/EZ0003/EZ0005/EZ0006/EZ0007，也不使用通用E*9xxx代替用户参数错误。公开Python的TypeError/ValueError/RuntimeError在发起调用前验证unsupported能力；ACLNN独立验证空指针、shape/dtype/ND/连续性、实际设备、storage范围/别名、固定属性、cu/canonical索引和额外返回槽。

实际负向首错、字段、返回状态和workspace/executor清零必须由本实验入口真实采集后归档；当前源码/SDK编译证明不代替运行日志。设备被外来进程占用而守卫退出、Torch包装层格式误拒绝以及后续修正分别保留，不算新内核精度/性能通过。

公开头随目标SDK按C++编译、导出C ABI。额外C11预检停在目标`aclnn_base.h`的`<cstdint>`依赖，不属于本次已承诺的C源兼容门禁；原日志保留，未修改SDK或自造基础类型绕过。


v8真实20/40收据：main-17-v8首个8K case有54项ACLNN直接负向descriptor、47项Python拒绝；所有32次poison调用均验证workspace null/size-1/输入别名/输出别名/null executor，且同句柄更正后成功。
offset-device-v8另验证不同NPU输入和workspace，workspace错误实际状态161002，修正device后同句柄成功。错误message/状态及workspace/executor清零逐项保存在result.json；未根据静态宏推断运行通过。
