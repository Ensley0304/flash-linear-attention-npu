# KdaC32H4DenseShort

## 功能

内部A3完整前向配置 `h4-dense-short`，由现有KdaChunkForwardFused选择；无新增公开aclnn接口。所有Prepare、状态递推与输出在一次20MIX中完成。

## 输入

q/k/v为BF16 TND [T,H,128]，g为同shape FP32，beta为FP32 [T,H]，a_log为FP32 [H]，dt_bias为FP32 [H*128]。cu为可选INT64 [0,T]或[0,T/8,3T/8,T]，作为host ValueDepend元数据。

## 输出

attention为BF16 [T,H,128]，不导出末态或中间量。

## 属性

内部无属性；固定norm epsilon1e-6、beta sigmoid、safe gate下界-5、scale1/sqrt128、零初态。

## 支持范围

仅DAV_2201的A3配置；H/T/cu严格匹配共享plan的`H4DenseShort`。编译标识1，SDK单选列表压缩后的TilingKey=0；按OpType/key共同选择，没有其它模板实例。

## 已知限制

标准OPP/公开链路尚在验收，不以已测直调对象冒称本入口已通过。B4不在配置表。其它公开合法属性由父L0回退到原Fused路径。

源码由仓内generate_native_adapters.py与native_adapter_specs.json生成；数学复用 `chunk_kda_fwd_32_native_h4_cube_corr.h`。接口、构建与验证入口见[API](docs/api.md)和[设计](docs/design.md)。
