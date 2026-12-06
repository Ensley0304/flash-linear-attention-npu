# KdaC32H4DenseShortTail（尾块候选，未验收）

内部A3 C32完整前向 `h4-dense-short-tail`，BF16 q/k/v [T,H,128]、FP32 g及beta、原始A_log/dt_bias；固定零初态且仅attention输出。模板标识8，按OpType和单选TilingKey共同识别。

T按每seq的ceil(span/32)处理；只有不满32行的尾块在同一MIX启动内局部补零，计算后只搬出有效行。原七个对齐内核及证据保持独立，不能将其通过结论套到此新Tail候选。

能力/真实与虚拟索引、workspace、FREE及排空、原CPU FP64/mixed和公开路由验收见仓库docs/kda-c32-autonomous/T-GENERALIZATION-TAIL-DESIGN.md。源码由generate_native_adapters.py/native_adapter_specs.json生成；数学头 `chunk_kda_fwd_32_native_h4_cube_corr_tail.h` 是显式尾块兄弟版本。当前没有NPU通过声明。
