# ChunkKda C32 接口与支持范围登记

> **验收范围**：以[四个固定性能case](performance-cases.md)为准，不再使用历史1K范围。

版本V2，2026-12-01。此文件登记当前设计输入，不新增或修改公开算子签名。正式入口需与现有C64及CP调用链冻结。

当前主线 A3 路由仍拒绝 `chunk_size=32`；本文件的 A3 范围是候选目标，开发状态见 [implementation-status.md](implementation-status.md)。

## 已确认模型case

|项目|取值|
|---|---|
|SoC|Ascend910_93 / DAV_2201|
|候选chunkSize|32|
|对标基线chunkSize|64|
|B|1|
|head数N|4或8|
|Dk/Dv|128/128|
|S|16384或131072；固定算子输入，不自行再除PCP|
|目标|同条件耗时≤现有C64的50%|
|C32调用边界|完整前向恰好一次融合 kernel launch；Prepare/FwdH/Finalize 及 S0—S8b 只是这次 launch 内的逻辑阶段|
|CP|必须保留已接入CP路径的状态与输出语义；中间通信位置待核对|

q/k/v逻辑shape为[B,S,N,128]；kernel中按(batch,head,chunk)寻址，不因此承诺公开接口只支持该物理layout。q/k/v和attention输出BF16是参考现有A5注册文件的候选dtype，需与目标C64实测输入一致；gate/beta支持范围、布局和可选属性以最终调用合同为准。

## 源码接口参考

现有ChunkKdaFwdFused的host注册输入：q/k/v、g、beta、a_log、dt_bias、可选initial_state、可选cu_seqlens。输出attn_out、可选final_state；属性layout、scale、lower_bound。

源码声明q/k/v/attn_out为BF16；g/beta为FP32或BF16；a_log/dt_bias/initial_state/final_state为FP32。现有注册AddConfig为ascend950，不代表已经支持910_93。本次不复制或改变其C++/Python签名，不伪造910_93已上线入口。

## 内部精度契约

已确认：UB持久state使用BF16双buffer，更新算术FP32。初始FP32 state转换BF16；末态BF16转换FP32仅改变表示类型，不恢复量化精度。Cube BF16输入FP32累加，具体中间cast见design.md。

## 需要冻结的兼容项

1. 实际C64基线函数、commit、目标kernel集合与调用入口。
2. 输入S的分布式含义；不得仅根据PCP名称推断。
3. CP通信前后是否依赖每C64边界的state、w/u/v_new等辅助结果；C32必须实现等价适配，否则保留原三段式CP回退。
4. raw gate激活、beta变换、Q/K norm、epsilon、scale/lower_bound与use_exp2的实际语义。
5. final_state开关、initial_state为空、tail/varlen/输出布局的正式范围及错误处理。
6. 精度阈值和state精度是否满足CP合同。

本设计先针对上述定长模型case；其他形状/布局不宣称已支持，不在host静默接受后计算错误结果。未支持路径应沿用既有fallback或已定义错误行为。
