# S0 输入广播与抽取批处理（独立精确候选）

规则V2；进入06，不改Stage、公式、分核、生命周期或数值断点。自审通过。
相对准确G5只改变S0输入指令发射，开关KDA_C32_GATE_INPUT_BATCH默认false。
不与W/U数值重排捆绑；先在原FULL严格uint8和原CPU/mixed验证，再单独测FULL A/B/A。

dt_bias原来32次128元素Add，替换为两个mask64/repeat32的Add，分别覆盖每行前后64列，
dst/src0 repeatStride16个32B block、src1 repeatStride0；每个元素仍只做原来的同一FP32 Add。
重复次数32、stride16均在原API约束内，输入/输出32B对齐，跨行无重叠。

beta原来32次UB GetValue+SetValue，改为建立32个byte-offset索引后一次FP32 Gather。
索引为(row*heads+head)*4，只读本次DataCopy已装载的rawBeta有效区间。
复用尚未活跃的gateScratch前128B，不增加UB。S→V事件先保护索引标量写；
Gather后PIPE_V退休，之后才允许gate activation写同一scratch。
beta/gamma/anchor的原址、dtype和最后读完全不变。

仍保留原始31步inclusive prefix及其每步顺序，不重做旧的五级parallel scan，
不改变Exp、Div、归一化或任何BF16 cast。候选预期减少S0 Scalar/V发射，
收益必须作用到真实FULL；S2pack已证明过“降低pipe占比却无FULL收益”，不作类推。

构建：build_selected.py --gate-input-batch --variant-tag ginput；七配置/八项沿原cases.json。
第一轮H4短dense/H8短dense最小精度与性能；通过后扩展。失败或无收益保留准确回退。
P12控制和W/U若后续评估同一精确改动，必须分别显式命名/计量，不能把P12或W/U收益混入S0。

H8/T16384 dense 已通过真实FULL输出/末态uint8和fresh原CPU FP64/mixed。
独立同context A/B/A Task Duration中位数2544.631/2490.309/2548.231µs，
收益约2.2%；完整C64中位3032.080µs，倍率1.21755，远未达到目标。
其他七项和反向尚未验收；cases.json未采用。见evidence/round-02/s0-profile。
