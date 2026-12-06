# H8 dense四score核完整控制与供给观察

基线为独立验收的cd71a56c七配置/八模型。正式封装工作独立保存在codex/kda-c32-aclnn-a3（112b66f8），已构建标准父包但尚未安装/设备验收，不混入本树。当前没有额外倍率目标；八项原输入、cu、CPU参考、mixed规则和逐case回退继续固定。

先用原Native合法B2控制：H8×两个V64 band=16个state AIC，另4个score AIC，8个S0 AIV和32个Corr AIV。因子仍每head/chunk生成一次，两个band共享；四槽、原epoch与最后读者/完整H/输出不变。保留当前single-Free、repeat prefix、gate-input/preindex。该控制不是拟议40S0 CubeCorr完整架构，不以其速度否决尚未实现的后者。

从新worktree重编B1 anchor已逐字节等409fdbfa基线对象；B2 trace-off对象为1dd80e03。32/672/16384原CPU FP64/mixed、poison/finite与Gamma全部通过，与B1输出和辅助态均逐字节相等。正向完整Task median 5391.641μs，B1前/后1640.176/1642.836μs；反向B2前/后5374.002/5365.023μs，B1中1656.654μs。两批原±2秒PID守卫无外来进程。C64完整逐call sum median分别3052.396/3047.055μs；本控制明显负收益，不晋升。

诊断专用score-service-trace只在原Native H8 B2/P4启用，新增MTE2_S让真实ready等待退休、FIX_S让score结果/通知退休。只观察原有在线FULL，没有预制因子或H-only。producer每group的原有20KiB trace尾部中field1为ready等待ticks、field2为当前score服务ticks、field3为实际job数；field0保留total，AV原有fields4..7保持。四score每核应处理8*(T/32)/4个job。结果仅本核ticks/比例，不做跨核时钟相减、相加硬下界或未知频率的微秒换算。

观察器会强制退休并扰动流水，不能用其Task Duration申报收益。先核开启后的原精度/与trace-off输出及辅助态逐字节一致，再解读计数。默认开关关闭；必须再次重编B1并确认与cd71逐字节相等，才能继续。原validator、CPU参考和比较器保持不改，额外计数从实际dump的workspace独立解码。

实际观测对象2f2a888f，关闭观测后B1再次重编仍逐字节等409fdbfa。三个尺寸原mixed均过，对B2 trace-off的attention和辅助态均逐字节相等。四个score核各自job数为2/42/1024，等于实际任务域。16384时每核service为47.51–49.16ticks/job，本核service/total为18.24–18.88%，ready-wait/total为80.79–81.44%。这证明该带退休观测的控制中score主要等真实输入，不证明生产版本的固定服务率上限，也不能用其局部周期推导微秒硬下界。

后续完整40S0/B2 CubeCorr设计必须覆盖8head/16state/4score、每head唯一因子、共享record、两band最后读/FREE、原128列源stride、初始化、slot wrap和排空，不能只改Bands常量。E覆盖Corr FIX的独立候选另行保留，不能跨A3全L1保护机械挪DMA/Load或删wait。
