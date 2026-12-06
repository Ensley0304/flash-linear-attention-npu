# Fresh direct八项完整验收

fresh direct acceptance: current canonical source seven byte-equal objects, eight original CPU FP64/mixed, same-chip G5 brackets and complete C64 task-sum median with original guards and reverse. Public adaptation/ATK still pending

| case | 正向与两次反向C64/C32 | 最低 |
| --- | --- | --- |
| h4-t16384-dense | 2.821823×, 2.856823×, 2.856620× | 2.821823× |
| h4-t131072-dense | 2.855504×, 2.865449×, 2.863511× | 2.855504× |
| h4-t16384-varlen | 1.839948×, 1.837754×, 1.824511× | 1.824511× |
| h4-t131072-varlen | 1.893787×, 1.880685×, 1.900941× | 1.880685× |
| h8-t16384-dense | 1.858249×, 1.863647×, 1.852999× | 1.852999× |
| h8-t131072-dense | 1.829838×, 1.840015×, 1.840540× | 1.829838× |
| h8-t16384-varlen | 1.888639×, 1.875743×, 1.874715× | 1.874715× |
| h8-t131072-varlen | 1.857253×, 1.862891×, 1.863414× | 1.857253× |

全部原FP64/mixed attention、poison/finite、实际加载SHA及原±2秒PID守卫通过，七配置从当前canonical源码重编且逐字节等各自已测对象（round51）。C64每call三task先sum再median，原warmup2/repeat5，C32完整单MIX、trace off；同chip/context/input的原G5正反对照和所有原始CSV/五样本保留。计时中的skip-fp64只用于独立性能进程，八份fresh精度进程均未跳过原FP64。辅助FP32末态strict旧失败继续分列，模型output_final_state=false。

这是直调最终候选验收。正式ACLNN/Stable路由与ATK尚未完成，goal active，原target_accepted占位未改写。原始包SHA256：`7ebae1836cef94585dbfc162f0cdc24a4d39b5ada6fa2acdfb5bcfe6d1499144`。
