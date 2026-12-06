# KdaC32H4DenseShort设计

本配置与直调已验`h4-dense-short`数学一致。Stage为raw输入norm/gate/beta与Prepare、score/solve、完整resident H递推及attention输出；复用canonical `chunk_kda_fwd_32_native_h4_cube_corr.h`，不复制数学实现。地址、slot、epoch、L1状态和最后读者沿该family实现；标准CANN包装负责系统workspace和MIX同步基址；入口通过GetUserWorkspace取得系统保留区之后的用户workspace，再调用canonical family。

共享host plan以`H4DenseShort`复核原H/T/cu，Config为六uint64后接四int64边界；固定无初态/无末态、20AIC/40AIV。工作区精确字节由WorkspaceBytes返回，host再加CANN系统前缀。kernel静态断言编译标识1；SDK单选列表实际key=0，host GET_TPL_TILING_KEY与构建metadata已逐配置相等，没有额外可达实例。

验证矩阵包含共享plan CPU正常/异常选择、标准host和MIX编译、公开链路原CPU FP64/mixed、poison/finite、实际路由、确定性/内存范围、原八shape完整C64对照及setup/wall。当前已跑标准公开原八模型、逐head/序列起始窗、C64与原G5完整正反计时、重复输出和native调用分配峰值；公开分配不可见，未声称public poison。三种子ATK/MSS与其它属性回退仍待验，直调证据不能替代此矩阵。七配置合并设计见父算子的[设计](../../chunk_kda_fwd_fused/docs/design.md)。
