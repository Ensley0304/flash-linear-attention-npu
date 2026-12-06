# ChunkKdaFwdFused设计

设计规则版本V2；本次仅接入A3已验完整候选，不改变公开接口、CPU参考、输入工厂或比较器。A5既有实现保留。完整迭代设计及直调证据见仓库docs/kda-c32-autonomous；标准OPP仍需独立验收。

## Stage与数据

raw q/k/v/g/beta/a_log/dt进入同一MIX。AIV在线norm、gate/beta及Prepare，AIC做score/solve，resident状态消费者完成全部H递推和attention写回；没有启动外的CPU因子或新增数学kernel。A3只接原八模型的零初态、无末态属性；其它原合法属性回到既有Fused实现。

| 内部配置 | TilingKey | 数学/调度 | kernel workspace bytes |
| --- | --- | --- | ---: |
| KdaC32H4DenseShort | 0 | NativeH4CubeCorr B2，八槽，40S0，P12/C8 | 7502336 |
| KdaC32H4DenseLong | 0 | 同family，保留本长case原编译参数 | 7502336 |
| KdaC32H4CuShort | 0 | NativeCuParallel，三seq独立状态链 | 10453760 |
| KdaC32H4CuLong | 0 | 同family，保留本长case原编译参数 | 10453760 |
| KdaC32H8Dense | 0 | NativeH8CubeCorr B2，八共享槽，40S0，P4/C16 | 14969856 |
| KdaC32H8CuShort | 0 | NativeCuCubeCorr，40S0，P4/C16 | 20880896 |
| KdaC32H8CuLong | 0 | 同family，保留本长case原编译参数 | 20880896 |

编译模板标识为1..7；SDK对每个只有一个合法值的列表将实际TilingKey压缩为0。七个host GET_TPL_TILING_KEY CPU实算与构建metadata逐项相等，14个薄入口/模板头复制hash与canonical相等。必须以OpType与key共同识别，不能按key合并七个不同对象。

## 配置、workspace和同步

共享纯C++ plan复核H/T/cu并生成六uint64 Config与四int64 cu边界，80bytes是元数据。各内部OpDef独立编译，避免同历史key不同family互相覆盖；每个模板只有表中一个可达key并静态断言标识。

kernel保持canonical family的record/metadata、slot epoch、最后读者、L1状态和Gamma布局；不复制数学实现。host分配表中精确workspace再加CANN系统前缀；七个入口通过AscendC::GetUserWorkspace(workspace)取得用户区后才调用canonical family，20AIC/40AIV同时驻留。标准CANN MIX包装管理系统workspace和硬件同步基址；这是真实AIC/AIV协作，matmul_intf仅提供标准包装所调用的clearWorkspace声明，数学仍是已验低层MMAD。新包装必须实际验证，不能借编译通过推断同步正确。

## 分层及构建

策略在既有L0 TryKdaChunkForwardNative，父L2和Stable职责不变。native各自单向依赖canonical Fused源码用于头文件复制和打包；Fused按普通列表注册七个内部OpDef，不反向建立source-copy依赖环。生成器维护薄入口和注册，源码参数表维护编译配置，shared host处理器拥有shape/dtype/metadata/workspace检查。没有新增公开aclnn导出。

## 验证矩阵与状态

共享plan CPU131项正常/异常检查通过；标准MIX/host与公开父包编译、原ABI门禁通过。正式配置有显式模板标识和经SDK计算的实际key0。round61已用新v5包完成原八模型的正常公开调用、原CPU FP64/原mixed、48head/384序列起始窗、实际七OpType路由、C64和原G5完整正反计时；没有以直调证据代替公开运行。新包28个.o只更换H8 dense一个，六个C64对象和其它六native对象逐字节相同。

全部C32为一次20/40 MIX，原八模型output_final_state=false；attention与已验峰值直调逐uint8相等，公开输出不可注入，因此未冒称public poison。每项独立同chip比较，warm2/repeat5，C64每call有序P/H/F先sum再median，原±2秒PID守卫通过。另记录两次正常native调用的torch allocator峰值和首/再次调用wall，排除后续G5/C64；用户workspace表不含CANN系统区或整进程HBM。完整数据见仓库docs/kda-c32-autonomous/PUBLIC-H8-B2-PERFORMANCE.md。

v4和cd71被冻结作回退；env0原Fused的H4短dense回退已单测。其它属性回退、三种子ATK、完整确定性/MSS、整进程HBM及包括初始化的进程冷启动仍待验。辅助FP32末态strict仍8失败，不能把新native扩展到导出/非零初态接口。round59首次接入和round60原七数学公开基线均保留原件。
