# F 状态驻留 L1 的完整前向方案

目标八项1.8×未达。四槽低秩版本已完整实现和实测，详round-06；不是从半套实现推断失败。
H4列分片反而慢约4%，H8原P12也慢于G5。下一主变量是取消递推状态的逐chunk GM/Vector往返。
本页是下一完整实现约束，不能当作已有FULL或性能结果。

## 本机9.3 SDK依据

目标A3实际为Ascend910_9362，编译dav-c220对应`__NPU_ARCH__==2201`。
以下均是`/usr/local/Ascend/cann-9.3.0.P009/asc/`的实际安装源码，非新架构文档外推：

- `include/basic_api/kernel_operator_fixpipe_intf.h`约106–123行：2201提供LocalTensor目的Fixpipe，L0C→L1。
- `impl/basic_api/kernel_operator_fixpipe_intf_impl.h`约157–173行：目的位置L1时调用L0C2L1实现。
- `impl/basic_api/dav_c220/kernel_operator_fixpipe_v2_impl.h`约44行后：L1目的要求NZ格式；
  约165–186行列出float→bfloat16_t受支持；约344–364行明确dstStride单位32B和F322BF16指令。
- 同文件约190–210行：2201的L0C→UB不支持，不能凭空让Vector读取Cube的片上新态。

因此选`Fixpipe<bfloat16_t,float,CFG_NZ>`，m=n=128、srcStride=128，
dstStride=128（128行×16列×2B/32B）。消费该L1结果之前必须FIX_MTE1依赖。
输入退休、L0C重用、L1覆盖分别建立实际依赖，不复用同一个“完成”标志假设全管线完成。
本地ignored outputs/round-state-resident/sdk保留上述原文件，hash/行段随组件证据归档。

## 数学与producer

采用已通过CPU短/长/弱门控可行性及NPU完整短模型的Fbf16方向：

```
W = BF16(M @ BF16(beta*Kplus))
U = FP32(M @ BF16(beta*V))
F = BF16(diag(gamma) - Kres^T W)
Hnext = BF16(F H + Kres^T BF16(U))
Y = BF16(U - W H)
O = BF16(Qplus H + A Y)
```

新态两次MMAD同L0C累加，再一次BF16 Fixpipe到L1。与旧V2分别计算B再Vector Add的
FP32加法顺序可能有微小差异，必须重新验原FP64/mixed，不能仅沿用旧通过结论。
不物化B，producer的同一个U累加器分别Fix FP32 U与BF16 U，另算Kres^T W的FP32临时值。
producer owner构造F后MTE3真退休发布SolveEpoch；Cube可继续下一job，不再等第二轮Ucast/B join。
继续沿用两AIV交替owned准备和未来lease前预发peer当前join的已验协议。

四槽record建议原180KiB保留，Fhi复用原State字段148..180KiB；W=180、U=188、Ubf=204，
record总212KiB。F临时FP32占原Delta84..148KiB，与Fhi不alias。
Qplus/Kplus/Kres/M/A和metadata格式不变。每head另有独立180KiB消费者scratch，
只供D、Y及初态/可选末态暂存；producer不能覆盖它。

## 批量构造F对角，避免每job128次Scalar修改

一次launch由初始化写32KiB BF16 identity到GM，producer owner在F阶段将其读到StateUb0..32KiB。
不能假定这块UB的mask跨Prepare存活：Prepare会覆盖StateUb，所以每job重新读GM常量。
Gamma仍在MetadataUb40..44KiB；Brcb的rows临时放32..36KiB。
Fraw FP32放44..108KiB，diagGamma FP32放108..172KiB，共不超过原180KiB UB。
分两组64行调用已有PrepareScaledState64<128>，由identity mask×gamma生成diagGamma；
Sub(diagGamma,Fraw)，随后Cast BF16输出复用已经死亡的StateUb mask区。
这避免每job逐元素GetValue/SetValue；所有alias都发生在相应V/MTE读取退休之后。
须用实际Fraw、metadata验证对角/符号和RNE，不能只看FULL nrmse。

## consumer片上状态及数据布局

每head一个consumer，首先P16/H4、P12/H8，不混入列分片。L1规划144KiB：
W0..8、Q8..16、Kres16..24、A24..26、Y32..40、Ubf40..48、F48..80，
H0=80..112、H1=112..144KiB。两代H完全驻L1，只有初态和可选末态经过GM。

L0A64KiB：D的W=0..8、E的Q=8..16、KresT=16..24、输出A=24..26、F=32..64。
L0B56KiB：旧H0..32（D/E/F共用一次加载）、Ubf32..40、Y40..48。
L0C128KiB：E/O0..16、D32..48、新态64..128。
不用现有ConsumerL0Slots，避免其5个M_MTE1加TPipe预占3后又强迫额外state走M_S；
新的专用事件管理只分配所需类别，预算先枚举并保持每个Set/Wait/Release平衡。

每chunk：加载产品及旧H→D并通知Vector→E→F×旧H→KresT×Ubf累加新态→
Fix BF16新态到另一代L1→等Y→A×Y累加E并Fix输出。
独立operand槽允许Vector算Y时Cube做状态更新，不能插入不必要的Scalar全阶段等待。
新H在下次LoadData前等待FIX_MTE1；oldH的L0B在F读完前不能覆盖。
下一chunk写E之前须等上一输出Fix读取完对应L0C，下一产品MTE2覆盖L1前须等旧MTE1读取退休。

Vector每chunk只读D/U的16行，Sub/Cast写Y并发布通知；没有gamma×H、B Add或状态R往返。
初态一次由Vector舍入写独立GM暂存，Cube读入H0；可选末态只在最后一次额外Fix BF16到GM，
Vector转FP32导出。正式模型export=false省掉此项，辅助strict FP32末态失败仍单列。
FREE须在AIC所有record读取和Vector的U读取都已退休后发布，O此时仅使用L1/L0。

## 组件与完整验收顺序

`state_resident_probe`已编译，验证两次F×H+KresT×Ubf、NZ BF16 Fix到L1及立即投影，
第二步直接复用第一步的片上H。FP64 K160/K128 dot界、GM RNE、poison/finite为准。
fixture由CPU从真实NPU因子产生，严格仅组件，不是FULL或速度。首个20job已通过上述全部检查。
正在继续random/zero/basis各640job，检验复用；随后必须完整在线producer/consumer，
不能从组件性能估算1.8或只实现一半就否决方案。

最终仍是原八项fresh CPU/mixed、同场正反向Task、完整C64三task逐调用和、实际路由和正确回退。
varlen三段目标可在原32对齐全局chunk流上于cu边界重置片上H；该分支未实现前继续原G5。
default、上游、其它窗口工作树均不改；goal保持active。
