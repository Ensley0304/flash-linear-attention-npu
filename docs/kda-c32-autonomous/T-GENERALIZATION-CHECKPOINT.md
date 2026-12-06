# T泛化候选检查点（开发者阶段完成，待独立复核）

最终交付以[T-GENERALIZATION-DELIVERY.md](T-GENERALIZATION-DELIVERY.md)及100项总账为准。用户当前范围1<=T<=131072；100 whole/600 head/11040窗通过，90native/10fallback、56完整性能、5974raw task全部核算。原八项最低1.8721816×，aux末态strict单列；ATK/MSS未运行。169编译源与4a1b41a逐字节对应；v7g run/wheel及cd71七对象冻结身份已核。本方NPU进程已退出；不开始无关优化，等待独立审查。下面保留阶段历史，里面的“尚未完成”按其记录时点理解。


## 原生尾块进度（2026-12-06，尚未整阶段完成）

用户最初要求0<=T<=131072，最新明确本阶段可限定为1<=T<=131072，不再追加T=0工作；最后不足32行由C32内部尾块处理。新增七个独立Tail SDK family，原七个完整块family保留。v7e包内35个设备对象，原28个与round61逐字节一致；14个native对象（7原+7Tail）身份已核；102份实际CANN src_copy源码与canonical逐字节一致。完整块直接读原输入，只为各序列最后1..31行暂存小tile；整个前向仍一发20AIC/40AIV MIX，尾复制/barrier均计入。

v7e run SHA c613c5dfff3d1ae761aef23042131b1d45b64575d02493a1c5666d84f5699833；wheel SHA acbb2407f74be4d524829a3bac09d88218146592f71b8d0e5f03d61d58f5bd68（16857901bytes，852条RECORD）。安装根/data/codex-kda-c32-t-generalization-a3-20261206/venv-v7e；具体对象见package-v7e/package-proof.json。build/source真实HEAD仍a8e6783+逐文件WIP，不能假称本地Git HEAD。

17个同进程动态T/cu请求通过原FP64/case508 mixed、whole/head/各seq首尾、两种poison、输出/workspace canary、重复调用和非有限0，覆盖全部七个Tail family及1/32/33/65/96/8193/16385。原±2sec外部干扰守卫通过。455个raw task完整消费：同步串行调用按native1或C64有序P/H/F三条核算，不过滤cold/warm/canary；长采集的设备与主机时间戳偏差逐调用保留，不谎称严格timestamp containment。首版timestamp解析失败和原采集保留；无重采样，analysis-ordered-v2复算全部455条。H4 T16385 dense约2.893x，H8 T8193 dense约2.156x；H4极不均衡cu长例约1.718x，非统一1.8x。

T=0作为历史兼容检查已结束：先发现SDK ZerosLike返回flat storage view，v7f修复reshape后又发现strided output含更大storage，v7g改用私有shape descriptor再zero+reshape。24组空输入/初态/末态/空cu的公开精确语义、poison/canary通过，57条全raw=1显式正长度anchor+56条状态操作；另12组attention-only空请求48次只产生1条anchor，无空请求设备task。原始失败和时间戳解析失败均保留。此项无需继续投入，不作为正长度阶段门槛；v7g所有14个native对象逐字节等v7e。当前v7g已完成22个正常对齐请求：原FP64/mixed、真实指定family、完整计时和原±2s守卫均过，1974个raw task全核算。下一项H8 T65536 dense在imports之前检测到共享芯片外来进程而安全中止，未启动该项NPU；这批22项不重算，只换空闲芯片补余6项。所有相邻C64/C32组五个比率均纳入最低值（包括g2/g3），不只保留旧四个比率。H4 8K var本批最低1.7858x，照实保留，新增T无统一1.8x承诺。完整尾边界与其它回退矩阵仍在运行，阶段不标complete，不启动无关优化。

## 以下为v6d历史记录

基线保持e8781d940527c6f92830e90200ffe6f6d2b1ce96公开H8-B2；cd71a56c协调已验直调基线独立冻结。本候选分支codex/kda-c32-t-generalization-a3，只改变T/cu能力判定和完整C64后备，七native/全部28设备对象逐字节等round61。不能将候选自检称为协调验收。

CANN9.3.0.P009/A3 Ascend910_9362，独立venv-v6d。`.run` SHA7f460017a7a8228e6d451ecbd0a407ec16d08e1b7c233c43c649a9915280e86c；wheel SHA4aa712e2899268c162828f46ba7f333429711df972cff1f040983123bed73bc2（16572338bytes，782条RECORD已核）。远端根/data/codex-kda-c32-t-generalization-a3-20261206；package-v6d/package-proof.json给出真实安装路径、7配置/28对象SHA、未改共享依赖及wheel/run身份。源树远端HEAD仍a8e6783+逐文件记录WIP，不假称远端Git为本地commit。

真实CPU执行24124路由/config检查、6094848个device scheduler job双射。first-public-v6d的H4/H8 T8192 dense已从正常Python/Stable/ACLNN入口运行，原FP64/mixed whole/head/seq首尾40/80窗通过，完整C64三段逐调用求和，warm2/repeat5正反六组。H4 C32约418.978us、C64约1182.521us、配对最低2.8224x；H8约703.709us/1519.768us、最低2.1448x。新长度不承诺统一1.8x。

early-public-v6d和early2-public-v6d继续覆盖非对齐8193、任意cu、1chunk及空seq初态/末态，使用公开ACLNN的两种poison、输出/状态/workspace canary。收口以完整矩阵实际结果为准，本文不是全阶段通过声明。原CPU FP64/case508比较器不修改；辅助FP32末态strict继续单列。

保留的失败：package-v6安装器df普通用户可用空间0检查，未越过其CRC/ABI/disk检查，改用文档允许的TMPDIR=/tmp可执行tmpfs；v6b首次import因SDK GatherV2位于libopapi而非仅math库，补显式DT_NEEDED后v6c重编；v6c复制run未保留可执行位，v6d用bash执行原run；first-public-v6d首次解析列名大小写错误，复用原始采集修parser，未重算成功H4；首个非对齐cu的原factory要求逗号字符串，修测试spec表示方式（原输入分布/工厂未改），失败发生在NPU上下文打开前。

待完成：完整新增/原八项矩阵、动态cu/非32倍边界、长family短序列、阈值证据、原始材料回读与最终代码/对象身份。完成后交协调亲验并停在检查点，不启动无关性能变量。
