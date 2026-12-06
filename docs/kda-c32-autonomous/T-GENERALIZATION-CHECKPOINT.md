# T泛化候选检查点（阶段未完成）

基线保持e8781d940527c6f92830e90200ffe6f6d2b1ce96公开H8-B2；cd71a56c协调已验直调基线独立冻结。本候选分支codex/kda-c32-t-generalization-a3，只改变T/cu能力判定和完整C64后备，七native/全部28设备对象逐字节等round61。不能将候选自检称为协调验收。

CANN9.3.0.P009/A3 Ascend910_9362，独立venv-v6d。`.run` SHA7f460017a7a8228e6d451ecbd0a407ec16d08e1b7c233c43c649a9915280e86c；wheel SHA4aa712e2899268c162828f46ba7f333429711df972cff1f040983123bed73bc2（16572338bytes，782条RECORD已核）。远端根/data/codex-kda-c32-t-generalization-a3-20261206；package-v6d/package-proof.json给出真实安装路径、7配置/28对象SHA、未改共享依赖及wheel/run身份。源树远端HEAD仍a8e6783+逐文件记录WIP，不假称远端Git为本地commit。

真实CPU执行24124路由/config检查、6094848个device scheduler job双射。first-public-v6d的H4/H8 T8192 dense已从正常Python/Stable/ACLNN入口运行，原FP64/mixed whole/head/seq首尾40/80窗通过，完整C64三段逐调用求和，warm2/repeat5正反六组。H4 C32约418.978us、C64约1182.521us、配对最低2.8224x；H8约703.709us/1519.768us、最低2.1448x。新长度不承诺统一1.8x。

early-public-v6d和early2-public-v6d继续覆盖非对齐8193、任意cu、1chunk及空seq初态/末态，使用公开ACLNN的两种poison、输出/状态/workspace canary。收口以完整矩阵实际结果为准，本文不是全阶段通过声明。原CPU FP64/case508比较器不修改；辅助FP32末态strict继续单列。

保留的失败：package-v6安装器df普通用户可用空间0检查，未越过其CRC/ABI/disk检查，改用文档允许的TMPDIR=/tmp可执行tmpfs；v6b首次import因SDK GatherV2位于libopapi而非仅math库，补显式DT_NEEDED后v6c重编；v6c复制run未保留可执行位，v6d用bash执行原run；first-public-v6d首次解析列名大小写错误，复用原始采集修parser，未重算成功H4；首个非对齐cu的原factory要求逗号字符串，修测试spec表示方式（原输入分布/工厂未改），失败发生在NPU上下文打开前。

待完成：完整新增/原八项矩阵、动态cu/非32倍边界、长family短序列、阈值证据、原始材料回读与最终代码/对象身份。完成后交协调亲验并停在检查点，不启动无关性能变量。
