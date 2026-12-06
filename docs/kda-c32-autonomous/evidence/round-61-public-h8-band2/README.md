# Round61：公开H8双band检查点（开发方自验）

协调已亲验的cd71原七对象/八模型未变；私有peak91be9f555与本轮公开v5分开记录。本轮没有把H8-B2写成协调已验收，也没有放开T泛化。用户新优先级为完整T泛化与非对齐正确回退，后续合同见DYNAMIC-LENGTH.md及共享task-and-acceptance.md。

本次只把91be9f555的H8双V64 CubeCorr头/schedule按字节移入正式树，公共host用户workspace由7,471,616改为14,969,856bytes。30个递归依赖仅新增两个头，其余同原正式树；32个实际编译输入与本地源码逐SHA核对。4 score AIC/16 state AIC/40 S0 AIV，因子每head/chunk仅生产一次、两个band共享；128列原stride、独立state和最后读FREE/A3全L1 FIX等待均保留，没有叠加E/GammaH前移或新数学优化。

首次只刷新H8自身源复制标记，漏掉共享canonical目录，预处理缺头失败；第二次被前次残留compile_stop.flag停止。两批完整原日志和旧对象/标记保留在build/parent-build-v5和v5b；第三批v5c在本任务build范围内保存H8/shared源复制及binary/stop标记后真正编译、打包成功，没有删除共享缓存。六个其它native对象要求逐字节等v4，完整wheel28个.o只变一个H8 dense，六个C64对象全等。

新run 14,867,384bytes，SHA256 `980913c01e1bbbce3fae63ed0491a3131275cbeb4dbe78900d69bf2cc4899f9e`；新wheel 16,568,950bytes，SHA256 `fd1b88f278187f23ce35c31bafc3ad159912dd8931be7b367f457345a018f19d`。782条RECORD hash/size与七个wheel/实际安装.o核对。仅正常root setup.py --opp-run构建并pip到新private venv-v5；v4/共享关键文件未变。wheel版本字面a8来自实际远端旧HEAD加显式WIP，编译输入按SHA追溯，不冒称其Git HEAD等最终交付commit。

H8短dense先做单项完整公开代表验证，再新八项fresh。原八项全部正常chunk_kda_fwd → Stable → aclnnChunkKdaFwdV2，8whole/48head/384序列起始窗原CPU FP64/原case508 mixed全过、NF0；attention全部等peak实际直调控制uint8。64份原始输入storage SHA等独立基线，56份实际device输入另copyback核SHA。whole全零/漏head0两负控均失败。公开输出由API分配，不冒称public poison或完整确定性。

本轮加入原f04/G5精确七对象/14参hardware-sync-base FULL控制，和公开DUT共用七个raw device输入，独立workspace/output，未使用预制数学因子；G5实际输出也过同一原CPU FP64/mixed。C64/C32/C64、C32/C64/C32中插入G5 before/after/middle，实现同进程A/B/A和反向。C64每call有序P/H/F先sum再median；trace-off，warm2/repeat5，原±2秒PID守卫通过。前七项物理2，最后一项现场避开占用后用10；每项内部对照都同chip。

主八项864条原task =184公开C32+176原G5 FULL+168×3 C64，C64有120个正式五call样本；单独代表批86条另列。正反完整C64/C32范围1.8788–2.9370×。actual/golden/G5实际output保存并读回核storage SHA。native torch allocator峰值在G5/C64之前记录，首/再次调用wall与稳态wall分开，不当作整进程HBM或含初始化的冷启动。

[完整表/资源/setup](../../PUBLIC-H8-B2-PERFORMANCE.md)、[360条kernel/host派生样本](../../PUBLIC-H8-B2-PERFORMANCE-SAMPLES.csv)、[全部分组/对象加载身份](../../PUBLIC-H8-B2-PERFORMANCE.json)。local-raw-audit.json从下载的原CSV独立复算全部168次C64三元组、G5所有分组与中位数，核七OpType及所有元数据SHA；这不是另一次独立NPU/CPU重跑。

完整增量包直接流入本地`outputs/chunk-kda-c32-design/autonomous-public-20261206/round61/round61-public-h8-b2-evidence.tar.gz`，3,268,068,406bytes，SHA256 `6c7541575c7ce169e6e7f27fcf7c4b4a7cfacd0614836373d7ac5280555ac5fc`。892原文件逐member size/SHA和gzip尾读回通过。含全部实际输出/golden/G5控制、原CSV/采集日志、所有编译/失败/安装原件、实际wheel/run和冻结G5对象。原输入context没有再次复制，依赖已封存round58完整包（SHA `bebf9821e94b5b5a6b2e12288d0f344692a10d09ff8ba38500b4bf4628d7cde7`）；流式归档前逐原context文件SHA再次核对。远端未创建新的多GiB大包。

元数据825,982bytes，SHA256 `bc19fe47f41545dcec88d88b58f464bddf1abd2ce6762cf517e5484cc07a5842`，422成员。只压短本地路径，local-path-map.json逐条保留原路径/字节SHA；源文件/日志不归一化。归档中的生成器为当时版本，最终生成器仅更新了验收状态文档，实际32编译输入和三验证/控制脚本未变。

仍未完成：三种子ATK/MSS、其它属性回退、整进程HBM/初始化冷启动；原辅助FP32末态strict仍8失败，native仍仅零初态attention-only。新T阶段在此检查点之后独立实施，不能把本轮八项当作8K已通过。goal保持active，全部本轮NPU/构建/流式归档作业已正常退出。
