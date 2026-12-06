# 五级prefix按连续64元素repeat发射

这是新的完整FULL opt-in，默认关闭。历史五级scan用129次逐行Add，A2完整收益弱且未通过本任务原mixed正式验收，不采用旧结果冒充新收益。当前S0仍是供给链瓶颈，此版改变的是发射粒度：每stage复制前step行，后32-step行用一条mask64/repeat=2*(32-step)、三个repeatStride均8的Add覆盖。五级共5条Add、5条Copy，另一次最终Copy；代替旧五级129次行Add，也不同于原顺序31次Add。

gate/scratch各16KiB互不别名，step=1,2,4,8,16。每stage只从另一完整缓冲读，Copy与Add的目标范围无交叠，PIPE_V后才交换。mask64连续FP32半行256B，repeatStride8个32B块；最高repeat62，Copy最高repeat64，均在255内、起点32B对齐。没有GM、workspace、launch、UB分配或属性变化。

五级改变FP32求和顺序，不能要求严格等原顺序参考。必须重新用固定原输入、原CPU FP64和原mixed attention，poison/finite通过；辅助末态旧strict失败单列。先224、672、原H8短cu完整验，再同chip Task-only候选/精确前版/C64正反。保留原31步顺序回退；没有完整收益之前不推广其他case。
