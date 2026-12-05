# 历史证据的正确用法

下面是已做试验的范围和提醒，不是禁止探索的黑名单。每项正负结论只适用于当时完整实现/数值和映射，不能凭局部失败否决整个A5或CP方案。

| 机制 | 已知结果 / 下一次必须解释的变化 |
|---|---|
| G1 norm/factor Vector批处理 | 固定核数H8 dense完整调用下降约11–12%，已并入相应快选择；H/HO对象不变，不能说H本身提升12% |
| G3 M/A与Ccorr独立join | H4多项与H8短var有稳定约2–4%完整收益；只能在真实Y消费点join，不重复DMA |
| G4A whole-score优先 | 五项约1.5–3.3%完整收益；G4B更大pending/cache版八项慢9–34%，重排与额外norm copy不是免费 |
| 独立L0槽/批量LOAD/G5输入预取 | 已有小且逐case确认收益；不能把少量组件MTE/M/FIX重叠外推为大幅FULL收益 |
| G2 QK早ready/Kres late | 完整候选机制已用真DMA验证，但自然窗口大多原已隐藏，新增发布开销导致多项约3–7%回退，准确G5未采用 |
| G6 单Delta MMAD后两FIX/分片更新 | 全链实现及真实first-store成立，但小行burst/重复Vector/通知成本使多数回退，未让下一D消费partial state；不是完整K/V split或CP的否定 |
| G8 真V32 Delta/packed planes | 组件/短例/完整八项已有证据；某长var H改善未兑现FULL，当前WIP保留在另树，未加入此分支 |
| V128输出延后一代 | 完整启动/稳态/尾排空和组件真实重叠已实现，HO约4%下降，固定P8 FULL无可信净益；可在供给改变后再评估，不能重新把未实现当理由 |
| H8专职P8→P12供给 | 12P+8C=20MIX，真实四槽FREE，H8 dense完整约17–18%下降；这是核间供给收益，不能归为同组A5流水收益。冻结快路由另表保留 |
| W/U代数替换V2 M/Ccorr/Y | 旧改写曾在chunk1后直接FP64 NRMSE约0.4655，BF16断点不等价；API搬运/alias也有独立首错，不能仅凭实数分配律替换 |
| A5→A3直搬 | 功能/布局/信用曾修复，但A3行级Vector和桥成本高，完整比C64慢数倍；不要用它替换本起点 |
| 新同MIX R1/R2重写 | R2在线完整单launch且相对保守R1下降28–29%，但仍慢C64；自然Delta到达时多只推进future prefix，norm/factor尾部未隐藏。可借保存恢复/信用证明，不把它叫极致A5复刻或本快路线收益 |

CP特别说明：旧`kda-c32-tprefix-pr1493`只跑CPU数学/成本模型，未做NPU CP候选。KDA gamma逐key；真实Ccorr/Y/state（部分路径D/Delta）BF16造成非仿射。常规强遗忘输入可使双摘要/replay与顺序模型相同，合法弱gate却出现约0.5–0.7%seed/输出差，必须看段首和原mixed。旧H*S常驻核数筛查过严；PR每phase S−1段，H4六段20核可放。这个修正只重新打开实测空间，不证明摘要三遍算术、因子GM缓存、merge/barrier可被免费隐藏。

PR1493必须借用的省工作：首段真初态直接seed1并写结果，无F0/首段二次replay；中间段G/F两摘要，末段只replay；无输出pass不写vnew，zero-V/U跳过输入；各phase独立合法head映射。不能把原BF16固定176块exact-prefix支路当通用快路径。

完整源内`docs/a3_c32_v2/`保留G1–G5及早期设计/结果；当前机器其余证据在`outputs/chunk-kda-c32-design/`，其他开发树只读。新窗口可以自主选任一合法优化，不受历史固定核数/阶段顺序或原主协调的等待约定约束。
