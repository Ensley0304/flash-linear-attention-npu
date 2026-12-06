# KdaC32H4DenseShortTail尾块设计

复用原family的角色、槽位、算术顺序和A3 FIX等待，仅修改实际token地址与尾块补零/有效行拷贝。新头`chunk_kda_fwd_32_native_h4_cube_corr_tail.h`由generate_tail_bodies.py生成；原对齐头不改。所有online Prepare/H/O及局部Pack/Copy都在一发20AIC/40AIV内。

每seq以ceil(span/32)生成虚拟chunk，原CuSchedule分工保持不变；GM访问用实际cu起点。每seq最后不足32行放入固定小workspace，输出先落尾块缓冲，统一drain后仅写有效行。beta非对齐源使用DataCopyPad。系统prefix仍由SDK处理/GetUserWorkspace取得用户区域。

完整设计和验收状态见docs/kda-c32-autonomous/T-GENERALIZATION-TAIL-DESIGN.md。当前为候选，不宣称已通过。
