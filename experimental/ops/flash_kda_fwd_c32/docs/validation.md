# S3 开发期验证记录

本文件记录在途证据，不表示S3已完成。正式测试收口后按05归档有效结论。

| 目标 | 状态 | 已有依据 / 下一门禁 |
|---|---|---|
| 01接口 | 已确认 | 用户唯一接口契约已归档api.md，39参数/12返回，无公开chunk或核数参数 |
| 02 CPU参考 | 绑定完成 | reference-binding.json；复用原FP64执行器与原case508规则，S2独立接纳 |
| 03迁移设计 | 自审方案确定 | design.md；工程单OpType/多模板，固定数学和资源；源码可逆复制是开工门禁 |
| 数学snapshot | CPU源码门禁通过 | generate_snapshot.py：14配置、447头、61原文件，反向归一化byte-equal冻结9011；不是设备精度通过 |
| Host/共享选择/错误出口 | 实现/SDK语法检查通过，待真实错误出口 | 不读正式C64开关；Python与ACLNN分别验证 |
| Stable/包装/实验构建 | 包装实现/39参数ABI静态对照通过，待完整构建 | 使用现有实验framework；原RWKV8受影响公共逻辑需回归 |
| 新包与14family路由/精度 | 待设备验证 | 真实新公开入口，实际输出及原始task绑定 |
| 少量完整迁移控制 | 待设备验证 | 同chip原输入、旧S2/新实验/C64、warm2 repeat5、全raw覆盖 |
| 真实24/48、额外等待诊断 | 待补 | 不冒充本阶段通过，不阻止20/40迁移 |
| S3协调接纳/FINAL20 | 尚未开始验收 | 完成S3整块交付后亲验，再采最终20 |

沿用CHUNK_DEPENDENT/V1参考的状态依赖、最后读和原事件方法；具体S2调度按用户要求冻结。
源参考角色、版本、blob与数学helper闭包均在source-provenance.json；未新增数学Stage。

### 精度与性能追踪

| 模型case | 轮次/状态 | 触发/结构变量 | 精度 | 性能前后 | 依据 |
|---|---|---|---|---|---|
| 原八项 | S2已验基线 | 冻结9011，工程迁移为本轮唯一变量 | 原mixed attention/NF0 | C64/Core最小1.851246787 | S2协调收据及main-v5原CSV |
| 迁移代表矩阵 | 待实现 | 同一数学新实验注册/包装 | 待actual | 待msprof完整调用 | 不把改名当算法收益 |

### 失败与恢复

S2/v5与旧35对象、原输入/输出/黄金完全保留；S3单独worktree、私有构建/安装前缀。
构建失败不覆盖旧包。进入NPU后采用原守卫及有效超时；不占卡等候、不处理外来进程。

### 开发预检（均不启动NPU）

A3 P009 SDK：host-preflight-v3 的OpDef/InferShape/Tiling/L0/L2五单元语法编译全过。
math-preflight-v3固定variant1/20与14/20设备数学体编译通过；该预检移除SDK模板注册头，不代表28个SDK注册key或真实包构建通过。
远端原件：`/data/codex-flash-kda-fwd-c32-s3-a3-20261207/`。
保留math v1/v2 include/原始ccec模板注册冲突和Host v1尾布局转发头、v2 include顺序/SDK符号失败记录。
修正生成器使共享tail布局直接来自冻结的纯设备layout头，实验依赖不再越出experimental目录。
Windows共享框架9测试：7通过、1跳过、1临时短路径/大小写判断失败；待Linux复核，不据此改框架路径安全条件。
