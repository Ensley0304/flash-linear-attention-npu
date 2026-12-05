# 完整四槽流水证据

goal仍active，原八项1.8×未达，默认G5未改。本轮完成完整在线流水和有效对照，不是性能通过。

- V1：H4/P16、H8/P12，单launch内raw输入→Prepare/Solve/W/U/B→state/O。
- V2：H4/P12、8个64列consumer，完整输出/末态hash与V1相同，实际Task慢约4%。
- `*model*/result.json`：fresh原CPU FP64/mixed、poison/finite；辅助strict末态失败仍单列。
- `*paired*/result.json`：只采性能，precision=null，不能当精度通过。
- 两份measurement-guard均通过。H4 V2=2800.444µs、C64完整2388.513µs；
  H8 V1=3235.035µs、C64完整3011.720µs。倍率0.852905/0.930970，均不采用。
- `compact-audit.json`：从保留实际完整输出/末态和resident产品的compact证据复算，严格dot界通过。
  compact是CPU复制NPU捕获值与raw V行，绝非CPU产生的FULL结果；输入原始bytes hash保留。
- `prelaunch-fill-failure.json`、own plog：内置AICPU Fill在候选启动前失败。
  `--host-poison`在计时外复制poison/NaN后实际NPU通过，没有修改kernel或参考/阈值。
- `wait15.json`：仅终止本窗口已核、无NPU context的等待进程后换chip14，未动他人进程/服务。

`archive.json`保留原始包内路径、扁平化后的本地文件名和每份raw bytes SHA。
完整源码/对象/三个compact输出证据、边界原context、raw profile包保存在本地ignored outputs：
`dd7aef76e1b28db32fb87c1173e8bf9f3ab6509d65269fbed250f397d17e45fa`。
性能文件只为统计；单方向/两短dense不代替八项、反向、正式ATK及最终路由验收。
