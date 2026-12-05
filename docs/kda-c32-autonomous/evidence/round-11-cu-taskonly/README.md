# 统一 cu 实现与任务只计时复核

安装的 msprof 帮助确认 ai-core 默认 on。profile_state_map.py 显式使用
`--task-time=l0 --ai-core=off`，记录 collection-config.json 和 guard.py SHA。
旧 PMU 证据保留原口径；pid前后各2秒守卫保持。

同 V6 二进制，H8 短 dense 新口径正向 G5/V6/G5=2537.669/1838.503/2537.689µs，
完整 C64=3050.439µs，倍率1.659197。反向 V6/G5/V6=1840.443/2540.189/1836.943µs，
完整 C64=3048.559µs，倍率1.656427/1.659583，所有guard过，仅单项1.5里程碑。

统一 V10 将实际 cu 作为 raw 参数13，FULL 内在真实序列边界生成零状态并闭合辅助末态
导出；无需额外 launch 或 CPU 中间产品。奇数chunk cu=[0,32,96,224]、H8 短原变长
FP64/mixed/poison/finite过，dense严格匹配V6。其余八项 fresh验收及完整计时见 round-12。

原始 JSON/CSV、冻结校验器、task-only 驱动与 guard 位于本目录；archive.json 映射完整
包 native-pair-cu-v1-v10-evidence.tar.gz，SHA256
edf5addbf607bd0b39ca1a5e930b379f4cb503a525fe7d8930e61e1393fa894f。
完整包在本地 outputs/kda-c32-autonomous/round-pair-cu，含 V10 七个对象及精确源快照。
目标未完成，默认 G5 不变。
