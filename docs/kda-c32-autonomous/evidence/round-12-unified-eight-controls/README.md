# 统一 V10 八项与独立控制变量

以下八项均 fresh 原 CPU FP64/mixed attention、poison/finite通过；每项为完整单 launch
在线前向，原模型 export=false。辅助 FP32 末态旧 strict 全部单列失败，不声称完整接口
或正式 ATK 通过。所有性能是显式 task-time=l0、ai-core=off，同 context G5/候选/G5，
候选五样本中位数；C64三task先逐调用求和再取中位数。只是正向，不是最终八项门槛。

| case | C32 µs | 完整 C64 µs | 比率 |
|---|---:|---:|---:|
| H4 16384 dense | 1810.103 | 2407.691 | 1.330140 |
| H4 16384 cu | 1814.963 | 2031.740 | 1.119439 |
| H4 131072 dense | 14172.237 | 19680.887 | 1.388693 |
| H4 131072 cu | 14534.909 | 16690.606 | 1.148312 |
| H8 16384 dense | 1835.983 | 3052.859 | 1.662793 |
| H8 16384 cu | 1833.383 | 2787.144 | 1.520219 |
| H8 131072 dense | 14671.087 | 23854.363 | 1.625944 |
| H8 131072 cu | 17138.658 | 21912.904 | 1.278566 |

H4短cu采用 r3；原始与r2均检测到真实外部 ATK/forkserver PID而拒绝。其余七项首轮guard过。
task-summary.json 的 occupancy_verified/target_accepted 是汇总器保守占位，独立
measurement-guard.json 才是此次 PID 结论；不编辑原始摘要。实际装载对象 SHA、
冻结校验器 SHA、准确 T/cu、五样本及显式 profiler opts 已由 rollup逐项核对。

V11只合并 Free epoch：H8原短及奇数cu原精度、strict V10过，性能foreign拒绝。
V12只把 H4切为V64两band：原精度/strict过；Task V10/V12/V10=
1792.405/1728.685/1779.884µs，完整倍率1.388982，约3%改善。
V13在V12基础只打开生产端norm/factor batching：原精度过，Task V12/V13/V12=
1746.285/1528.030/1749.505µs，完整C64=2391.452，倍率1.565056，guard过。
V13输出/辅助态与V12不逐uint8相等，但原精度不放宽。三者真实 compact张量/Gamma审计过。

另附 W/U+Gamma 组合在真实短/长/弱非零因子上的 CPU 原mixed可行性报告，
尚无该组合 NPU 完整实现/速度。所有这些候选仍 private，没有更改生产G5路由。
八项各自1.8目标保持active，反向/正式ATK/最终实际路由仍待达成。

archive.json 记录文件原始 SHA 与包内路径。完整对象、源快照、NPU compact、raw profiler
包为 outputs/kda-c32-autonomous/round-pair-cu/native-unified-eight-controls-v10-v13-evidence.tar.gz，
60320083B，SHA256 d916d8de07e17a32e3acb70c2bc94b2b74951de20d012dffdc8daac2b341c002。
全八项精度独立包 SHA256 7744096cd41896a290f6d675c3f1d7b1b869da20039cfd661388b126960c5c4d。

current-source-rebuild 中保存本次合并后源码的七对象重编回执及逐对象审计；全部与八项
实际使用的 V10 对象逐字节同 SHA。29 个可达项目源文件（含 builder）逐一核对 Git index。
同次 index-audit 还记录已编译 V15 私有原型的31个可达源文件身份，其 NPU结果独立记录。
