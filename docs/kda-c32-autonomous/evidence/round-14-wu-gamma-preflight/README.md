# W/U+Gamma 完整实现的编译检查点

本包只证明完整私有实现已编译，不包含该组合的 NPU 精度或性能接受结果。不得把
round-12统一驻留八项通过，或这里三份CPU可行性报告，替代本组合的原FP64/mixed验收。

源文件 native_wu_resident.h 与 raw14 MIX wrapper 包含在线原始输入 Prepare/Score/
Solve、beta操作、W/U、Y=BF16(U−WH)、Gamma/Delta状态和O。四槽每个204KiB、head820KiB，
consumer scratch180KiB；W180..188KiB，U188..204KiB。只有Cube W/U FIX_S退休后发布
ProductsReady；peer W/U join 在future lease之前预发。Y-ready收齐真实U读者后再释放槽。
原G5/驻留路径未切换，score-order2及其他未支持组合由builder拒绝。

H4批处理单band三次编译，对象逐字节同SHA。提交前source/index核验发现第二份回执
仍含旧注释，按index精确字节重传后第三次编译/source核验通过；原始回执均保留。
一般化审计器对旧V13和V15真实compact回归通过；为新204KiB布局增加实际beta操作数
逐字节、W BF16/U FP32的FP64点积界审计，但新组合实际NPU结果仍待运行。

完整源快照、对象及检查回执在本地
outputs/kda-c32-autonomous/round-pair-cu/native-wu-gamma-preflight-v1-evidence.tar.gz，
251488B，SHA256 e1ef50a33e49a48836b40d8c5daa67729a05e82d4f03c77fe72545fadf8ca7cf。
archive.json 映射原始文件SHA；manifest.json包含本目录。目标仍active、未达八项1.8。
提交字节精确包为 native-wu-gamma-preflight-v1-index-evidence.tar.gz，369358B，SHA256
71e77ccd96dc7b8fb729251c49646ac83bfc73efc8ba2e7cd613495aa9a5d1ff；
index-archive.json 映射其文件。source-index-audit.json核对29个可达项目源及builder，
并核对四个当前Python工具同冻结快照，原始编译包仍保留。

加入WU选项后，默认V10七对象再次重编，与八项实际使用对象逐字节同SHA，回执在
default-v10-rebuild。首轮NPU验证等待600秒后因芯片占用退出，Device=-1且未开context；
原日志/冻结validator在idle-wait-r1。后续-r2 runner有界只读扫描任一空闲芯片，实际card/
chip/env由原检查器再次验证，单进程依序运行最小→完整精度→代表Task，绝不放宽PID守卫。
其可复现脚本在orchestration/run_native_wu_any_idle_r2.py；NPU结果另行归档。
