# round-35-native-cu-h8-gate-input

在提前score流水只打开原精确gate输入批处理，224/672/16384原FP64/mixed、poison/finite、strict前版与实际审计过。原正反guard通过，C321626.840us，C64完整2791.940us=1.716174×；反向1.707832/1.704619×。相对前版净改善约3.0–3.5%，仍未到1.8，不推广未验case。

原始包SHA256：`e8344ee91b59a2c9dd13275a14a5db20db9af21e63c8f8d5040d3a588654763d`。完整对象/PT/原profiling保留在本地忽略包及A3私有目录；manifest记录入Git原始字节与包内路径。task-summary统计占位target_accepted=false保留，精度/守卫/最终验收分开认定。
