# 有四槽信用保护的Score队列深度

完整Score前看支持distance=1..6，实际距离=min(请求值,floor(3H/P))；limit=0仍串行。
所以未来job租用槽的Free仅依赖当前chunk之前的读者。只为真实存在的job预填Score，
随后每次Score(n+distance)->WU(n)，尾部只做最后WU；不填充、不漏历史或输出。
已经退休的Score L1 bank可循环复用，队列深度不等于增加L1 bank数，WU区域保持独立。

H8 bands2 P4实际distance6，H8 bands1 P12上限2，H4 bands2 P12上限1。
首版V3 distance1已实际通过原精度，其完整实测在后续结果归档。
新V4 distance6与distance1控制对象均编译；关闭加深后逐字节等已用V3对象。
当前源码的31个可达源及原始证据index哈希核对另见current-index-source-proof.json。
本包是编译/回退证明，不把它说成distance6已通过NPU或达到性能目标。

归档SHA256：6ca0a026b7adda1c0dc7ff198257837c63b9fc8fe492ae64858cca93ba54c209。
