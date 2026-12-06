# Native生产AIV常驻beta Gather索引

当前H8 dense短正反1.8025–1.8052，长1.7975–1.7986；余量不足。只改精确输入指令，不改prefix、舍入、数学、slot或epoch。

原Native第n个生产job为group+P*n，owner lane=n%2，head=(group+P*n)%H。目标H4/H8、P=20-H*Bands满足2P%H=0，所以每个生产AIV所有owned job都对应固定head=(group+P*lane)%H。共享纯头文件用于实际kernel和CPU覆盖，不能只凭第一个job猜head。

为每个生产AIV在原188KiB UB末尾追加128B，初始化32个(row*H+head)*4索引一次，S_V退休。位于UbBytes+8KiB，原packed Gamma索引占[UbBytes,UbBytes+8KiB)，新128B不与其、Work/metadata或两bank别名。总188KiB+128B小于192KiB。PrepareGatePrefix在独立开关下只读这份索引，不再逐chunk写32个索引；现有Gather与其后PIPE_V、dt_bias、beta激活、31步或五级prefix均原样。

只允许原Native owner/peer调度、H4/H8、packed Gamma和gate input batch；Cu独立S0/动态head/双head/WU未实现该固定head合同，禁止打开。默认关闭，正确回退保留。

先实际共享head映射CPU证明、CANN完整编译，再32/672/原16384原CPU FP64/mixed、poison/finite、strict同配置前版输出和辅助态、实际Gamma审计，再完整Task/C64正反。短有益才长；H4同样单独验，不从H8收益外推。新增开关关闭对象须重编比对已验对象，旧目标SOURCE/BINARY身份重新固化。

实测：32/672/原16384及131072原CPU FP64/mixed、strict旧版、poison/finite、实际Gamma与原正反守卫通过。短完整1.823–1.831×，长1.809–1.813×，round44..46保留完整原始证据。七个最终选定配置从当前源码重编均逐字节等已测对象。
