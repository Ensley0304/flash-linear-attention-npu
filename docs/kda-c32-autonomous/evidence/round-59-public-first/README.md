# Round59：首次正式公开链路

范围仅H4/T16384 dense原模型，尚非公开八项或ATK验收。冻结cd71直调及独立peak91be9f555结果不改；本阶段标准封装仍采用cd71七配置，没有混入peak的新H8数学。

修正七个薄入口：host已分配GetLibApiWorkSpaceSize+精确用户workspace，device现通过AscendC::GetUserWorkspace再传canonical family。依据为实机SDK9.3.0.P009 asc/impl/basic_api/dav_c220/kernel_operator_common_impl.h的KFC base+RESERVED_WORKSPACE实现，以及本仓GDN chunk_fwd_h的标准用法。未改canonical数学/比较器/公开ABI。

首次CMake package仍复用了两个.done，7对象SHA旧值被检查器拒收；只把本任务14个source-copy/binary完成标记移到build-v4b/previous-stamps，真正重编七个目标后再打包。v2旧对象预先逐SHA复制保存，未删冻结对象。build-v4b/build-proof.json记录七个新的实际.o。新run 14871633bytes，SHA256 9e94ac15eeced584fae0208faca46601e401fc69bee007ede1e701a0d7be2e66。

原共享Python仍有Ascend950-only入口，且旧venv的.pth会抢先引入历史包，故在任务目录建立无旧.pth副作用的venv。使用标准root setup.py build_py --opp-run构建当前canonical Python/Stable与新run的完整wheel，再由原pip --python --no-index --no-deps安装到私有venv。wheel 16570181bytes，SHA256 30862fc1bc9a690944e15bee3fcfc4db1e8564d7912469d53fe4de6aebb793f1；780条RECORD的hash/size全部核对，七个安装.o等本轮构建。共享/root/a3_fla关键文件SHA未变。

wheel版本字面值26.10.0+main.deva8e6783来自远端旧Git工作树HEAD加显式WIP，未冒称打包Git HEAD等本地交付commit；实际源码按SHA和entry/object追溯。canonical Python _stable.py SHA为73a0fd004f2e858063541b52f14276af9c03ecccec5d2482d13c7b5a44ad38d4，含原A3 guard；Stable新编译并随wheel带匹配stamp，未猴补丁或跳过ABI门禁。

msprof会realpath解析venv Python symlink，CPU探针确认应用退回/root/a3_fla解释器，首次应用被expected-package guard在NPU调用前拒收。实际成功批改以bash包装再exec私有Python，保持同PID、正常公开API和原guard。失败日志rejected-interpreter保留。

实际成功路由为aclnnChunkKdaFwdV2_TryKdaChunkForwardNative_KdaC32H4DenseShort，每次一个20 AIC/40 AIV task，两次Task为886.051/846.815μs（首次/再次，非正式性能样本）。attention与冻结直调逐uint8相等，fresh原CPU FP64/原case508 mixed通过、两次重复相等、非有限0；公开分配不可见，明确未声称完成public poison。原±2秒PID守卫通过。原输入直接来自round58实际context，仅上传raw q/k/v/g/beta/A_log/dt，无预制因子。

另一次代表warm2/repeat5探针：C32 median845.435μs，C64连续P/H/F逐call先sum median2485.891μs，2.9404×；30条raw task为9个完整C32和21个有序C64 task。H阶段median1903.729μs，保持高速路径量级。该批只确认公开调用没有丢失完整内核收益，没有最终A/B/A、反向或八项验收含义。public-timing保留五样本和原守卫；其C64库身份与历史不同，不能把倍率变化单独当作C32数学收益。

真实private Python：/data/codex-kda-c32-autonomous-a3-20261205/native-public-venv-v4/bin/python；同路径lib/python3.12/site-packages/fla_npu为实际加载包。H4标准对象SHA cec028a173e224bf0ebe1616be8b3e3d8cf18689d825126dccfb0723f63d9edd，key0，private libcust_opapi/libfla_npu_stable加载路径与SHA均在result.json。其余六配置尚未NPU验收。

全量原件/data/codex-kda-c32-autonomous-a3-20261205/artifacts/round59-native-public-first-v4-evidence.tar.gz：147831101bytes，SHA256 307705c2b0cb7e43539ed7664a9a24c0c7904850212b9da44f82c79331c85d1c。含新run/wheel、首次实际输入/output/CPU golden容器和全部原始构建/安装/首跑日志。代表timing批独立保留在native-public-first-h4-timing-v4；该批元数据已并入本目录，其actual/golden.pt仍在远端。

本元数据包221592bytes，SHA256 14ef89a7aa53c0ce9df4469de33b7c1178011d389d9de7ad76090b4d7eb2d209。仅压短目录，所有文件字节不改，local-path-map.json记录逐文件SHA。review目录为8算子静态检视与issue coverage；0静态问题不替代未跑的公开八项、guard回退、三种子ATK、确定性、内存范围和正式性能。goal保持active。
