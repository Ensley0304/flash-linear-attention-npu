# Round58：七配置组合fresh八项

当前完整性能与600条派生样本见../../PERFORMANCE-DATA.md。最小/最大倍率均来自本批同场C64，未选择旧较快分母。新H8 dense双band/40-S0，其余六项保持cd71实际.o；当前完整直调8项分别通过>=1.8×。

原精度不是skip-fp64报告：capture子进程只负责两种poison的真实NPU输出/辅助态/workspace保存，退出后独立CPU进程从保存的原输入重新调用原_reference_impl FP64与原case508 comparator。该CPU进程是开发方自验，未冒称独立协调复核或ATK。8 whole、48 head、384序列首1/2/4/8块原mixed全部通过；原64输入存储SHA逐项等独立已验cd71；非有限0；全零/漏head0负控制均失败。每项actual+published原CPU golden写盘后重新读取、核storage SHA，原FP64→FP32发布策略及阈值保持。

辅助FP32末态strict仍八项失败，原模型output_final_state=false。正式ACLNN/Stable接入、ATK、进程峰值及setup成本尚未验收，goal保持active。正式适配112b66f8仍对应旧cd71，不能把本批私有结果当已安装公开路线。

16批有效trace-off原±2秒PID守卫均通过，候选实际20AIC/40AIV，原C64 package/env/29个mapped library SHA等各自round53。732条原始task、112次C64有序P/H/F已逐call sum重算。多出的12条是四次H8配对进程的旧G5正确性及reference末态IsFinite/All，各自在原始时间戳上已全部退休后才进入计时warmup；无隐藏在线Prepare移出C32。统计脚本中的occupancy_verified=false等保守字段保持不改，最终结合独立guard/原CPU报告判定，见artifacts/round58-final-audit-v1.json。

最后H8长varlen首批真实出现外来PID1800852，被原守卫拒绝；原task和profile-task保留在私有全量归档，表中只用retry-last的两批新数据。原失败status/failure.json也保留。未更改guard、未杀进程或重置服务；敏感的第三方argv不发布到fork元数据，完整原始guard仍在私有原件。

元数据包2240820bytes，SHA256 179943afd5603dd8d63d2b4f1fde24675bfb91fa52a7c9356d709b27483eba4b；1147个元数据条目已逐字节核staged Git SHA。metadata-path-map.json记录原始路径、短路径及SHA，源码与CSV字节不变。staged-source-proof-v1.json证明8份构建receipt中75个唯一canonical源文件逐SHA等staged Git blob。归档的run-sources是实际运行版本。

私有完整原件路径根：/data/codex-kda-c32-peak-a3-20261206。

- 实际输入/输出/state/workspace：peak-final-eight-v1/<case>/context.pt，键inputs[8]、candidate_output、candidate_state、pool_workspace、pool_layout、case。
- 实际输出及原CPU golden：peak-final-eight-v1/<case>/cpu/actual-and-original-golden.pt，键actual_output、actual_state、golden_output、golden_state、input_sha256、spec。CPU报告original-CPU.json含原规则、64份输入及所有actual/golden storage SHA。
- 实际7配置选择与重编：peak-candidates-v1/peak-build-index.json；六个baseline-rebuild配置及h8-cube-b2。每receipt中的entry/file/sha256为真实身份，未用历史case key覆盖不同配置。
- 前七项有效性能：peak-final-eight-v1/<case>/{task,task-reverse}及profile-*。
- 最后一项有效性能：peak-final-eight-last-timing-retry-v1/{task,task-reverse}及profile-*。
- 完整raw归档与逐文件SHA见本目录FULL-ARCHIVE.json、FULL-FILE-MANIFEST.json；包括所有实际大张量、.o及被拒批，不仅本元数据。

环境：Python3.12.16 /torch2.10.0 /torch-npu2.10.0 /ATK26.9.24，私有Python/data/codex-kda-c32-autonomous-a3-20261205/venv/bin/python，CANN9.3.0.P009。实际fla_npu读取/root/a3_fla与既有私有output-lag OPP层；没有安装新的正式包。各批c64_runtime_identity逐库SHA保留在result.json。
