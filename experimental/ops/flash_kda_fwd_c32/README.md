# FlashKdaFwdC32

实验KDA完整C32推理前向，基于已独立验收的T泛化和20/40 CorePlan。当前S3接入在途，尚未声明实验入口设备精度或性能验收通过。

- [接口契约](docs/api.md)：前六位置参数、keyword-only、12返回，无chunk_size或客户核数参数。
- [设计](docs/design.md)：单OpType、14数学family、20/24编译实例；公开策略保守使用已测20。
- [验证记录](docs/validation.md)：原CPU FP64/case508，旧S2/新实验/C64完整控制，待全部收口。
- `tools/generate_snapshot.py --check`：逐文件还原冻结9011源码字节。
- `tests/test_contract.py`：CPU契约边界/原生C++与Pythonmetadata一致性；不能替代NPU验证。

仅A2/A3、B1 BSND、H4/H8、K=V128，T1..131072含原生尾块。q/k/v BF16，raw g/beta/A_log/dt_bias FP32，零初态和attention-only。仅支持契约列明的单序列/三段cu；其它请求明确拒绝，不调用正式KDA/C64后备。24/48真机待补。

沿用仓库实验构建：`FLA_NPU_SOC=ascend910_93 FLA_NPU_OPS=flash_kda_fwd_c32 python scripts/build_wheel.py --experimental --build-args=-j8`。实验vendor/Python/launcher与正式包独立；完整实际包交付前此命令属于在途构建路径。
