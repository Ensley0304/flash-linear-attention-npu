# Round56：原Native B2/P4完整控制与供给观察

完整精度/性能结论见../../CONTROL-DESIGN.md。本控制为8 S0 AIV+32 Corr AIV，不是40-S0 CubeCorr。B2完整负收益不晋升；观察版仅诊断，不以其Task或本核ticks申报生产收益。

保留原32/672/16384原CPU/mixed、与B1 uint8相等、实际Gamma审计、真实加载身份、原始CSV和±2秒PID守卫。默认关闭观察器后重编B1仍逐字节等cd71的409fdbfa。

本目录由元数据包解出，source及profiler长路径仅压短目录，字节未改，逐文件原路径/本地路径/SHA见metadata-path-map.json。元数据包SHA256为5b97f2edc4ed12e6b3cbf96fcbbeef568d700cad17d5443a5cefc3a862933e33。

完整对象、冻结源码、实际inputs/output/state及workspace张量容器仍保存在A3：/data/codex-kda-c32-peak-a3-20261206/artifacts/round56-native-p4-control-and-service-v1-evidence.tar.gz，424887989bytes，SHA256为51d7f3a2eddacc1d5b84cb38e00012aabdb039961c4abcf894509371ebc56a8f。原始文件清单在artifacts/round56-file-manifest.json，完整包身份在artifacts/round56-archive.json；本目录不冒充完整二进制/张量归档。

Windows首次长路径解包不完整，清理命令被自动审批拒绝；部分目录保持原状并排除出Git。本目录以原包重新按短路径核SHA解出，未绕过删除审批。
