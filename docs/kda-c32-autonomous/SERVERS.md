# 用户已授权的 A2 / A3 服务器交接

更新：2026-12-05，Asia/Shanghai。用于本自主优化窗口，补齐历史授权与使用方式。**本次只整理资料，没有重新连接或检测可用性；历史成功、芯片/CANN版本、空闲卡记录不等于当前仍成立。**

## 1. 最新变更：旧 A2 入口已停用

用户明确说明“之前的a2-server不能用了”。以下视为同一个已停用目标：

- `a2-server`
- `gdn-group`
- 其旧地址 `root@192.168.9.221`

本任务不连接、不探测、不循环重试这个入口，也不在其他A2失败后自动回退它。历史AGENTS、旧prompt和README中的“A2服务器只指a2-server”仅保留历史含义；本窗口执行最新用户指令，改用下表中明确已授权的A2目标。不要修改全局SSH配置来“修好”停用入口。

## 2. A3 正式目标

| 项目 | 已有信息 |
|---|---|
| SSH目标 | `root@199.211.3.2` |
| 授权与用途 | 用户明确提供；本项目C32/G1–G7、同组重写及CP路线的A3正式目标 |
| 历史身份 | `hostname=localhost.localdomain`，`whoami=root`，`pwd=/root` |
| 历史硬件/工具链 | `Ascend910_9362`，CANN `9.3.0.P009`，一个physical chip为20 AIC/40 AIV；实机查询后才选编译和resident参数 |
| 开发目录 | 新建自己的 `/data/<唯一任务目录>/`，分开source/build/venv/opp/logs/artifacts；原`/data/codex-kda-c32-*`与`/root/wys/fla-compat-parallel`只读参考 |
| 准确基线定位 | G5来源及旧对象/实际OPP路径在`historical-g5-selection.json`、源码`docs/a3_c32_v2/`，不得覆盖这些旧产物 |
| 环境方式 | 先只读定位CANN和已有私有Python环境；新候选只放自己的venv/OPP/编译目录，不覆盖系统或其他窗口安装 |

SSH使用现有公钥。若该IP没有Host stanza，显式指定现有私钥可用，例如：

```bash
ssh -i ~/.ssh/id_ed25519_codex -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 root@199.211.3.2
```

进去先分别运行`hostname`、`whoami`、`pwd`，再查`npu-smi info`、CANN版本/路径和Python环境。Phy13/15等此前用过的chip不属于本窗口；需要重新查占用、逻辑映射和每个PID的归属。若有人占用，换空闲chip或有限等待，不能清理别人的作业。

## 3. A2 明确地址清单

建议先核较新C32环境，或根据需要选C64/Triton参考环境；不是必须按固定顺序试遍全部机器。

| 入口 | 账号 | 历史证据/环境 | 本轮使用约束 |
|---|---|---|---|
| `179.166.1.3` | `chenlinxin` | 用户明确授权的另一台A2；C32多轮实测为`Ascend910B3` / CANN9.2.0，旧torch2.7.1/torch_npu2.7.1.post6；历史hostname `hostname-xttmd.foreman.pxe` | 可用于A2机制、精度与平台内性能；新私有目录，不覆盖旧C32试验/环境；不能把A2时长当A3 |
| `179.162.5.2` | `wys` | 历史FwdH验证为8×910B3，hostname `ascend-910b3-162-5-2`；旧CANN9.3.0、torch2.9.0、torch_npu2.9.0.post9、triton-ascend3.6.0 | 适合复核C64 fwd_h/Triton；旧卡6是当时可用，不是现在预约；历史告警/占用也需要重查 |
| `179.183.2.2` | `wys` | 历史A2/Triton对照授权，hostname `ascend-910b3-183-2-2`；曾指定卡7 | 先确认当前芯片、账号权限、环境和空卡，不能默认仍独占7号卡 |
| `192.168.9.234`，alias `blue-910b3-server` | **`admin123`**（用户AGENTS） | 蓝区910B3；旧alias `a2-backup-server`。历史还有root账号验证日志，但不是当前默认授权账号 | 按最新用户AGENTS使用admin123；本机旧SSH stanza可能仍写User=root，连接时显式`-l admin123`覆盖，不据旧配置自行提升到root |

可用连接形式：

```bash
ssh -i ~/.ssh/id_ed25519_codex -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 chenlinxin@179.166.1.3
ssh -i ~/.ssh/id_ed25519_codex -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 wys@179.162.5.2
ssh -i ~/.ssh/id_ed25519_codex -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 wys@179.183.2.2
ssh -l admin123 -o BatchMode=yes -o ConnectTimeout=10 blue-910b3-server
```

179.162.5.2的历史只读环境定位：

```text
/home/wys/kda-c64-fwdh-k256-20261127/venv/bin/python
/home/wys/kda-c64-fwdh-generalize-20261128/
```

这些路径只帮助查旧基线，不可直接往其中安装候选。179.166.1.3各C32轮次也有各自私有venv/OPP；先从已有报告找准确SHA，不在共享Python包里试覆盖。账号/目录如与实际不符，记录差异并避开，不把历史路径当新建目录。

## 4. 已授权的246 / 247入口：只能在指定容器内开发

它们是用户提供的额外开发入口，不能仅凭IP认定A2/A3；在容器内查询真实硬件。物理宿主只作入口，禁止在宿主编包、测试或跑长任务。

| 名称与SSH alias | 连接信息 | 必须使用的容器 | 持久开发路径 |
|---|---|---|---|
| 246：`server-246` | `admin123@192.168.13.246` | **个人`admin123-gdn`**；不能用共享`cann`容器 | 容器`/workspace`，映射宿主`/data/admin123` |
| 247：`server-247` | `admin123@192.168.13.247` | 共享`cann`容器 | 容器内`/data` |

交互方式：先SSH alias，再分别执行对应命令：

```bash
docker exec -it admin123-gdn /bin/bash   # 246
docker exec -it cann /bin/bash           # 247
```

非交互开发命令必须保留这一层：

```bash
ssh server-246 "docker exec admin123-gdn /bin/bash -lc '<容器内命令>'"
ssh server-247 "docker exec cann /bin/bash -lc '<容器内命令>'"
```

宿主和目标容器分别核`hostname`、`whoami`、`pwd`；开发文件只放上述容器持久目录。不要自行创建特权容器、更换挂载、重启共享容器或修改共享环境。

## 5. 通用规则与证据边界

1. 所有目标使用既有SSH公钥，不询问/嵌入/存储/打印密码。公钥失败或TCP超时作有限重试后记录状态，不能改用密码或尝试更高权限账号。
2. 未识别账号、容器或实际芯片前不构建/launch。先核身份、硬件、CANN、Python/torch_npu/ATK路径、逻辑映射，再核空闲和PID归属；信息与历史不同就以现场为准并更新本窗口记录。
3. 本项目最终加速比必须是**同一A3 chip、同一session/输入/软件环境**的C32和完整C64配对。A2可作机制与本平台精度/性能证据，不能与A3时间跨卡相除；更不能把A5参考速度当A3结果。
4. 新窗口与另外两条开发路线隔离source/build/venv/OPP/日志和物理chip。历史空闲记录不等于现在可用。未知PID不杀，不重置卡、驱动或服务，不做系统级安装。
5. A5代码是本任务参考，不因本清单自动授权使用共享A5账号；其他仅见于本机SSH config但未能确认用途的地址，也不自动归类A2/A3或使用。BMC不访问。

## 6. 本窗口（deepseek）实测的可用性备注，2026-12-05 17:00

用户 2026-12-05 追加明确授权：`179.183.2.2` / `179.162.5.2` / `179.166.1.3` 三台 A2 全部作为备选。
使用约束不变：**若在 A2 上取 C32 性能，C64 必须在同一台 A2、同一 session、同一输入上配对测量**，
不跨机器求倍率；A3 的 1.8× 目标仍只在 `199.211.3.2` 上用 A3 配对成立。

现场探测结果（只读探测，未构建、未占用设备）：

| 入口 | 连接 | 现场状态 |
|---|---|---|
| `chenlinxin@179.166.1.3` | 公钥可登 | 8×`Ascend910B3`；CANN `9.2.0` 与 `9.3.0.P008` 均在 `/usr/local/Ascend/`；`/usr/local/Ascend/cann-9.2.0/bin/msprof` 存在。`/home/chenlinxin/codex-kda-c32-a3-*/venv` 为 Python 3.10.12 + torch 2.7.1 + torch_npu 2.7.1.post6 + ATK 26.9.24；**必须先 `source /usr/local/Ascend/cann-9.2.0/set_env.sh`**，否则 `torch_npu` 后端起不来。根盘 2.5T 可用。 |
| `wys@179.162.5.2` | 公钥可登 | 8×`Ascend910B3`；无 `/usr/local/Ascend/cann-*`（CANN 走 `~/ascend` 或镜像内），`msprof` 不在默认 PATH。`/home/wys/kda-c64-fwdh-k256-20261127/venv/bin/python` 存在（历史 C64 环境）。`/home` 5.3T 可用，根盘仅 39G。NPU 2/3/5/7 有 ~38GB 历史占用，NPU6 有多个进程，需重查。 |
| `wys@179.183.2.2` | 公钥可登 | 8×`Ascend910B3`；`msprof` 不在默认 PATH；`/data` 独立 3.5T（1.7T 可用）。NPU4/6/7 有进程，其余空闲。 |

**关键发现：`179.166.1.3` 上 `msprof --task-time=l0` 可用**（最小 `torch_npu` 矩阵乘即产出
`mindstudio_profiler_output/op_summary_*.csv`），而 `199.211.3.2` 当前对任何应用都采不到数据
（详见 `deepseek-progress.md` 第 1 节）。因此本窗口把 A2 `179.166.1.3` 作为
**Task Duration 的替代测量平台**，并按要求在同一台 A2 上配对 C64；A3 侧继续用配对 wall +
kernel 内计数推进，并在 msprof 恢复后补 A3 正式口径。

## 7. 清单来源

- 当前用户最新纠正（2026-12-05）：旧`a2-server`不可用；此条覆盖停用入口的旧路由。
- 用户AGENTS：blue-910b3-server/admin123、246个人容器、247共享容器和持久目录规则。
- 本分支`fla/ops/ascendc/kda/chunk_kda_fwd_fused/docs/a3_c32_v2/pc-lookahead-a2-measurement-2026-12-02.md`、`pc-gate-parallel-scan-2026-12-03.md`：179.166.1.3的C32 A2证据。
- 本地旧交接`outputs/kda-c64-fwdh-next-generalization-review-20261128/DEVELOPMENT_PROMPT.md`及旧FwdH `progress/PROGRESS.md`：179.162.5.2、179.183.2.2、199.211.3.2、179.166.1.3的明确账号和授权记录。
- 本分支历史A3 G1–G5回执：199.211.3.2 / Ascend910_9362 / CANN9.3P009。所有版本和在线状态均须新窗口现场重查。
