# MI355X · Compass 各模型校准复现 recipe（索引，2026-12-14）

本目录每个模型一份 recipe，供没参与过该模型的同事复现 Compass 校准。每份都按同一模板写：0 速览、1 环境、2 部署、3 内存读数与冒烟、4 校准设计、5 校准录制、6 拟合、7 选定、8 仿真与验证、9 数据与工具位置、10 已知局限，最后附来源。复现按三步走：

- **重拟合**：用现有 CAL 记录重建最终 law，只需 CPU。
- **重录**：在 GPU 上重录 CAL。
- **验证**：仿真对真跑评分。

第 9 节的每一行都标了 ✅（写明怎么核实的）或 ⚠（写明为什么没能核实）。

通用流程以主线 jgong5/ATOM `feature/atomcompass_new`（tip `18c659185b`）为准，各 recipe 不再重复：

- `scripts/compass/calib/README.md`
- `.claude/skills/compass-calibration/SKILL.md`
- `atom/compass/design/07_calibration_toolchain.md`

## 五个模型

| 模型 | 文件 | 最终 law / 配置 | 代码合入主线 | 精度（详见 #823） |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | [dsv41.md](dsv41.md) | Cell A DPA4 `hcT6PF_hkbc`；DEPA2 `de2PbPMf1PLFBL_hkb`；Cell B IRSW4（`v2gA_h0bsq_r3kpsC` + IRSW4 env）；Cell C 只验证 | #4292 `09121af34`，#4480 `4ff46b140` | Cell B 的 6 次抽样平均都在 10% 内；Cell C 2P2D −15.3，owner 接受为残差 |
| MiniMax-M3.1-Flash | [m31.md](m31.md) | Cell A `v2MFS_hkbx`；Cell B K2（COMBO4D + PIPE + PUT_OWNER）；Cell C 只验证 | #4640 `af050b3d4`，#4680 `207fce184`（opt-in） | 4 seed 下 calhi1 −16.1、c160 −22.6，未闭环 |
| GLM-5.3-Flash | [glm53.md](glm53.md) | Cell A `calv2a12345_dmM0tqS2k`；Cell B `glmBcal3`（候选 3） | #4435 `48750c59f` | A、B 均 7/7 在 10% 内 |
| Qwen3.8-Flash-Next | [qwen38.md](qwen38.md) | Cell A `q38a1r_sldsrpt`（TP1，seqs 256）；Cell B 只做了仿真 | #4357 `0e09baf95`（+#4362） | Cell A 7/7 在 10% 内；c512 TPOT −8.8，未达 owner 要求的 5% |
| Kimi-K3.1 | [kimi_k31.md](kimi_k31.md) | Cell A `K-mergeWL`（11-27 已移交其他集群，12-01 起改做 K3）；Cell B 不存在 | 部分开关 12-09 随 #4579 合入 | 只有 c1/c8；c32 以上没有有效录制 |

## 今天能复现到什么程度

| 模型 | 重拟合（CPU） | 重录（GPU） | 验证 |
|---|---|---|---|
| DSv4.1 | Cell B：用数据包一条命令即可；Cell A：要用本地脚本 | 从没在主线 `calibrate.sh` 上用 GPU 端到端跑过 | Cell B 只能在 `7df2238af` / `4ff46b140` 上跑，tip 上跑不了 |
| M3.1 | Cell A 可以；Cell B 的 law store 从没端到端重拟合过 | Cell B 的 CAL 早于 0-JIT 规则 | **只能在 K2 树 `a9d2c1ab4`（jgong5 备份分支 `wip/p2/k2`）上跑**，单靠主线跑不了 |
| GLM-5.3 | 可以（本地脚本，tip 上要 rekey） | 有 3 份记录违反 0-JIT 规则，需重录 | 可以（tip 上未验证） |
| Qwen3.8 | 可以（law 只在 g08，tip 上要 rekey） | 重录 = 连同目标点整套重做（约 17 GPU-h） | Cell A 可以；Cell B 没有真跑 |
| Kimi-K3.1 | c1/c8 可以（52 GB 记录在 g08/g34） | 要 owner 批准；从没扩到 c8 以上 | c1/c8 可以 |

## 五个模型共同的障碍（别人复现之前要先解决）

1. **工具只在个人目录**。设计、录制、拟合、仿真、评分脚本大多在 `$AS/` 下，目录权限 `drwxr-x---`，组外读不到。唯一的例外是 DSv4.1 Cell B：它有数据包，工具也已入库。
2. **有代码树不在主线**。12-14 已把其中三个推到 jgong5 的备份分支（只备份，不开 PR），一个仍只在本地：
   - M3.1 K2 树 `a9d2c1ab4`：`wip/p2/k2`；
   - Kimi 拟合树 `59fdfa7e0`：`wip/752-kimi31-fit`（另有两个已推送的等价树 `541d14029` / `600439e21`）；
   - Qwen 的 Cell B 仿真开关 `5a5bdaa67`：`wip/752-qwen38-cellbsim`；
   - M3.1 的 mi308 overlay `4aa2c6540`：**仍只在 mi308-15**。它的提交标明只供本地使用，所在仓库又是浅克隆，所以没推。
3. **law 和数据只在 g08 `/var/tmp`，没有备份**：
   - Qwen 的最终 law；
   - GLM 重新 rekey 后的 law 副本；
   - M3.1 K2 的 law store 和 `fit_e_capfree.py`；
   - DSv4.1 IRSW4 数据包（9.1 GB），还没搬到 `/share_nfs`。
4. **主线 tip 的 atom digest 已经变了**：所有 law 都要先 rekey（`scripts/compass/pair/rekey.py`）。没有哪个模型在 tip 上重新验证过精度。
5. **旧 CAL 记录早于 12-04 的 0-JIT 规则**：GLM 有 3 份记录、Qwen 的 CAL 有 3 次 JIT、M3.1 Cell B 的 CAL 也在其中。按现行规则复现就得重录。
6. **issue 正文过时**：#825 停在 12-01，#823 的 GLM 一行仍是 6/7。各份 recipe 第 10 节和附录都列了来源冲突，以最新的 owner 裁定为准。

## 路径约定

- `$AS` 指作者在 pit2 共享 `/home` 下的 `agent_scratch` 目录。目录权限是 `drwxr-x---`，组外读不到，要用其中的工具请向作者要副本（见障碍 1）。
- `/var/tmp/...` 路径都在 g08（`pit2-p03-g08`）上，除非另有说明。
- 各份 recipe 自己定义的变量（如 `$K`、`$Q`、`$R`），定义见该 recipe 本身。
- 各份 recipe 的附录列出了它引用的来源（issue、评论、提交）。
