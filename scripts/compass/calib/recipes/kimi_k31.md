# Kimi-K3.1 · Compass 校准复现 recipe（2026-12-14）

> 路径约定：`$AS` 指作者在 pit2 共享 `/home` 下的 `agent_scratch` 目录（组外读不到），`/var/tmp/...` 默认在 g08 上。详见 [README.md](README.md)。

> 本页描述 **11-27 移交时** Kimi-K3.1 的校准状态，以及交接包放在哪里。12-14 只做了只读核对（ls、sha256、git、gh），没有重跑任何拟合、仿真或录制。
> 所有 sha、路径、law 名都已核对过，核对方式见第 9 节。没核实的标为 ⚠。

## 0. 速览

**状态：已移交、已归档。**
- **11-27**：Kimi-K3.1 交给其它集群的团队接手。依据是 LLM-Booster #768 11-27 的评论和交接总页 #835。
- **12-01 起**：本组的 Kimi 线改做 **Kimi-K3**，配置照 ROCm/ATOM CI，见 #835 第 9 节的注、#768 12-02 的注和 #791 A8。#835 第 9 节保留为 Kimi-K3.1 的归档。
- 12-14 核对的结果：
  - g08 `/var/tmp/perzhang_compass/p752/kimi` 下没有 11-27 之后的文件；
  - #823、#824 各只有一行 Kimi-K3.1；
  - 没有找到 11-27 之后的 Kimi-K3.1 录制、law 或评分。
- 其它集群那边做了什么，从 pit2 无法核实（⚠）。

**交接包**：
- 位置：wuhuikx/LLM-Booster（私有仓库）`main` 分支，提交 `53cf119`，目录 `compass/handover/`。
- 内容：`kimi/` 605 个文件，加上 `tools/`、`m31pd/`、`MANIFEST.md`。
- 入口：先读 `compass/handover/kimi/STATE.md`。
- 本机副本 `$AS/handover/`（只读参考，勿复制）。

| Cell | 最终 law / 配置 | 代码基准 | 精度（误差 = 仿真 / 真跑 − 1） | #823 |
|---|---|---|---|---|
| **A**：单机 PD 混合，TP8 + DCP8，bf16 KV，KDA | **`K-mergeWL`**（见表下说明） | 见表下说明 | c1、c8 两档，各 3 个 seed，全部在 5% 以内（下表）。c32 真跑作废；c64–c512 从未录 | 没有 Kimi-K3.1 的表，只在「其它模型」里有一行（见第 8 节的冲突说明） |
| **B**：P 用 CPP、D 用 DCP | **不存在**：没有录制、没有 law、没有仿真 | ATOM 侧被 ROCm/ATOM#3629（open）挡住。compass 主线同样拒绝（`atom/compass/runner/overrides.py` `_refuse_kda_regions_across_stages`）。见第 2 节 | — | — |

**Cell A 的 `K-mergeWL` 由三部分组成：**
- step law 用 **K-merge**，token `3140af83e01b`；
- host law 用 **WL**，token `9cd90380f705`；
- 内存读数 `1a95e12ae6bc`。

**Cell A 用到的代码：**
- 录制树：`6bcfc3cc8`（在主线上）。
- 拟合与仿真树：`59fdfa7e0`。12-14 已推到 jgong5 备份分支 `wip/752-kimi31-fit`，g08 上也有快照。另有两个已推送的等价版本：
  - `541d14029`（jgong5 `pit2/752-kimi2-pre-rebase`）；
  - `600439e21`（jgong5 `pit2/752-kimi2`）。
- 以上树的 atom digest 都是 `7d7bd41e`。

| c | TTFT1 P90 | TPOT P90 | 吞吐/卡 | 命中率 |
|---|--:|--:|--:|--:|
| 1 | −3.7 | +0.4 | +0.4 | 0.0 pt |
| 8 | +2.1（seed 间 −9.8 … +8.2） | +4.8 | +0.6 | −0.2 pt |

TTFT1 是在第一个 token 计时的 TTFT，见第 8 节。

**今天在 pit2 能复现什么：**

| 部分 | 能否复现 | 说明 |
|---|---|---|
| 1. 重新拟合 K-mergeWL（只用 CPU） | **能** | 校准记录、读数和 g08 上的树快照都还在；镜像 `ad256a94209d` 也在 g08 上。11-26 在 `541d14029`、`600439e21` 上重拟合，与原 law 逐字节相同（STATUS_1126 §5–6）。本 recipe 没有重跑 |
| 3. 仿真验证 c1、c8 | **能** | 目标真跑、law store、仿真树都在 g08 上 |
| 2. 重新录制 | **技术上能，流程上不能直接做** | 权重、镜像、录制树和冻结设计都在。但 owner 11-25/26 暂停了 Kimi 的 GPU 工作，12-01 起这条线改做 Kimi-K3，要重录必须先找 owner 放行。录出的是新数据，不会与旧 law 逐字节相同 |
| c32–c512 真跑 | 从未做过 | 只有一份没执行的计划（`docs/GPU_PLAN_1126.md`） |
| Cell B | 不能 | ATOM 起不来 |

**和主线（`feature/atomcompass_new`，tip `18c659185b`）的关系：**
- 拟合要用的三个开关现在都在主线上：
  - `COMPASS_FIT_KDA_DROP`：`37e8395a02`，12-09 经 jgong5/ATOM#4579 合入；
  - `COMPASS_FIT_LAUNCH_WAIT`：`d15fd1678`，11-29 经 #4292 合入；
  - `COMPASS_FIT_HOST_LONG_CONTEXT`：`adbf1951e`，11-29 经 #4292 合入。
- 评分开关 `COMPASS_ONE_REAL_FIRST_TOKEN` 也在主线上（`622eaabb4d`，经 #4579）。
- **但不能直接在主线上复现：**
  - 主线的 atom digest 已经不是 `7d7bd41e`；
  - law 的 key 现在含 law 自身的 digest（`9d608d17f`、`9f953e1b5`）；
  - 所以在主线上，K3.1 的读数和 law 会被拒绝。jgong5/ATOM#4581 对 Kimi-K3 写了同样的情况。
- #4581 的裁定（12-10：重录，选项 (c)）只针对 Kimi-K3。**Kimi-K3.1 没有对应的裁定。**

## 1. 环境

| 项 | 值 | 来源 / 核对 |
|---|---|---|
| 镜像 | `rocm/atom-dev:nightly_202611151511` = `rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c`。栈：rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7 / torch 2.10.0+rocm7.2.4.git3d3aa833 | g08 `docker images` 里有 ✅；栈信息取自 law 的 published 行 |
| 录制树（读数、校准、目标真跑） | jgong5/ATOM `6bcfc3cc8`（752/dev，已在主线历史里），atom digest `7d7bd41e399d…`。g08 快照：`/var/tmp/perzhang_compass/tree/6bcfc3cc8/ATOM` | ✅ `git merge-base`，ls |
| 拟合树（K-mergeWL） | `59fdfa7e0`：752/dev `9eb379790` 加三个提交：`7a9ef5e44`（KDA_DROP）、`e9edaa6bb`（LAUNCH_WAIT）、`59fdfa7e0`（LONG_CONTEXT）。12-14 已推到 jgong5 `wip/752-kimi31-fit`，g08 快照为 `/var/tmp/perzhang_compass/tree/59fdfa7e0/ATOM`（`.compass-commit` = `59fdfa7e016c…`）。已推送的等价树见下面两行 | ✅ |
| 已推送的等价树 1 | `541d14029`（`pit2/752-kimi2-pre-rebase`，是 59fdfa7e0 做 black/ruff 之后的版本）。g08 有 tar：`p752/kimi/snap/compass-541d14029.tar` | ✅ ls-remote |
| 已推送的等价树 2 | `600439e21`（`pit2/752-kimi2`，基于 752/dev `a6a33bf02`，含 `ac94c888c`、`881bfce0d`、`600439e21`）。g08 有 tar：`compass-600439e21.tar` | ✅ ls-remote |
| 只拟合 step law（K-merge） | `190af31bb`（`pit2/752-k31-kmerge`） | ✅ ls-remote |
| TTFT1 评分 | `one_real.py` 要能读 `COMPASS_ONE_REAL_FIRST_TOKEN`：<br>• 当时用的是 `dddd2c4c5`（`pit2/752-kimi3`），g08 工作树 `p752/kimi/wt/752-kimi3`；<br>• 主线 `622eaabb4d` 起也有，但主线的 one_real.py 读旧记录是否给出相同数字 ⚠ 未核实 | ✅ ls-remote |
| aiter | 95d211284（镜像自带） | law key |
| 权重 | `/share_nfs/models/moonshotai/Kimi-K3.1-Pro`（pit2 NFS）。config.json sha256 `d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202`，等于 law / 读数 key 里的 model。文档写「112 个文件」，12-14 `ls` 看到 111 个条目 | ✅ sha256，ls |
| 节点 | step A 在 g27；校准和目标真跑都在 g34；拟合和仿真在 g08 的 CPU 容器里 | ✅ ls |
| 主机 CPU | AMD EPYC 9575F（g34 = g08）。host law 的 key 里有 CPU 型号 | ✅ host law key |
| CPU 容器 | 原来用的 `perzhang_752_cpu`（g08）已经 Exited 3 天，而且挂载已重建过（现在只挂 `/home`、`/var/tmp/perzhang_cellb2`、`/var/tmp/perzhang_compass`）。请自建容器，挂载见下面的代码块 | ⚠ 原容器不可复用 |
| 仿真 / 客户端 venv | g08 `/var/tmp/perzhang_compass/venv-sim`、`venv-client` | ✅ ls |
| 负载 traces | g08 `/var/tmp/perzhang_compass/inputs/cc/traces.jsonl`（sha256 `29b6a19e751f…`），容器内挂为 `/cc/traces.jsonl` | ✅ sha256 |
| GPU 租约形状 | 整机 `-g 8`，单节点，节点上不能有别人的任务。这是性能类录制，**不加 `--functional`**。不要用 g08（仿真主机）。每块录完立即 `gpool release`。规则见 `/share_nfs/yajizhan/gpu-pool/skill/SKILL.md` | — |

自建 CPU 容器的写法（没有 GPU；`/var/tmp/perzhang_compass` 只读挂载，避免误写原数据）。这是建议写法，没有实测过；原容器当时是读写挂载：

```bash
docker run -d --name <you>_k31_cpu --network host --cpuset-cpus <空闲核> \
  -v /var/tmp/perzhang_compass:/var/tmp/perzhang_compass:ro \
  -v /var/tmp/perzhang_compass/inputs/cc:/cc:ro \
  -v /share_nfs/models:/share_nfs/models:ro \
  -v /var/tmp/<you>_k31:/var/tmp/<you>_k31 \
  rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c sleep infinity
```

**环境变量（会进入读数和 law 的 key，所有读数、录制、仿真都必须一样）：**
- 只导出这三个：`AITER_LOG_LEVEL=WARNING ATOM_DISABLE_MORI_EP=1 ATOM_MONO_ENABLE=1`。
- **不要**导出 `OMP_NUM_THREADS`。它是 PERFORMANCE_KEY，导出后 key 对不上，读数和 law 会被拒绝。
- 仿真限 CPU 用 `taskset`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `nice`。
- 不开 `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`：step A 没有出现 OOM，于是定为不开，之后一直保持。
- 定义文件：交接包 `kimi/scripts/env_k31.sh`，sha256 `47a9a182ead2…`，与 FROZEN.md 登记的一致。`k31_args 8` 给出服务参数。

## 2. 部署

### Cell A（TP8 + DCP8）

服务参数（`env_k31.sh` 里的 `k31_args 8`），所有读数、录制、仿真都用这一行：

```
--model /share_nfs/models/moonshotai/Kimi-K3.1-Pro --trust-remote-code -tp 8 --decode-context-parallel-size 8 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 --max-num-seqs 64 --block-size 128 --max-model-len 1048576
```

各项取值的来源：

| 项 | 值 | 来源 |
|---|---|---|
| TP / DCP / DP / EP | TP8，DCP8，DP1，不开 EP（`ATOM_DISABLE_MORI_EP=1` 进 key） | recipe `recipes/Kimi-K3.1.md` 的 Launch 一节（主线与 ROCm/ATOM main 是同一个 blob `d9b5de928686`）。recipe 说 TP4 放不下 |
| KV / index cache | bf16 KV，index cache 必须 fp8 | recipe |
| max-num-seqs / block | 64 / 128 | recipe |
| max-model-len | **1048576**（recipe 写 131072） | #752 的偏离：agentic 请求超过 131072，与 M3.1 的处理相同 |
| 前缀缓存 | 开（ATOM 在这个分支上的默认值）。KDA 状态每 8192 token 存一次 checkpoint（`state_checkpoint_interval_tokens` 的默认值） | #752 的偏离，见 env_k31.sh 的注释 |
| 投机解码 | 不开 | #752 |
| mnbt / chunk / gmu / CUDA graph | 16384 / 16384 / 0.9 / 开，档位 [1..8, 16, 32, 48, 64]，没有 prefill bucket | ATOM 默认值，在 run.json 里核对过（STEP_A.md） |
| mono decode | 开（`ATOM_MONO_ENABLE=1`，进 key） | recipe |
| KV 池 | 每 rank 5929 block。一个 block 在 8 个 DCP rank 上各放 128 token，合计 6,071,296 序列 token。算上 KDA checkpoint（每个占 15 block），实际可用约 2.11M | 读数 `1a95e12ae6bc`；cal 的 check |

客户端（目标真跑和仿真相同）：
- aiperf agentx，计时窗口 1800 s，每 lane 预热 10 个请求（W=10）。
- `--tokenizer-trust-remote-code`（即 `$K31_CLIENT_EXTRA`）。
- 环境变量 `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000`。

### Cell B（P CPP，D DCP）：不存在

- **出处**：#768 的总表摘要（11-25 截图）写的是「PD 分离的典型配置：prefill CPP，decode DCP」。CPP 指 prefill 用流水线并行，见 #778 的 CPP 对账点 M3.1 P PP4×TP1。
- **ATOM 侧**：ROCm/ATOM#3629（open，11-20）写明 K3.1 的目标拓扑是「PP8×TP1 prefill → TP8×DCP8 decode over Mooncake」。现状是 ATOM 启动即拒绝：`NotImplementedError: kimi_linear disaggregated serving does not support pipeline parallelism with a sparse MLA indexer`。
- **recipe**：`recipes/Kimi-K3.1.md` 写明「PCP is rejected while the model is built」，「KV transfer … untested」。ROCm/ATOM 没有 Kimi-K3.1 的 PD recipe。
- **compass 主线**：`overrides._refuse_kda_regions_across_stages` 按 ATOM 的同一条件拒绝（5191ef76a3，#2379）。
- **#778**（12-10 收口）：「Kimi-K3.1 的 CPP → DCP 仍卡在 ROCm/ATOM#3629」。
- **核对结果**：g08 / g34 / g27 上、交接包里、jgong5 的 `pit2/752-kimi*` 分支上，都**没有** Kimi-K3.1 的 PD 录制、law 或设计。STATE.md §6.7 和 #835 第 9 节也写「Cell B 没有开始」。
- 如果要做，参考交接包的 `m31pd/`（M3.1 1P1D/1P2D 线），前提是 #3629 先在 ATOM 落地。

## 3. 内存读数与冒烟

### step A（11-24，g27 整机，租约 L3d8813，树 `0510b4492`）

- 读数 `e00003ea7bce`，冒烟 c8 120 s，有 23 次 JIT（冒烟允许）。
- **两者都已被取代或不能用于拟合：**
  - 那个树的读数 key 里没有 `dcp_config`；
  - 冒烟的 step 行没有 `kda` 计数。
- 原件在 g27 `/var/tmp/perzhang_compass/p752/kimi/{mem_dcp8,mem_dcp8.cold,smoke_c8,store_v2}` ✅（ls）。
- step A 的结论：
  - 权重从 NFS 加载约 3.5 min，热启动服务就绪约 7.7 min；
  - gmu 0.9 放得下 64 个 KDA 状态槽（64 × 56,171,520 B = 3.35 GB）；
  - 不需要 expandable segments。

### 现用读数 `1a95e12ae6bc`（11-24 18:14，g34，录制树 `6bcfc3cc8`）

命令（`stepB/k31_cal_gpu.sh memory`）：

```bash
k31_compass measure memory --gpu 0,1,2,3,4,5,6,7 --store $K31/store_v2 --out $K31/mem_dcp8_dev -- $(k31_args 8)
grep '^published' $K31/logs/mem_dcp8_dev.log      # published memory_readings(...) as 1a95e12ae6bc
```

- **每 rank 的读数**：总显存 287.98 GB，预算 259.19 GB（0.9），peak_torch 208.72 GB，available_for_kv 25.33 GB，得到 `num_kvcache_blocks` **5929**（block 3,981,312 B）。KDA 状态子池 64 × 56,171,520 B。
- **核对**：
  - 8 个成员；
  - key 里有 `decode_context_parallel_size` 8、`dcp_config`、上面三个环境变量、`max_model_len` 1048576。
- **存放位置**：
  - g34 `p752/kimi/store_v2`：读数目录 root-only，store 共 451 MB，含 JIT 库；
  - g08 `p752/kimi/store_g34`；
  - 交接包 `kimi/data/g08_p752_kimi/laws/K-mergeWL/store/memory_readings/`。
- **重录时的检查项**（RUNBOOK G1）：
  - `rocm-smi --showpids` 为空；
  - 树干净，sha 和 atom digest 与约定一致（`digest.py`，交接包 `tools/gpool_lease/deps/digest.py`）；
  - `env | grep -E 'OMP_NUM_THREADS|HIP_VISIBLE'` 为空；
  - 读数发布后，run.json 和 server.log 的 `num_kvcache_blocks` 应为 5929；
  - 冒烟的 step 行必须全部带 `kda`。

## 4. 校准设计

通用流程见主线的 `scripts/compass/calib/README.md`、`.claude/skills/compass-calibration/SKILL.md` 和 `atom/compass/design/07_calibration_toolchain.md`（tip 18c659185b 上都在 ✅）。Kimi 特有的部分如下。

### 配置

- 文件：`scripts/compass/calib/cellA_k31.json`，取 `6bcfc3cc8` 的版本。主线上的同一文件最后改动就是 6bcfc3cc8，内容相同。
- sha256 `0cb8dd365a3bcd3ee8a96b0ca0434223e38f7ff518a1e9f40f52e80d4fac2a74`。主线、6bcfc3cc8、交接包 `data/calib_design/configs/frozen_cellA_k31.json` 三处一致 ✅。

### 部署块

- dp 1，tp 8，dcp 8，rungs [1..8, 16, 32, 48, 64]，mns 64，mnbt / chunk 16384，block 128，max_model_len 1048576。
- **kv_tokens 6,071,296**：752/dev `dbfea6653` 修正后的值，等于 5929 × 128 × DCP 8。
- prefix_unit 8192，`kda_state` true，moe_routing [896, 16]。

### 生成器与预演

工具是 `scripts/compass/dry_v1.sh`，它调用 `gen_v1.py` 和 `plan_v1.py`。这些工具在主线和 6bcfc3cc8 上都有 ✅。原命令（交接包 `kimi/scripts/stepB/dry.sh`）：

```bash
nice -n 10 bash $T/scripts/compass/dry_v1.sh $T/scripts/compass/calib/cellA_k31.json <planning law dir> <out dir>
```

- **规划 law**：STAND-IN，即交接包的 `data/calib_design/planning_laws/standin/`（由 `stepB/standin_law.py` 生成）。
  - prefill 基础列与 decode rung 1 取冒烟拟合的值；
  - KDA 列是合成的；
  - decode rung 2–64 也是 stand-in 价格。
- **注意版本**：要重新生成出**相同**的设计，必须用 `6bcfc3cc8` 的树。752/dev `731376dea` 之后，`deploy.from_record` 给 KDA 记录的 prefix_unit 改成了按恢复点算（冒烟上是 1024），生成的设计会在前缀命中位置上不同（FROZEN.md 末尾的 Note）。
- **冻结的 9 段**：

  | 段 | 内容 |
  |---|---|
  | D-v1 | c64，64 req |
  | D-v2 | c64，128 req |
  | D-v3 | c64，128 req |
  | D-v3low | c64，128 req |
  | P-quads | router，c1 |
  | P-backlog | c4，122 req |
  | P-trickle | c3，33 req |
  | P-rows-a | c64，2000 req |
  | P-rows-b | c1，160 req |

  各段按 drain 事件串接。
- **预演结果**：通过，预测 **38.2 GPU 分钟**（服务启动 480 s）；各 decode rung ≥ 240 个 GPU-bound 步。
- **预先登记的风险**：用模拟服务器回放时，prefill 的 `kda_seqs` 与 `kda_pad_blocks` 相关 0.90，VIF 会不过。原因是 prompt 由整 64-token 的 trace block 加固定 chat 模板构成，N_Q mod 32 只落在少数几个余数上。登记的处理：如果真录也不过，按 FAILED 报 owner 裁定，不放宽门槛。

### 冻结（FROZEN.md，11-24 15:45 UTC）

| 项 | sha256（12-14 对交接包复核 ✅） |
|---|---|
| `design.json` | `32a1f78b0811b6055ac2c8baed1173fedcde052655bcff204b27545743fdc391` |
| `plan.json` | `1f2eef44676864c3c370ab00fbc27a05bdfce73ba1520484b000e15592e139d0` |
| 9 段 trace（`cat *.jsonl \| sha256sum`） | `582e43915a17d27ee3444879e79a03ea4341b11111387ea6b66c74895be82539` |
| 规划 law `standin/law.json` | `43b2ed7528fc11e6939109eb34257ccf0f096edb983c117b963af6f5ed8e2291` |
| 规划 host law | `f873ed5c836f…` |
| JIT 预热设计 `configs/warm.json` | `223acd1a61dc…`（traces `0bb173bd…`；只预热，不录、不拟合） |

- 冻结的验收标准用 #739 的门槛（`deploy.ACCEPTANCE`）：
  - VIF ≤ 10；
  - G ≤ 1%（decode）/ 2%（prefill）；
  - 每档 ≥ 60 个 GPU-bound 步，每列 ≥ 3 个取值，满秩；
  - 单 DP rank 下 `graph_padding` 与 `row_padding` 互为别名，按规则 2.4.6 豁免。
- 文件位置：
  - 交接包 `kimi/data/calib_design/{frozen_design,warm_design,configs,planning_laws}`；
  - 原件在 VM `$AS/752/kimi/stepB/dry/{frozen,warm}`（本地）。

## 5. 校准录制

### 已做的录制

时间：11-24，g34 整机，租约 Ld55569，18:04–19:56 UTC。树是 `6bcfc3cc8` 快照，store 是 g34 `p752/kimi/store_v2`。

驱动是交接包 `kimi/scripts/stepB/k31_cal_gpu.sh`，在整机 GPU 容器里按顺序跑 `precheck memory warm cal post`，任何一步失败就停：

```bash
docker exec <gpu 容器> bash -c 'TB_SHA=6bcfc3cc8d3307521652c673e6da544f29b30d78 \
  bash <stepB>/k31_cal_gpu.sh precheck memory warm cal post'
# cal 一步的实际命令（脚本里）：
MODEL=$K31_MODEL HARNESS_PYTHON=/var/tmp/perzhang_compass/venv-client/bin/python \
  bash $T/scripts/compass/cal_v1.sh $DESIGN $K31/cal record --gpu 0,1,2,3,4,5,6,7 --store $K31/store_v2 -- $(k31_args 8)
```

各步做的事：

| 步 | 内容 |
|---|---|
| precheck | 核对树、atom digest `7d7bd41e`、没有多余环境变量、没有 KFD 进程、`hip_visible` 和 torch / rocm-smi 的 8 条总线一致、config.json、store |
| warm | 不录的 JIT 预热（warm design）。它的编译产物存进 store 的 JIT 库 |
| cal | 一个 `compass record` 服务，9 段按 drain 串接 |
| post | `check_record_k31.py`：0 次 JIT、7718/7718 行带 `kda`、DCP 8 + `dcp_config`、5929 block、key 里的环境变量正确、2769 个请求、0 个没有 response id。然后跑 `check_v1.py`，对照 plan |

录制结果：

| 录制 | 结果 |
|---|---|
| `cal.jit1`（18:30–19:13） | 6 次 JIT（flash_kda、gemm_a16_w16、gluon k1/k2 等），**作废**（#3739），从未拟合 |
| **`cal`**（重录） | 服务 19:20:27 就绪，19:55:55 停止，约 43 min 整机（≈ 5.7 GPU·h）。<br>`check_record_k31`：OK。<br>`check_v1`：decode 每档都过（G 0.11–0.56%，每档 239–2542 步）；**prefill VIF 不过**（kda_seqs 19.9、kda_pad_blocks 13.7、query_square 13.1、tokens 12.9），G 0.86%。与预先登记的一致，交 owner 裁定（见第 7 节） |

- 整个租约约 1.87 h 整机，≈ 15 GPU·h，含读数、预热和一次作废的录制。
- 原件：g34 `/var/tmp/perzhang_compass/p752/kimi/cal` ✅。
- 拟合用的副本：g08 `/var/tmp/perzhang_compass/p752/kimi/g34/cal`，34 MB。内容是 `real/steps`（22 MB）和 9 段各自的 `<段>/l0/artifacts/client_run.json` ✅。
- 交接包里**没有**录制目录，只有检查结果：`data/g08_p752_kimi/g34/cal.check*.txt`、`cal/check.md`。
- FROZEN.md 提到的 `stepB/snap/cal.tar` 已经不在了（目录为空）⚠。

### 目标真跑（验证用）

驱动是 `kimi/scripts/stepB/k31_tgt_gpu_v2.sh`。每档的流程：
1. `compass record --gpu 0,...,7 --store $K31/store_v2 --out $K31/a_c<C>/real1 -- $(k31_args 8)`；
2. 在 CI 的 Prometheus 采集器（`.github/scripts/atomesh/observability/collect_metrics.py`）里跑 `client.sh --agentx --concurrency C --duration 1800 --stop`；
3. 跑 `check_record_k31.py`；
4. 有 JIT 的录制挪开，重录一次。
5. 录制前后都记 `uptime`。

| 目标 | 节点 / 时间 | 结果 |
|---|---|---|
| c1 real1 | g34，11-24 21:10–21:54 | 有效：0 JIT，132 个计分请求 + 11 个预热请求 |
| c8 real1（重录） | g34，11-25 ~00:37 结束 | 有效：0 JIT，516 + 87 个请求。第一次的 `real1.jit1` 有 2 次 JIT，作废 |
| c32 real1.jit1 | g34，00:38–02:51 | **作废**：计分窗口内 02:47:32 有一次 Triton `_gemm_a16_w16_kernel` JIT。只能作参考 |
| c64–c512 | — | 没录（owner 暂停） |

- c1、c8 加上 c32，约 5.7 h 整机，≈ 46 GPU·h。这是按日志推算的，含 c8 的一次重录和作废的 c32。
- 副本在 g08 `p752/kimi/g34/a_c{1,8}/real1`（129 MB / 211 MB，带 `real1-prom`）✅。

### 有效性门槛

1. 0 次 JIT（#3739）。
2. `check_record_k31.py` 结果为 OK。
3. 节点隔离：录制节点上不能有别人的 GPU 进程，也不能有自己的 CPU 仿真。
4. owner 11-27 定了停顿规则：`stallscan3.py --pause 1.0 --seed 1.0 --device-idle 0.5`，TTFT P90、TPOT P90、吞吐任一项移动 ≥ 1 pt 就作废。工具在交接包 `tools/validity_stall/`。
   - **c1、c8 从来没按这条规则重扫过**（STATE.md §2）⚠。
   - one_real.py 报告这两档计分窗口里 > 3 s 的整组停顿都是 0。

### 补齐 c32–c512 的 GPU 计划（未执行）

见 `docs/GPU_PLAN_1126.md`：
- Kimi 约 3.8 请求/分钟就饱和。按默认 W=10，c64 要 3.5 h、c128 6.3 h、c256 11.9 h、c512 23 h，合计 ≈ 45 h 整机（≈ 360 GPU·h）。
- 提议改为 W=1，分三块：
  - K1：JIT 预热 + c32 重录 + c64，2.1 h；
  - K2：c128 + c256，3.2 h；
  - K3：c512，3.0 h。
  - 合计 8.3 h、≈ 67 GPU·h。仿真必须用相同的 W。
- 另一个方案是 W=2，12.5 h、≈ 100 GPU·h。
- 录之前应先补一段大上下文 decode 校准。这段**没有设计**。

## 6. 拟合

只用 CPU，只用 `cal` 一份记录拟合，目标真跑一律不参与。原脚本是交接包 `kimi/scripts/fit/fit_k31v2.sh`。

**不要原样运行它**：它会对 `$K31/laws/<NAME>` 先 `rm -rf`，会删掉原有的 law。下面是改成输出到自己目录的等价写法。把它存成文件，在第 1 节的 CPU 容器里用 `bash` 运行：

```bash
#!/bin/bash
# refit_k31.sh NAME : K-mergeWL（默认）或 K-merge；输出到 /var/tmp/<you>_k31/<NAME>
set -u
N=${1:-K-mergeWL}
DATA=/var/tmp/perzhang_compass; K31=$DATA/p752/kimi; REC=$K31/g34/cal/real
MODEL=/share_nfs/models/moonshotai/Kimi-K3.1-Pro
case $N in
K-merge)   T=$DATA/tree/190af31bb/ATOM
           SW=(COMPASS_FIT_ROW_PADDING=1 COMPASS_FIT_KDA_DROP=kda_pad_blocks) ;;
K-mergeWL) T=$DATA/tree/59fdfa7e0/ATOM
           SW=(COMPASS_FIT_ROW_PADDING=1 COMPASS_FIT_KDA_DROP=kda_pad_blocks COMPASS_FIT_LAUNCH_WAIT=1 COMPASS_FIT_HOST_LONG_CONTEXT=131072) ;;
esac
O=/var/tmp/<you>_k31/$N; ST=$O/store
mkdir -p $O && cp -a $K31/store_g34 $ST            # 读数 1a95e12ae6bc + platform_readings + probe_record
CR=(); for e in $K31/g34/cal/*/*/artifacts/client_run.json; do CR+=(--client-run $REC $e); done   # 9 段 = 27 个参数
unset OMP_NUM_THREADS; for v in $(env | grep -o '^COMPASS_FIT_[A-Z_]*'); do unset $v; done
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /
env "${SW[@]}" COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1 nice -n 15 timeout 3600 \
  $T/scripts/compass/compass fit steps --backend step-linear --form history --model $MODEL $REC "${CR[@]}" \
  --store $ST --out $O/steps > $O/fit_steps.log 2>&1
env "${SW[@]}" COMPASS_FIT_GRADED_ONLY=1 nice -n 15 timeout 3600 \
  $T/scripts/compass/compass fit host $REC "${CR[@]}" --store $ST --out $O/host > $O/fit_host.log 2>&1
```

### 拟合开关

| 开关 | 作用 | 主线状态 |
|---|---|---|
| `--form history --model <Kimi>` | prefill 用 history 形式，`--model` 打开 5 个 KDA 列：kda_seqs、kda_saves、kda_forks、kda_moves、kda_pad_blocks。kda_saves 和 kda_forks 是常数 0，记在 `fit.zero` | #4014 的内容经 #4292 合入（932e0fda2 等） |
| `COMPASS_FIT_ROW_PADDING=1` | decode 每档的列为 `step, context, graph_padding, row_padding` | 在主线 |
| `COMPASS_FIT_KDA_DROP=kda_pad_blocks` | 去掉 kda_pad_blocks 这一列（它与 kda_seqs 共线），即 **K-merge** | 主线 37e8395a02（12-09，#4579）；原提交 190af31bb / 7a9ef5e44 / ac94c888c / 02291124f |
| `COMPASS_FIT_LAUNCH_WAIT=1` | 从 W_launch 标签里扣掉「等上一个 forward 的 device 结束」的时间，host law 记下 `launch_waits` | 主线 d15fd1678 |
| `COMPASS_FIT_HOST_LONG_CONTEXT=131072` | host law 加一列：上下文 ≥ 128k（即每个 DCP rank 16384 token）时 host 准备时间跳变，host law 记下 `long_context_tokens` | 主线 adbf1951e |
| `COMPASS_PREFILL_LABEL=record`、`COMPASS_FIT_GRADED_ONLY=1` | 标签按记录取，只用计分步 | 在主线 |

- **不要**同时开 `COMPASS_PREFILL_WAITS_PREVIOUS=1`（a6a33bf02，在 600439e21 的树里）。它修不了 Kimi 的机制 A（c8 prefill p50 仍 +50%），而且在 > 128k 上下文时会把真实的 host 工作当成等待扣掉（STATUS_1126 §6）。

### 预期输出（11-26 10:41 在 g08 拟合；12-14 已对 g08 原件和交接包核对 ✅）

- **日志**：
  - `fit_steps.log` 末行 `published step_linear_law(...) as 3140af83e01b`；
  - `fit_host.log` 末行 `published host_laws(...) as 9cd90380f705`；
  - 两行里都是 `source_root='atom_py-7d7bd41e…'`、`ptl='disabled'`、host `AMD EPYC 9575F 64-Core Processor`。
- **step 参数**：`$ST/step_linear_law/sha256-d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672-3140af83e01b/params.dp0of1.pp0of1.pcp0of1.tp0of1.json`。
  - sha256 = `f41a32aa28063cf8f2df7bd468baf61b48a15f4b21335d1fdbb43e3a2d472961`（md5 `63245409da39…`）。
  - K-merge、K-merge9、K-mergeW、K-mergeWL、K-mergeWLST 的 step 参数逐字节相同。
- **host 参数**：`$ST/host_laws/AMD-EPYC-9575F-64-Core-Processor-7d7bd41e399d309fca9acf621a49475-9cd90380f705/params.dp0of1.pp0of1.pcp0of1.tp0of1.json`。
  - sha256 = `8e4a7400343d3bd33f35dde35edef0f4a54e946634f29bb2e811a75f04628003`。
  - K-merge 的 host 参数是 `248db5453d45…`，K-mergeW 是 `8bc7859ef4cb…`。
- **token 只是 key，不是内容**：所有候选的 token 都是 `3140af83e01b` / `9cd90380f705`。比较时要比参数文件的 sha256。
- **耗时**：steps 加 host 共 24 s（`DONE`：`steps rc=0 host rc=0 24 s`）。
- **逐字节复现的证据**：
  - 11-26 在 `541d14029` 和 `600439e21` 上重拟合 K-merge 与 K-mergeWL，参数相同（STATUS_1126 §5、§6）；
  - K-merge9（7572b2c37）与 K-merge 参数相同。
  - 只在 g08（EPYC 9575F，OPENBLAS 4 线程）上做过；换 CPU 型号是否逐字节一致 ⚠ 未验证。
- **原件**：
  - g08 `/var/tmp/perzhang_compass/p752/kimi/laws/K-mergeWL/`：完整的 store、steps、host、law.json、tokens、env.txt、DONE；
  - 交接包 `kimi/data/g08_p752_kimi/laws/K-mergeWL/`：同样完整，**可以不重拟合直接用于仿真**。

### 不能这样复现的情况

- **只靠交接包重拟合**：交接包不带录制目录和 step jsonl，原 52 GB 都留在 g08。
- **在主线 tip 上重拟合**：开关都在，但 key 会变（atom digest 和 law 的 digest 都进 key），主线上的仿真会拒绝 `1a95e12ae6bc` 读数。这属于 #4581 选项 (b) 的情况，Kimi-K3.1 没有裁定。

## 7. 选定

选定规则是 #739：先过门槛，再比校准侧留一段（LOSO）误差，最后选改动最少的。**只用校准数据，目标真跑只做验证。**

1. **owner 裁定（11-24）**：cal 的 prefill VIF 不过（这是预先登记过的），owner 裁定「由留一段误差选」。于是拟合两个候选：
   - **K-all**：冻结形式，5 个 KDA 列，树 6bcfc3cc8，只开 `ROW_PADDING=1`；
   - **K-merge**：去掉 kda_pad_blocks，树 190af31bb。
   - 分析脚本是交接包 `kimi/scripts/fit/analyse.sh`，它调用 `g_k31.py` 和 `loso_k31.py`。输出在 g08 `p752/kimi/laws/analysis/{g,loso}_K-{all,merge}.{json,log}`，交接包里也有。
2. **门槛**：

   | | K-merge | K-all |
   |---|---|---|
   | prefill | 秩 7/7；最大 VIF 8.23（query_square）；G 0.32%；2128 步 | VIF 不过（tokens 12.9、query_square 13.1、kda_seqs 19.9、kda_pad_blocks 13.7），只有 G 过（0.37%） |
   | decode | 每档 G 0.11–0.57%，每档 ≥ 239 步。rung 2–64 按规则 2.4.6 按 G 判 | 与 K-merge 相同 |

3. **LOSO**（prefill，2117 步）：

   | | MAE | 合计偏差 | 最差 | P-rows-a 段 |
   |---|---|---|---|---|
   | **K-merge** | **15.2%** | +2.1% | +77% | 34.6% |
   | K-all | 20.3% | +4.5% | +129% | 58.4% |

   差别全在 P-rows-a 段。decode 两者相同。rung 4–8 的 LOSO MAE 很差（15–51%），因为这几档只靠 drain 到达，留出一段就失去那段的上下文范围。
   → **step law 选 K-merge。** K-all 拟合出的 kda_pad_blocks 系数本来就是 0，所以两者定价相同。

4. **host law（W、WL）**：两个开关都只用 cal 拟合，默认关闭，关闭时逐字节不变。逐步证据见交接包 `data/g08_p752_kimi/diag/gate_*.txt`。
   - **机制 A**：
     - Kimi 的 prefill 或 middle launch 要先等上一个 forward 离开 device，之后才是 170–190 ms 的 host 工作；
     - 记录里没有 `blocked_ns`，于是 W_launch 标签把这段等待也算了进去；
     - 结果：K-merge 把目标上小 prefill 的 launch 定价为 320–345 ms，实测 190–220 ms。
     - 加 LAUNCH_WAIT 后（K-mergeW），c8 TPOT P90 从 +12.0 降到 +3.0。
   - **机制 B**：
     - 上下文 ≥ 128k 时 W_pre 从 2–4 ms 跳到 45–55 ms；
     - K-mergeW 的 TTFT p50 因此反向偏到 −20%；
     - 加 LONG_CONTEXT（K-mergeWL）后修正。
   - 在 cal 上（样本内）按定价门槛比较，p10 / p50 / p90：

     | kind | K-merge | K-mergeWL |
     |---|---|---|
     | prefill | −33 / +1.3 / +142% | −4.0 / −0.4 / +15.9% |
     | middle | −43 / −0.5 / +10.8% | −1.3 / −0.2 / +0.7% |

5. **采用**：
   - STATUS_1126 写的是：「Host law recommended: K-mergeWL … The owner or the orchestrator rules」。
   - 之后协调者 1c 在 11-27 的汇总里，以及 #825（12-01）、#835 第 9 节，都把最终 law 记为 `K-mergeWL`。
   - **没有找到 owner 单独对 WL 两项的裁定**（⚠）。
6. **K-mergeWLST**：在 WL 上再开 `COMPASS_FIT_HOST_SMALL_CHUNK=2048 COMPASS_FIT_PACED_TAIL=1`。
   - 树是 WIP 的 `cf604ae09`，不在任何分支上；仿真用 `2d82db459`（`pit2/752-kimi4`）。这两个开关都**不在主线**。
   - 效果：c8 TTFT p50 −10.7 → −5.0，但 TPOT P90 +4.8 → **+6.3**，超过 5% 线。
   - 整理交接包的 agent 判为不采用，owner 没有裁定（#835 第 9 节）。

## 8. 仿真与验证

### 仿真命令

由交接包 `kimi/scripts/fit/sim_one_k31w.sh` 改写，在 CPU 容器里一次只跑一个（TP8 仿真很重）：

```bash
export K31_TREE=/var/tmp/perzhang_compass/tree/59fdfa7e0/ATOM        # K-mergeWL 的仿真树（11-26 实际用的）
source <交接包>/kimi/scripts/env_k31.sh                                # 三个环境变量 + k31_args
unset OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export MODEL=$K31_MODEL TRACES=/cc/traces.jsonl AIPERF_EXTRA_ARGS="$K31_CLIENT_EXTRA"
C=8; SD=0; W=10
LAW=/var/tmp/<you>_k31/K-mergeWL                                      # 自己的拟合输出，或 cp -a 一份原件；不要直接用原件的 store
O=/var/tmp/<you>_k31/sim/K-mergeWL_c${C}_s$SD; mkdir -p $(dirname $O)
export COMPASS_HARNESS_SEND_ORDER_SEED=$SD
nice -n 15 timeout 21600 $K31_TREE/scripts/compass/compass run --step-linear 3140af83e01b --host-laws 9cd90380f705 \
  --device mi355x --ptl disabled --store $LAW/store --out $O -- $(k31_args 8) > $O.log 2>&1 &
pid=$!; until [ -s $O/server.json ]; do kill -0 $pid || break; sleep 10; done
HARNESS_PYTHON=/var/tmp/perzhang_compass/venv-sim/bin/python nice -n 15 timeout 21600 \
  $K31_TREE/scripts/compass/client.sh $O --agentx --concurrency $C --duration 1800 --warmup-per-lane $W --stop
wait $pid
# 评分。aiperf 口径（与 11-26 相同的树）：
PYTHONPATH=$K31_TREE python3 -P $K31_TREE/scripts/compass/one_real.py /var/tmp/perzhang_compass/p752/kimi/g34/a_c$C/real1 $O
# TTFT1 口径（计分用）：COMPASS_ONE_REAL_FIRST_TOKEN=1，树用 dddd2c4c5（pit2/752-kimi3）的 one_real.py
```

- **仿真开关**：除了上面的 token、`--device mi355x --ptl disabled` 和 send-order seed，**没有别的仿真开关**。
  - W 必须和真跑相同：c1、c8 用 W=10。
  - 只有在给 c32 参考评分时才加 `COMPASS_ACCEPT_JIT_BUILDS=1`，因为 c32 真跑本身作废。
- **seed**：c1、c8 各用 0、1、2。c1 三个 seed 结果逐位相同。
- **在哪台机器跑**：
  - 11-26 只在 g08 上跑过（slot lock 队列 `sim_q_k31w.sh`，J=1）。
  - 现在请按 gpool 规则 15 和团队当前的 CPU 主机安排，不要放在录制节点上。
  - Kimi-K3.1 在其它主机上是否逐步一致 ⚠ 未验证。
- **墙钟**（g08）：
  - c1 约 9 min，真跑 34.3 min；
  - c8 8.6–13.8 min，真跑 35.6 min；
  - 加速约 3.2–3.7×。另加真跑服务启动 7–9 min。

### 评分规则（STATE.md §4、#835 §5，移交时的口径）

- **误差** = 仿真 / 真跑 − 1，对比该并发所有有效真跑的平均。c1、c8 各只有一次有效真跑。
- **计分指标与硬线**：
  - **TTFT1 P90**、TPOT P90、吞吐/卡：±5%；
  - 命中率：±2 pt；
  - 未命中输入 token：±5%；
  - P50 只列出，不计分。
- **seed 数**：c1、c8 跑 3 个；c ≥ 32 跑 6 个。
- 仿真里有任何拒绝（refusal > 0），这次仿真作废。
- **TTFT1**：真实 Kimi 有 27–46% 的回复以正文开头（c1 51/132，c8 240/516）。这些回复的第一个 token 所在 chunk 没有文本，aiperf 的 TTFT 实际落在第二个 token 上。所以 Kimi 计分用 TTFT1，aiperf 的 TTFT 并列展示（1c 11-26 决定）。
  - 「仿真里按比例让回复以正文开头」的开关没有做。规定这个比例不能取自目标真跑；即使以后做了，计分表里也必须关闭。
- **10% 标准**：owner 11-28/29 只为 DSv4.1、M3.1、GLM、Qwen 定了闭环标准，**没有为 Kimi-K3.1 定**。按 10% 看，c1、c8 同样全部达标。

### 结果（3 个 seed 的平均 [最小..最大]）

12-14 用交接包里的 `one_real_*.txt` 和 `diag/one_real_ft_c*.txt` 复算过 TTFT、TTFT1、TPOT、吞吐四列，与 STATE.md §4 一致 ✅。命中 pt 和未命中 token 两列照抄 STATE.md §4，没有复算。

| law | c | TTFT P90（aiperf） | **TTFT1 P90** | TTFT1 p50 | TPOT P90 | 吞吐/卡 | 命中 pt | 未命中 token |
|---|---|---|---|---|---|---|---|---|
| K-merge（host 按原样拟合） | 1 | −2.1 | −2.1 | +9.5 | +2.9 | −0.0 | 0.0 | +0.1 |
| K-merge | 8 | +12.6 [+11.4..+13.8] | +14.4 | +20.2 | +12.0 | −4.7 | −0.6 | +10.9 |
| **K-mergeWL（最终）** | 1 | −3.7 | **−3.7** | −2.3 | +0.4 | +0.4 | 0.0 | +0.1 |
| **K-mergeWL（最终）** | 8 | +0.4 [−11.3..+6.4] | **+2.1 [−9.8..+8.2]** | −6.0 [−7.7..−3.9] | +4.8 [+3.0..+7.4] | +0.6 | −0.2 | +3.5 |
| K-mergeWLST（未采用） | 8 | +0.6 [−3.6..+6.4] | 未算 | — | **+6.3** [+5.4..+7.5] | −0.2 | −0.2 | +4.3 |
| K-mergeWL（c32，真跑作废，仅参考） | 32 | −38.7 | −24.5 | −36.3 | +33.9 | −13.6 | +0.6 | −1.3 |

说明：
- **K-merge 行**：s1、s2 用的是 K-all 的仿真（两者定价相同）。
- **c8 TTFT P90 的 seed 离散**：根因是机制 C，即 KV 池满时前缀 checkpoint 的驱逐顺序发散。没有 law 能修。所有 c8 的尾部误差都落在真跑自身的 95% 区间内（p90 TTFT −25 … +83%）。
- **c32 的配对比较**（343 个双方都跑了的请求）：TTFT p50 −8.5%，TPOT P90 +28.9%。大部分差距来自闭环漂移。decode 在 rung 32/48、总上下文 4–6M 时偏便宜 5–7%，超出了校准的 decode 覆盖（最多 3.2–3.35M）。
- **#823 和其它来源的冲突**：
  - #823 没有 Kimi-K3.1 的表，只在「其它模型」一行写「c1、c8 已评分（#768）」；
  - #768 正文停在 11-25，写的是 K-merge 的数字（c8 TTFT P90 +11…+14%，吞吐 −4.7%）；
  - 以较新的 STATE.md（11-27）、#835 第 9 节和 #825（12-01）为准。
- **看板**：交接包 `kimi/dash/kimi_cellA.html`，含 K-mergeWL、K-merge、K-mergeW 的 c1、c8，由 `tools/dashboards/dash_k31.sh` 生成，Prometheus 采集目录是 `a_c{1,8}/real1-prom`。公开 hub 上是否有 Kimi-K3.1 的页面 ⚠ 未核实。

## 9. 数据与工具位置

> 「本地」指 VM `pit2-vm-amd-xl-02` 的 `$AS`。「主线」指 jgong5/ATOM `feature/atomcompass_new`（tip `18c659185b`）。`$K31` = g08 `/var/tmp/perzhang_compass/p752/kimi`。

| 项 | 路径 / 分支 | 核对 |
|---|---|---|
| 交接包（权威副本） | wuhuikx/LLM-Booster `main` `53cf11967f5b`，`compass/handover/kimi/`（先读 `STATE.md`） | ✅ `gh api` 查到该提交；以下文件的 blob 与本地副本相同：STATE.md、K-mergeWL 的 law.json 和 host params、design.json、FROZEN.md、fit_k31v2.sh |
| 交接包本地副本 | `$AS/handover/`（kimi/ 605 个文件） | ✅ ls |
| 读数 `1a95e12ae6bc` | g08 `$K31/store_g34`；g34 `/var/tmp/perzhang_compass/p752/kimi/store_v2`（451 MB，含 JIT 库，读数目录 root-only）；交接包 `laws/K-mergeWL/store/memory_readings/` | ✅ ls（g34 的 du 被权限挡住一个目录） |
| step A 原件（读数 e00003ea7bce、冒烟） | g27 `/var/tmp/perzhang_compass/p752/kimi/` | ✅ ls |
| cal 记录原件 / 作废的 cal.jit1 / cal_warm | g34 `/var/tmp/perzhang_compass/p752/kimi/{cal,cal.jit1,cal_warm}` | ✅ ls |
| cal 拟合用副本 | g08 `$K31/g34/cal`（34 MB；`real/steps` 加 9 个 `client_run.json`） | ✅ ls、du |
| 目标真跑 c1、c8（有效）；c32（作废） | g08 `$K31/g34/a_c{1,8}/real1{,-prom}`、`a_c32`；原件在 g34 `p752/kimi/a_c{1,8,32}` | ✅ ls、du |
| law：K-all、K-merge、K-merge9、K-mergeW、**K-mergeWL**、K-mergeWLST | g08 `$K31/laws/`；交接包 `data/g08_p752_kimi/laws/` | ✅ K-mergeWL 的 sha256 两处一致；各候选的 md5、host params 对比过 |
| LOSO 与门槛分析 | g08 `$K31/laws/analysis/`；交接包同名目录 | ✅ ls |
| 树快照 | g08 `/var/tmp/perzhang_compass/tree/{6bcfc3cc8,190af31bb,7572b2c37,59fdfa7e0,541d14029,7b52282f1,2d82db459,cf604ae09}/ATOM`；tar 在 `$K31/snap/compass-{541d14029,600439e21,6dcd4c42f,2d82db459}.tar` | ✅ ls；59fdfa7e0 的 `.compass-commit` 已 cat |
| 录制树 `6bcfc3cc8` | 主线历史（752/dev） | ✅ cat-file、merge-base |
| 拟合树 `59fdfa7e0`、`e9edaa6bb`、`7a9ef5e44` | jgong5 `wip/752-kimi31-fit`（12-14 推送；后两个也在 `pit2/752-kimi2-pre-rebase` 上），g08 有快照 | ✅ `git branch -r --contains`（12-14） |
| 拟合树 `7572b2c37`、`cf604ae09` | **只在本地**，g08 有快照 | ✅ `git branch -r --contains` 为空（12-14） |
| `pit2/752-kimi` 844d9b9cf | 11-24 的早期版本（DCP key、KDA 列、meta 构建、DP dummy），只作历史 | ✅ ls-remote |
| `pit2/752-k31-kmerge` 190af31bb | K-merge 的拟合树 | ✅ ls-remote |
| `pit2/752-kimi2` 600439e21；`pit2/752-kimi2-pre-rebase` 541d14029 | 已推送、与 59fdfa7e0 等价的拟合树 | ✅ ls-remote |
| `pit2/752-kimi3` dddd2c4c5 | TTFT1 评分 | ✅ ls-remote |
| `pit2/752-kimi4` 2d82db459 | SMALL_CHUNK、PACED_TAIL（WLST 的仿真树） | ✅ ls-remote |
| 主线上的 Kimi 代码 | KDA 列、DCP key 等 #4014 内容（932e0fda2、dbfea6653、0851ff9ff、e75db7d0b、ecf5b7569、731376dea、ba8181335，经 #4292 / 09121af34）；LAUNCH_WAIT d15fd1678；LONG_CONTEXT adbf1951e；KDA_DROP 37e8395a02 与 FIRST_TOKEN 622eaabb4d（经 #4579）| ✅ merge-base |
| 不在主线的 Kimi 代码 | SMALL_CHUNK 2385a989b、PACED_TAIL 2d82db459 | ✅ `git grep` 主线为 0 |
| 设计配置 `cellA_k31.json` | 主线 / 6bcfc3cc8，sha256 `0cb8dd36…` | ✅ sha256 |
| 冻结设计、规划 law、warm 设计 | 交接包 `kimi/data/calib_design/`；原件在本地 `$AS/752/kimi/stepB/dry/` | ✅ sha256 与 FROZEN.md 一致 |
| `stepB/snap/cal.tar` | FROZEN.md 提到 | ⚠ 已不存在（目录为空） |
| 通用工具：`compass`、`client.sh`、`one_real.py`、`cal_v1.sh`、`dry_v1.sh`、`gen_v1.py`、`plan_v1.py`、`check_v1.py`、`snapshot.sh` | ATOM 树 `scripts/compass/`（主线和 6bcfc3cc8 都有） | ✅ cat-file |
| Kimi 专用脚本：`env_k31.sh`、`fit_k31v2.sh`、`sim_one_k31w.sh`、`sim_q_k31w.sh`、`k31_cal_gpu.sh`、`k31_tgt_gpu_v2.sh`、`analyse.sh`、`g_k31.py`、`loso_k31.py`、`grade_md.py` | **不在 ATOM 里**。本地 `$AS/752/kimi/`；交接包 `kimi/scripts/`。里面的路径都是 pit2 和 perzhang 的私有路径 | ✅ ls |
| `check_record_k31.py`、`stallscan3.py`、`RULE_device_idle.txt`、`digest.py` | 交接包 `tools/validity_stall/{kimi/,}`、`tools/gpool_lease/deps/digest.py` | ✅ ls |
| 镜像 | g08 `rocm/atom-dev:nightly_202611151511` = `ad256a94209d` | ✅ docker images（其它节点 ⚠ 未查） |
| CPU 容器 `perzhang_752_cpu` | g08，Exited，挂载已重建 | ⚠ 不要复用 |
| 权重 | `/share_nfs/models/moonshotai/Kimi-K3.1-Pro` | ✅ ls、config.json sha256 |
| traces、venv | g08 `/var/tmp/perzhang_compass/inputs/cc/traces.jsonl`、`venv-sim`、`venv-client` | ✅ sha256、ls |
| 看板 | 交接包 `kimi/dash/kimi_cellA.html` | ✅ ls；公开页面 ⚠ 未核实 |
| 其它集群的副本 | — | ⚠ 从 pit2 无法核实 |
| Cell B 数据 | 不存在 | ✅ g08、g34、g27、交接包、分支都查过 |

## 10. 已知局限与未闭环

1. **只评了两档**：c1、c8 有效；c32 真跑作废；c64–c512 从未录。
   - Kimi 在约 3.8 请求/分钟就饱和，默认预热下补齐要约 45 h 整机。W=1 方案未执行，而且会让 c ≥ 32 的格子与 c1、c8 不是同一批请求。
2. **c1、c8 没按 11-27 的停顿规则重扫**（`stallscan3.py --device-idle 0.5`）。重新用这两档评分之前要先扫。
3. **校准覆盖不足**：decode 校准的总上下文最多 3.2–3.35M，c32 以上会到 4–6M，step law 在 rung 32/48 偏便宜 5–7%。录 c64 以上之前要补一段大上下文 decode 校准，这段**没有设计**。
4. **未修的机制**：
   - 机制 C：满池下 checkpoint 驱逐发散，造成 c8 的 seed 离散，没有 law 能修。STATUS_1126 §4 提议离线回放 block manager 来分辨是时序混沌还是记账 bug，没做。
   - 机制 D：c8 TTFT1 p50 −6.0%，各部分来源：
     - launch law 的形状：约 7–10 ms/chunk，WLST 能处理，但 WLST 会让 TPOT P90 超线；
     - host 节奏下的 device 尾巴：约 6 ms，同样由 WLST 处理；
     - 目标主机比校准主机慢 2–4%：只有与目标同节点、同一次会话录的校准能消除。
   - decode step law 在 c8 偏便宜 0.6–1.3%。
5. **K-mergeWL 的采用没有 owner 的单独裁定**（见第 7 节第 5 条）；WLST 未裁定。
6. **主线不能直接用**：主线 atom digest ≠ `7d7bd41e`，law key 又多了 law 自身的 digest，所以 K3.1 的读数和 law 在主线上会被拒绝。Kimi-K3 的同类问题见 #4581（12-10 裁定重录），K3.1 没有裁定。要在主线上做 K3.1，等于从内存读数开始全部重录。
7. **代码分布**：K-mergeWL 的三个拟合开关现在都在主线。但复现 11-26 的结果仍需要 `7d7bd41e` 的树（59fdfa7e0 快照，或 541d14029 / 600439e21）。WLST 的开关只在 `pit2/752-kimi4`。Kimi 专用驱动和检查脚本只在本地和交接包里。
8. **Cell B 不存在**：被 ROCm/ATOM#3629 挡住（PP prefill 带稀疏 MLA indexer 时，index 区域发不到 DCP decode）。compass 主线同样拒绝。#768、#592 H1.6 要求的「PD 分离」从未开始。
9. **换集群（STATE.md §6.8、#835 第 9 节）**：读数和 host law 的 key 里有软件栈、atom digest 和 CPU 型号（EPYC 9575F）。其它集群必须重录读数、校准和目标真跑，我们的 law 只能作为方法和预期精度的参考。对方做到哪一步 ⚠ 不可知。
10. **GPU 暂停与归档**：
    - owner 11-25 起要求 Kimi 暂停 GPU 工作（DSv4.1 优先）；
    - 11-26 起只有 DSv4.1 和 M3.1 可以排 GPU；
    - 12-01 起 Kimi 线改做 Kimi-K3（#791 A8、#592 H1.6 12-07 关闭）。
    - 在 pit2 上重录 K3.1 需要 owner 重新放行。
11. **不要混用 Kimi-K3 的数据**：g08 `/var/tmp/perzhang_rl791/kimi`、`/var/tmp/perzhang_cpar/kimi`、jgong5 `pit2/kimi-k3`、#4550 / #4579 / #4581、roofline 的 #4753 / #4720 / #4721，都是 Kimi-K3 的，或者是 step roofline 后端的。K-mergeWL 不能用于 Kimi-K3（#835 第 9 节）。

**三个开着的 roofline PR，与本 recipe（step linear 校准）无关：**
- **#4753**（base `task-4710`）：step roofline 按 TP rank 的行份额给 Kimi-K3 的行切分 MoE 尾部定价。只动 `step_roofline.py` 和 `run/modules.py`，不影响 step law 的校准、拟合和仿真。
- **#4720**（base 主线）：step roofline 给 Kimi-K3 MoE 层在 o_proj 和共享专家之后的 all-reduce 定价。只动 `run/modules.py`，不影响。
- **#4721**（base 主线）：step roofline 给 Kimi-K3.1 的 DSA 层定价，包括 DCP 组上的情形。这是唯一一个点名 K3.1 的 PR，但只作用于 roofline 后端，不影响。

## 附：来源

- **交接包**：LLM-Booster `53cf119` `compass/handover/`，本地副本 `$AS/handover/`。
  - `kimi/STATE.md`、`MANIFEST.md`；
  - `kimi/docs/{STATUS_1126,FROZEN,RUNBOOK,STEP_A,GPU_PLAN_1126}.md`；
  - `kimi/scripts/{env_k31.sh,fit/*,stepB/*}`；
  - `kimi/data/g08_p752_kimi/{laws,g34,diag}`；
  - `tools/validity_stall/README.md`。
- **LLM-Booster issues**：
  - #835 正文（更新到 12-02，第 2、4、5、9、11 节）；
  - #768 正文和 3 条评论（11-24、11-27、12-07）；
  - #764（已并入 #768）；
  - #825 正文（12-01，即 `src_i825_body.md` 的 Kimi-K3.1 一节）；
  - #823 正文（12-09，「其它模型」一行）；
  - #824 正文的「### Kimi」一节；
  - #791 正文（A8、决定 7、8、14、22）；
  - #592 H1.6、H1.8；
  - #778 收口评论 7574276907（12-10）。
- **jgong5/ATOM**：
  - #4012（open，伞）；
  - #4014（closed，经 #4292 交付）；
  - #4550（closed）、#4579（merged，12-09）；
  - #4581（open，12-10 对 Kimi-K3 裁定 (c)）；
  - PR #4753、#4720、#4721（open，step roofline）；
  - 提交 `37e8395a02`、`622eaabb4d`、`d15fd1678`、`adbf1951e`、`5191ef76a3`、`9d608d17f`、`9f953e1b5`；
  - 文件 `scripts/compass/calib/cellA_k31.json`、`recipes/Kimi-K3.1.md`、`recipes/Kimi-K3.md`、`atom/compass/runner/overrides.py`、`atom/compass/backends/step_linear_fit.py`；
  - `git ls-remote jgong5`（pit2/752-kimi*、752/dev、wip/752-*）。
- **ROCm/ATOM**：#3629（open，K3.1 的 PP prefill → DCP decode index 传输）。
- **节点上的只读核对**：
  - g08：`$K31` 各目录、law 的 sha256、run.json 的 source、镜像、容器挂载、权重 config.json、traces；
  - g34、g27：`/var/tmp/perzhang_compass/p752/kimi`。
- **记忆笔记**（只作背景，都已对照原始数据核对）：`kimi-handover-835.md`、`issue-752-pit2-replatform.md`、`ep-routing-4195.md`。
  - `ep-routing-4195.md` 讲的是 EP 下的均匀路由。Kimi-K3.1 Cell A 不开 EP（`ATOM_DISABLE_MORI_EP=1`），与本 recipe 无直接关系。
