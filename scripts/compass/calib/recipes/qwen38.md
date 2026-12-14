# Qwen3.8-Flash-Next · Compass 校准复现 recipe（2026-12-14）

> 路径约定：`$AS` 指作者在 pit2 共享 `/home` 下的 `agent_scratch` 目录（组外读不到），`/var/tmp/...` 默认在 g08 上。详见 [README.md](README.md)。

> 读者：pit2 上有 gpool 权限、熟悉 ATOM / Compass、但没做过这条线的 MLSE 同事。
> 文中 `$Q` = pit2-p03-g08 上的 `/var/tmp/perzhang_compass/q38`（本线全部记录、store、law 的根目录），
> `$K` = `$AS/qwen38`（本线脚本工具包）。
> 通用流程不在这里重复，见 jgong5/ATOM `feature/atomcompass_new`（tip `18c659185b`）上的
> `scripts/compass/calib/README.md`、`.claude/skills/compass-calibration/SKILL.md`、`atom/compass/design/07_calibration_toolchain.md`。
> 本文只写这条线特有的参数、命令、数据位置和偏离。

## 0. 速览

| 项 | 内容 |
|---|---|
| 模型 | Qwen3.8-Flash-Next（ATOM 里的类是 `atom/models/qwen4_exp.py` 的 Qwen4Exp + `qwen4_exp_mtp.py`），FP8 block-wise 权重 |
| Cell A 最终 law | **`q38a1r_sldsrpt`**（a1 = 补充校准 1；r = 重录段；sl = 短发射列；ds = decode 共享上下文；r = 按行数；pt = propose 按 token） |
| Cell A 配置 | TP1，MTP 2（接受长度强制 1.88），fp8 KV + bf16 index key，block 64，prefix caching 开，**max-num-seqs 256**（用户 11-25 覆盖 recipe 默认 512） |
| step / host law token（原 store） | step `4a28b3f1de5b`，host `186996e32206`，store `$Q/diag_prop/store_q38a1r_sldsrpt`（atom 摘要 `7d7bd41e`） |
| 代码 | 7 个 Qwen 提交（a6a33bf02..b3f2bedf7）经 jgong5/ATOM#4357 合入主线，合并提交 **`0e09baf95`**（2026-12-03，#4362 = `f649951af` 一并合入）。主线 law 目录 `scripts/compass/laws/` **没有**这条 law（见 §9） |
| 精度 | 7 个并发 c1–c512 全部在 owner 11-29 定的 10% 以内；c1–c256 在 5% 以内；c512 TPOT P90 −8.8%。#823 只有一行汇总（「其它模型」），完整表在本文 §8、[Cell A 看板](https://wuhuikx.github.io/LLM-Booster/compass/qwen38_cellA_dashboard.html) |
| Cell B 1P1D | **只有仿真，没有真跑，也没有任何 Cell B 校准**。ATOM 拒绝 Qwen3.8 的 P/D 传输；仿真用 Cell A 的 law 两侧共用，开关代码不在主线（§8.5） |

### 三种复现，按顺序

1. **重拟合（只用 CPU）**：从现有 3 份 CAL 记录重建 `q38a1r_sldsrpt`。命令见 §6，预期输出哈希见 §6.3。
2. **重录（GPU）**：G0（内存读数、接受长度、冒烟）→ CAL 13 段 → 补充段 D-long64/128/256。见 §3–§5。**今天重录必须 0 次现场编译**（用户 12-04 规则，原 CAL 当时接受了 3 次，见 §5.4）。
3. **验证（只用 CPU）**：用 law 仿真 7 个并发点，和现有有效真跑对比、评分。见 §8。

---

## 1. 环境

| 项 | 值 | 说明 |
|---|---|---|
| 镜像 | `rocm/atom-dev:nightly_202611151511` = `rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c` | 录制、拟合、仿真都在这个镜像上；栈 rocm 7.2.4 / aiter **95d211284** / rccl 2.27.7 / torch 2.10.0+rocm7.2.4.git3d3aa833 / triton 3.8.0 / flydsl 0.5.0（取自 store 的 jit 目录名）。g08 上已有该镜像 |
| 录制树 | jgong5 `pit2/752-qwen38` @ `4f3146103` = `752/dev` `d3a258305` + 3 个 compass 提交（42b73833、558b82cd、4f314610） | **不在主线**，但 d3a258305 在主线，3 个提交在主线上的等价版本是 9304d295、c904a235、e5569b20（patch-id 相同）。atom 摘要 `7d7bd41e399d309f…`（3 个提交只改 compass，不动摘要）。g08 快照：`/var/tmp/perzhang_compass/tree/4f3146103/ATOM` |
| step law 拟合树 | `b3f2bedf7`（jgong5 `wip/752-qwen38-cellA`，已在主线） | g08 快照 `/var/tmp/perzhang_compass/tree/b3f2bedf/ATOM` |
| host law 拟合树 | `b7ff792a`（只在 g08 worktree `/var/tmp/perzhang_compass/wt/752-qwen38`） | 与主线上的 `098a2698` patch-id 相同、`git diff` 为空，即同一棵树。g08 快照 `/var/tmp/perzhang_compass/tree/b7ff792a/ATOM` |
| 仿真树 | `b3f2bedf7`（评分用的全部仿真） | 同上 |
| 主线 | `feature/atomcompass_new`，Qwen 代码在 `0e09baf95` 合入；本文核对时 tip `18c659185b` | #4357 在合并前的 head（`a1782dcbf`）上，c8、c128 seed 0 与评分仿真**逐步一致**（law 重键到 atom 摘要 `ced8cfb678b0`，镜像 nightly_202611240650 / aiter 82b6b4f19，tokens 变成 step `4abab20ea21c`、host `ad090955b968`）。那个重键后的 store（g08 `/var/tmp/perzhang_land/nr4353`）已在 12-04 清理中删除 |
| 权重 | `/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8`（185.5 GB，NFS，只读挂载） | BF16、MXFP4 版本也在 NFS 上，本线没用 |
| 负载语料 | g08 `/var/tmp/perzhang_compass/inputs/cc256k/traces.jsonl`：`semianalysisai/cc-traces-weka-062126-256k` @ `8fecd2fc56694469f758f0afbbb6335ad3043740`，sha256 `e39cd2ff3eba21d4…`，393 条 trace / 68.3k 请求 | **偏离**：其它模型的 Cell A 用 /cc 全长语料；本模型 max_position_embeddings = 262,144，全长语料 49% 的主回合超长，所以用 256k 截断版。跨模型不可直接比 |
| 客户端 Python | g08 `/var/tmp/perzhang_compass/venv-client/bin/python`（真跑）、`venv-sim/bin/python`（仿真） | 录制节点上要有同路径副本 |
| Prometheus | `ATOMESH_PROMETHEUS_BIN=/var/tmp/perzhang_compass/inputs/prom/prometheus`（3.5.0） | 每次真跑都套 CI 的 `collect_metrics.py`（用户规则：真跑 / 仿真都能出 Prometheus 对比图） |
| 录制节点 | G0：g52 GPU 4；CAL：g40 GPU 4（第一次在 g48 GPU 0，因 JIT 失败作废）；cal.add1：g24 GPU 4；cal.add1r：g48 GPU 0；目标真跑分布在 g24/g27/g40/g48/g52/g53 | 均为 MI355X gfx950，host CPU AMD EPYC 9575F（host law 按 host CPU 键控） |
| CPU 节点 | 拟合、仿真当时在 g08 的 `perzhang_752_cpu` 容器（镜像同上，现已停止） | 今天按 gpool 规则：重 CPU 的仿真只能放在 `gpool status` 的 `node groups` 行列出的 functional-test 节点上，每次现查，不能凭记忆 |
| gpool 租约 | 每个块 `-g 1`（只用 1 卡），不加 `--functional`（录制属于性能测量） | 见 §5.1 关于整机独占的说明 |

GPU 选择：按 gpool 规则用 UUID：`-e ROCR_VISIBLE_DEVICES=GPU-<hex>`，hex 取自 `rocm-smi --showuniqueid`，**补零到 16 位**（rocm-smi 会去掉前导 0，11-27 在 g40 GPU 5 上踩过：应为 `GPU-03f2f9f506b32b6c`）。不要用 `HIP_VISIBLE_DEVICES=<gpool 编号>`。工具包里的 `$K/lease_env.sh GPUS` 打印 `G=`（rocm-smi 序号，给 `compass --gpu`）和 `U=`（UUID 列表）。

---

## 2. 部署

### 2.1 Cell A 服务参数（录制与仿真逐字相同）

```bash
--model /share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8 --trust-remote-code -tp 1 \
--kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64 \
--enable_prefix_caching \
--max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384 \
--gpu-memory-utilization 0.9 \
--method mtp --num-speculative-tokens 2 \
--spec-decode-acceptance-length 1.88
```
（取自 `$Q/cal/real/run.json` 的 argv；`cal.add1`、`cal.add1r` 与目标真跑相同。）

环境变量（进入 law 键的是性能环境，录制和仿真必须一致）：
```bash
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1        # 键控；Mono 对 FP8/MTP2 会自己关闭（server.log: "Qwen mono off: not MTP3"）
unset OMP_NUM_THREADS PYTORCH_HIP_ALLOC_CONF ATOM_QSA_DRAFT_KV_BF16
export PYTHONUNBUFFERED=1
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
```
这些定义都在 `$K/env_q38.sh`（`Q38_ARGS` / `Q38_ARGS_UNFORCED`）。

| 参数 | 值 | 来源 |
|---|---|---|
| `-tp 1`，不开 EP | TP1 | 用户 11-25「Cell A 按 recipe 的 TP1」；recipe：纯 TP2 未验证（MoE 640 宽在 gfx950 上 warmup 会失败） |
| `--kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64` | | `recipes/Qwen3.8-Flash-Next.md`「FP8 KV cache」节推荐组合（prefill index 打分走 FlyDSL） |
| `--method mtp --num-speculative-tokens 2` | MTP 2 | recipe「Native MTP」节的例子；#3731 的 AgentX 节与 Mono 用 3，那是另一套部署（MXFP4 + Mono + LMCache），本线没用 |
| `--spec-decode-acceptance-length 1.88` | 1.88 | G0 的不强制 probe 实测均值（§3），写在 `$Q/acceptance_length` |
| `--enable_prefix_caching` | 开 | 本线决定（其它 Cell A 线都开）；**偏离** recipe 的 MTP 例子（它传 `--no-enable_prefix_caching`） |
| `--max-num-seqs 256` | 256 | **用户 11-25 覆盖** recipe 默认 512：每个运行中的请求占一个 GDN+PLE 状态槽（TP1 下 131,424,288 B），256 槽占 31.33 GB，比 512 槽多出约一倍 KV |
| `--max-model-len 262144` | | 检查点的 max_position_embeddings |
| `--max-num-batched-tokens 16384` | | 本线默认（env_q38.sh） |
| `--gpu-memory-utilization 0.9` | | 本线默认（env_q38.sh）；recipe AgentX 节用 0.95，本线没跟 |
| ladder | [1..8, 16, 32, 48, 64, 128, 256] | ATOM 按 max-num-seqs 256 自己定，进入 law 键 |

ATOM 自己决定、不传的：chunked prefill、full-decode CUDA graph、MTP 下的 ReplaySSM、每 8192 token 的 GDN 状态 checkpoint、PLE n-gram 表（FP8，约 51 GB）**锁页放在 host 内存**经 UVA 读取。

### 2.2 容器

录制容器（RUNBOOK 的原样形式，`U` 来自 lease_env.sh）：
```bash
docker run -d --name <你的容器名> --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --network host --ipc host --shm-size 64g -e ROCR_VISIBLE_DEVICES=$U \
  -v /var/tmp/perzhang_compass:/var/tmp/perzhang_compass \
  -v /share_nfs/models:/share_nfs/models:ro \
  rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c sleep infinity
```
- `--ulimit memlock=-1` 必须有：PLE 表要锁页。
- 节点最大的 NUMA 节点要有 ≥ 60 GiB 空闲内存（q38_gpu.sh 的 precheck 会拒绝不满足的节点）。
- g48 锁页曾慢到约 18 分钟（g52 约 2 分钟），启动时间按节点差异预留。

### 2.3 Cell B（只有仿真）

单机 1P1D，P、D 各一个 TP1 实例，ATOM 参数与 §2.1 **逐字相同**（P 不开 `--enforce-eager`，否则 law 键变了，而没有 eager 记录拟合过的 law）。不开 Mooncake Store（ATOM 同样拒绝）。详见 §8.5。

---

## 3. 内存读数与冒烟

**做过一次：2026-11-25，g52 GPU 4，lease Ld88844，13:28–14:08Z，约 40 GPU 分钟，EXIT OK。** 当时只用 1 卡租约。

步骤（容器内 `bash $K/q38_gpu.sh precheck memory probe smoke`，展开后的核心命令）：

```bash
T=/var/tmp/perzhang_compass/tree/4f3146103/ATOM; Q=/var/tmp/perzhang_compass/q38; S="--store $Q/store"
# 1. 内存读数（不带接受长度参数，读数的键不含它）
$T/scripts/compass/compass measure memory --gpu $G --out $Q/memory $S -- "${Q38_ARGS_UNFORCED[@]}"
# 2. 不强制接受长度的 probe：c=16，900 s，预热每 lane 10 次；先发一条贪心请求看回复是否通顺
$T/scripts/compass/compass record --gpu $G --out $Q/probe_unforced $S -- "${Q38_ARGS_UNFORCED[@]}" &
(cd $T/.github/scripts/atomesh/observability && python3 collect_metrics.py --output $Q/probe_unforced-prom \
   --model $MODEL --standalone <server.json 的 host:port> -- env HARNESS_PYTHON=$REAL_PY \
   $T/scripts/compass/client.sh $Q/probe_unforced --agentx --concurrency 16 --duration 900 --stop)
#    接受长度 = 1 + Σ(接受数×次数)/Σ次数，取自 steps/dp*.acceptance.json；低于 1.3 拒绝
# 3. 强制 1.88 的冒烟：c=8，300 s（允许 JIT），记下 KV 块数
$T/scripts/compass/compass record --gpu $G --out $Q/smoke_c8 $S -- "${Q38_ARGS[@]}" &   # + client.sh ... --concurrency 8 --duration 300 --stop
```

结果（`$Q/memory.ok`、`$Q/acceptance_length`、`$Q/blocks`，RUNBOOK「G0 result」）：
- 内存读数发布为 **`ac658237ee63`**（与 CPU 侧预算的 token 相同）：driver/collective 预留 1.73 GB，常驻前向缓冲 3.14 GB，激活 4.65 GB，cudagraph 池 0.81 GB。
- probe：回复通顺；平均接受长度 **1.88**（草稿接受率 43.8%）；30 次 JIT 编译（G0 允许）。
- 冒烟：均值 1.879；**KV 池 79,078 块 × 64 = 5.06M token**；n-gram 表锁页在 host 47.7 GiB（没有退回 HBM）；ReplaySSM verify 窗口 3；`Qwen mono off: not MTP3`；状态 256 × 131,424,288 B = 31.33 GB。
- 强制与不强制的 KV 池差 0.15%（79,078 对 79,199，仿真按读数得 79,199）：coordinator 11-25 接受（option a）。此后**每份强制的真跑都按 79,078 检查**（`check_record.py --blocks 79078`）。11-28 有一份 c1 真跑得到 79,675 块，检查不过，整块重录。

今天重做 G0 时：先看 server.log 里应有 `n-gram table page-locked on the host`（不是 `falling back to HBM`）、`sub-pool state: entries=256`、`ReplaySSM enabled`、`Qwen mono off`、`[MTP Stats]`，再在 CPU 上做 memcheck（模拟启动的权重要逐字节一致：TP1 125,521.4 MiB，KV 池等于冒烟的值）。

---

## 4. 校准设计

### 4.1 主设计（13 段）

- 配置：`$K/cellA_q38.json`（sha256 前缀 `591faf2673182cf6`，按 GLM 的 `cellA_glm.json` 改写，部署块用 `deploy.from_record` 从 G0 的冒烟记录读：kv_tokens 5,060,992，rungs 1..256，max_num_seqs 256，drafts 2 @ 1.88，moe_routing 512/10，prefix_unit 64，kda_state true）。
- 生成与预演（主线工具，树 4f3146103）：
  ```bash
  PYTHONPATH=$T python3 -P $T/scripts/compass/gen_v1.py $K/cellA_q38.json $OUT/design
  PYTHONPATH=$T python3 -P $T/scripts/compass/plan_v1.py $OUT/design --law <law>/law.json --host <law>/host_laws.json
  ```
  （`$K/design_run.sh CONFIG OUT LAW_DIR` 包装这两步。）预演 law 是 `$Q/laws/tmp_smoke_r`：用 G0 冒烟拟合，冒烟只到 rung 1–3，其余 rung 由 GLM 的 rehearsal_law.py 补出。
- 段（`$Q/cal_design.txt`，sha256 前缀 `0733cf0a75aadff5`；每段一个 lane）：
  `D-v1 256`、`D-hi 256`、`D-v2 128`、`D-v3 64`、`D-v3hi 256`、`D-v3hi2 256`、`D-v3low 64`、`D-v2deep 2`、`P-backlog 13`、`P-trickle 4`、`P-fan 64`、`P-sync 24`、`P-rows-a 64×600 traces`（数字是并发；seed 200–320）。
- 预测：**35.2 GPU 分钟**（含 600 s 启动）。prefill 基础向量和 GDN 状态变体通过（G 0.39% / 0.52%，VIF ≤ 4.4）；decode rung 1–128 通过；**rung 256 G 6.07% > 1%，不过**（TP1 下 5.06M KV 只允许短上下文的 >128 行同时 decode）。
- **冻结**：2026-11-25，`$Q/cal_design.FROZEN`（design `$Q/design8/design`），rung 256 记为 #739 的 G 未过，coordinator option a 接受，留给 c256/c512 评分判断。
- 录完后发现：设计里的 GDN 状态变体 `[kda_saves, kda_forks, kda_moves, kda_pad_blocks]` 在记录上不过，因为 Qwen3.8 的 prefix 恢复是从 checkpoint 槽 **fork**，`kda_moves` 结构上恒为 0。改用 `[kda_forks, kda_pad_blocks]`（`$K/cellA_q38_v2cols.json`，同一批 trace，`$Q/design9`）后通过：G 0.70%，VIF ≤ 7.1。

### 4.2 补充校准 1（D-long64 / 128 / 256）

- 目的：c128/c256 的 decode 在 rung 128 上按上下文斜率外推（真跑 c128 rung-128 步 +20.7%）；补长上下文多行 decode，让各 rung 的上下文斜率由至少两段数据支撑。
- 配置 `$K/caladd/cellA_q38_add1.json`；生成器 **`$AS/752/caladd/gen_add1.py`（本地工具，不在主线）** + 主线 `plan_v1.py`，包装脚本 `$K/caladd/gen_q38.sh`。
- 段：D-long64 56 行 × 79,872 token；D-long128 96 × 46,080；D-long256 192 × 23,040（每条 prompt 唯一，输出 400–2,400 token，ignore_eos）；KV 峰值 ≤ 89.3%，无抢占。
- 冻结：2026-11-28，`$Q/cal_add1_design.FROZEN.txt`（设计目录 sha `6af7c7669c414461`，txt `553a5222ab45c099`），预测约 20–25 GPU 分钟。
- 重录设计（D-long64 + D-long256，trace 逐字节相同）：`$Q/cal_add1r_design.FROZEN.txt`（`c44784037823332f` / `c8dcb92459c47052`），由 `$K/caladd/gen_q38r.sh` 从冻结设计裁出。

---

## 5. 校准录制

### 5.1 租约与隔离

- 每块一个 1 卡租约：`gpool acquire -g 1 -p "<模型> compass CAL: <块>"`，不加 `--functional`；首个租约不加 `--node`，让 gpool 选已拆分的节点。
- **来源不一致（记录在案）**：#825「通用流程」第 3 条写的是校准用整机独占租约（`-g 8`）。Qwen 的 CAL 实际用 1 卡租约；coordinator 11-28 把「节点上没有他人 GPU 进程」解释为「我们租到的那张卡上没有」。现在的 gpool 规则下，租 8 卡只用 1 卡，闲置的卡 30 分钟后会被收回；整机独占（`gpool admin exclude/reserve`）只有在负责人要求并已在 "MLSE Performance Optimization Team" 群里公告后才能做。建议：仍用 1 卡租约，但录制全程记录邻居负载（见 §5.4 的污染规则）。
- 录制前：`rocm-smi --showpids --showpidgpus` 确认租到的卡上没有进程；节点上没有自己的 CPU 仿真在跑。

### 5.2 主 CAL 录制命令

容器内 `bash $K/q38_gpu.sh cal $Q/cal_design.txt`（本地工具包；主线对应的是 `scripts/compass/cal_v1.sh`）。它做的事：
```bash
compass record --gpu $G --out $Q/cal/real --store $Q/store -- "${Q38_ARGS[@]}" &      # 强制 1.88
# 按 cal_design.txt 逐段：同一段的 lane 同时起，每个 lane 一个 client.sh
TRACES=<design>/<SEG>.l0.jsonl \
AIPERF_EXTRA_ARGS="--apply-chat-template --trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 --random-seed <SEED> --num-conversations <N>" \
HARNESS_PYTHON=$REAL_PY $T/scripts/compass/client.sh $Q/cal/<SEG>/l0 --traces 0-<N-1> --concurrency <C> --duration 3600
# 段与段之间：等 /metrics 的 atom:requests_running + waiting 归零，再等 15 s
# 结束：SIGTERM 给 compass 命令，等 run.json；然后
python3 $K/tools/check_record.py $Q/cal/real $T --keys $Q/keys/tp1ep0mtp2s256p1.json --al 1.88 --blocks 79078
```
补充段用 `$K/caladd/q38_gpu2.sh caladd`（`CALD=$Q/cal.add1`）和 `q38_gpu2r.sh caladdr`（`CALD=$Q/cal.add1r`），租约包装 `$K/caladd/t_lease2.sh` / `t_lease2r.sh`。

### 5.3 实际录制与 GPU 时间

| 记录 | 节点 / 租约 / 时间 | 用时 | 结果 |
|---|---|---|---|
| CAL 第一次 | g48 GPU 0，Lb628a1，11-25 16:05–16:51Z | 46 min | 作废：6 次现场 JIT（6 个 kernel、36 个变体）；移到 `$Q/cal_try1_jit` |
| **CAL** `$Q/cal` | g40 GPU 4，Lf87f44，11-26 02:25–02:56Z | 31 min | 13/13 段，12,405 行，接受长度 1.879，KV 79,078；**3 次现场 JIT**（`_qsa_paged_mqa_logits_stacked_kernel`、`_qsa_sparse_paged_gqa_kernel`、`launch_radix_topk_one_block`），coordinator 11-26 接受（`COMPASS_ACCEPT_JIT_BUILDS=1`），5 个 392–745 ms 的停顿步留在 prefill 样本里 |
| cal.add1 `$Q/cal.add1` | g24 GPU 4，Lcab42a，11-28 约 01:02–01:33Z | 31 min | 0 JIT；**D-long64 作废**（邻居容器 jiong-cov 占约 62 核，host 标签被抬高 1.3–2.2 倍）；D-long128 有效；D-long256 末尾 12 s 有疑点 |
| cal.add1r `$Q/cal.add1r` | g48 GPU 0，L4634d5，11-28 03:47–04:03Z | 16 min | D-long64、D-long256 重录，0 JIT，0 个 >0.2 s 停顿，邻居安静；`VALIDITY.txt`：CLEAN |

合计：成功路径 G0 40 + CAL 31 + add1 31 + add1r 16 ≈ **118 GPU 分钟（约 2.0 GPU-h，全为 1 卡）**；含作废的第一次约 2.7 GPU-h。

### 5.4 门槛（今天重录按这个做）

1. **0 次现场编译（用户 12-04 规则，新规则优先）**：录前把所有 kernel 预热到一轮新增 0 次编译（aiter JIT、FlyDSL、Triton、cudagraph capture），JIT 库按镜像准备，每段做编译门槛，有编译的段重录、不拟合。原 CAL 的 3 次编译是 11-26 coordinator 接受的，早于这条规则；今天不能再用 `COMPASS_ACCEPT_JIT_BUILDS=1` 放过 CAL 的编译。g08 `$Q/store/jit`（ad256a94 镜像，16,482 个文件，含目标点 JIT sweep 编出的变体）可以作为预热起点，但仍要实测门槛。
2. `check_record`：键（`$Q/keys/tp1ep0mtp2s256p1.json`）、接受长度 1.88、KV 79,078 块。
3. 设备空闲停顿规则（每段、整份记录）：大于阈值且 GPU 确实停下的停顿计数（原工具：`$K/caladd/val/valcal.py`、`stallscan3`，本地）；主线有 `atom/compass/validate/stalls.py`。
4. 邻居 / 污染：录制时每 30 s 采样 NUMA 忙闲和外来 KFD 进程（`$K/neighbours.sh`）；某段被邻居明显抬高（停顿计数或争用窗口）就**整段重录，不拟合**（1c 11-28 规则）。
5. 与冻结设计核对：`PYTHONPATH=$T python3 $T/scripts/compass/check_v1.py <design> <REC> --law LAW --host HOST`（主线）。

---

## 6. 拟合

### 6.1 输入

- 记录：`$Q/cal`（13 段全用）+ `$Q/cal.add1`（**只用 D-long128**）+ `$Q/cal.add1r`（D-long64、D-long256）= 16 段、16 个 lane 导出。三份 `real/steps/dp0.jsonl` 的 sha256 前缀 `0334b8ba0746` / `13829977c10b` / `63f7cdeec793`，与 law 的 `runs` 字段一致（已核对）。
- 基础 store：`$Q/store_cal_b2_mw3` 复制一份，删掉 `step_linear_law`、`host_laws`（保留 memory_readings、platform_readings、probe_record、jit）。
- 段的选择用 compass 自己的机制：只把选中 lane 的 `client_run.json` 交给 `--client-run`，并开 `COMPASS_FIT_GRADED_ONLY=1`。

### 6.2 命令（原树原镜像，逐字节复现路线）

原脚本是 `$K/diag_prop/fit_prop.sh q38a1r_sldsrpt COMPASS_FIT_DECODE_SHARED_CONTEXT=1 COMPASS_FIT_DECODE_ROWS=1 COMPASS_FIT_PROPOSE_TOKENS=1`（本地）。展开后（在镜像 ad256a94 的 CPU 容器里、以能读写输出目录的用户跑）：

```bash
Q=/var/tmp/perzhang_compass/q38; MODEL=/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8
TS=/var/tmp/perzhang_compass/tree/b3f2bedf/ATOM     # step law 拟合树
TH=/var/tmp/perzhang_compass/tree/b7ff792a/ATOM     # host law 拟合树（与主线 098a2698 同树）
O=<你自己的输出根>; L=$O/laws/q38a1r_sldsrpt; SS=$O/store_q38a1r_sldsrpt
mkdir -p $L; cp -a $Q/store_cal_b2_mw3 $SS; rm -rf $SS/step_linear_law $SS/host_laws
RECS=($Q/cal/real $Q/cal.add1/real $Q/cal.add1r/real); CR=()
for e in $Q/cal/*/*/artifacts/client_run.json;   do CR+=(--client-run $Q/cal/real $e); done
CR+=(--client-run $Q/cal.add1/real $Q/cal.add1/D-long128/l0/artifacts/client_run.json)
for e in $Q/cal.add1r/*/*/artifacts/client_run.json; do CR+=(--client-run $Q/cal.add1r/real $e); done
unset OMP_NUM_THREADS; for v in $(env | grep -o '^COMPASS_[A-Z_]*'); do unset $v; done
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /
# step law（含 draft law）
env COMPASS_FIT_GRADED_ONLY=1 COMPASS_PREFILL_LABEL=record COMPASS_ACCEPT_JIT_BUILDS=1 \
    COMPASS_FIT_DECODE_SHARED_CONTEXT=1 COMPASS_FIT_DECODE_ROWS=1 COMPASS_FIT_PROPOSE_TOKENS=1 \
  $TS/scripts/compass/compass fit steps --backend step-linear --form history --model $MODEL \
  "${RECS[@]}" "${CR[@]}" --store $SS --out $L/steps > $L/fit_steps.log 2>&1
# host law
env COMPASS_FIT_GRADED_ONLY=1 COMPASS_PREFILL_LABEL=record COMPASS_ACCEPT_JIT_BUILDS=1 \
    COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1 \
  $TH/scripts/compass/compass fit host "${RECS[@]}" "${CR[@]}" --store $SS --out $L/host > $L/fit_host.log 2>&1
python3 -c "import json;json.dump(json.load(open('$L/steps/step_linear_law.json'))['params'],open('$L/law.json','w'))"
cp $L/host/host_laws.json $L/host_laws.json
```
- `COMPASS_ACCEPT_JIT_BUILDS=1` 在这里是**必需的**：主 CAL 记录里有 3 次现场编译，不加会拒绝。
- 各开关的含义：`COMPASS_FIT_DECODE_SHARED_CONTEXT=1`（e620f73f，decode 各 rung 共用一个上下文斜率）、`COMPASS_FIT_DECODE_ROWS=1`（fde51bc1，rows 在 rung 内变化时每个 rung 拟合自己的 moe_tokens）、`COMPASS_FIT_PROPOSE_TOKENS=1`（b3f2bedf，draft 的 propose 向量加 prefill token 数）、`COMPASS_PREFILL_WAITS_PREVIOUS=1`（a6a33bf02，中段 prefill 的 W_pre、输出 prefill 的 W_inputs 扣掉等前一个 forward 设备结束的时间）、`COMPASS_HOST_SHORT_LAUNCH=1`（098a2698，输出 prefill 的 W_launch 加一列「从 16k 往下数的 token 数」）。全部 opt-in，都在主线。
- 没有 KV 链路 law（Cell A 单实例）；draft law 是 step law 的一部分。

### 6.3 预期输出

| 输出 | 值 |
|---|---|
| `fit_steps.log` 最后的 published 行 | `... as 4a28b3f1de5b`（step_linear_law，model `sha256:c22eb0a053ee…`，source_root `atom_py-7d7bd41e…`，form history） |
| `fit_host.log` | `... as 186996e32206`（host_laws，host_cpu AMD EPYC 9575F） |
| `law.json` sha256 | `dc2e9ed75b45d2813546e62244e10126e7b39d84fede345ab2173e1caf17d7e6` |
| `host_laws.json` sha256 | `308c61e5ec8e54fd61089b85a35b2964e9f393497cb6bed9e90d3c4da1dbf504` |
| 关键系数（核对用） | propose = 1.97 ms + 1.12 µs/token（seqs 0）；decode 共享上下文斜率 3.227e-10 s/token；moe_routing 512/10 |
| 用时 | 两个拟合并行约 37 s（g08，nice 19） |

注意：token（`4a28b3f1de5b` / `186996e32206`）由键决定，不是内容哈希，和更早的 law `cal_b2_jit` 同名；所以每个 law 用自己的 store 目录，核对内容看上面两个 sha256。**本次没有重跑拟合**（只读规则），逐字节一致是预期，未实测。

### 6.4 在主线上用这个 law

主线 `feature/atomcompass_new` 的 atom 摘要早已不是 `7d7bd41e`，原 store 的键会被拒绝。两种做法：

1. **重键，不重拟合（推荐，#4357 的做法）**：主线工具 `scripts/compass/pair/rekey.py`：
   ```bash
   PYTHONPATH=$T python3 $T/scripts/compass/pair/rekey.py \
     $Q/diag_prop/store_q38a1r_sldsrpt <新 store 目录> <主线树的 atom 摘要> "rocm 7.2.4 / aiter <你镜像的 aiter> / rccl 2.27.7" \
     4a28b3f1de5b -- 186996e32206
   # 打印新 token，最后一行 "TOKENS <step> <host>"
   ```
   atom 摘要可用 `PYTHONPATH=$T python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())'` 读（函数在 `atom/compass/run/__init__.py`；输出格式本次未核实）。重键后先做逐步一致性检查：c8 seed 0 跑一遍，与 `$Q/a_c8/a1sldsrpt_s0` 的 step / cost 行逐行比，`one_real.py` 数字到最后一位相同（#4357 在 `a1782dcbf` 上做过并通过；之后主线又合入了 M3.1 K2 等改动，**12-03 之后没有人在新主线上再查过**）。
2. **在主线树上重拟合**：命令同 §6.2，两个拟合都用主线快照（`scripts/compass/snapshot.sh`）。主线的拟合代码在 a6a33bf02 之后还有别的改动（例如 opt-in 的 `COMPASS_FIT_HOST_QUEUE`、`COMPASS_FIT_HOST_LONG_CONTEXT`，不设就不生效），**结果是否与原 law 一致没有验证过**。

---

## 7. 选定

规则：只用 CAL 数据拟合和选 law（门槛 → CAL 留一段 LOSO → 改动最少），目标真跑只做验证。11-28 07:3xZ 1c 纠正过一次：曾因为 `mw3sl` 在目标点上全过而推荐它，这等于按目标选律，作废；此后每一步都先在 CAL 上预先登记规则再算。

| 组成 | 选择 | CAL 侧证据 |
|---|---|---|
| prefill 等前一个 forward | `COMPASS_PREFILL_WAITS_PREVIOUS=1`（law `cal_b2_mw3`） | host 分段 LOSO MAE 21.4% → 2.2%（p90 40.5% → 4.2%）；门槛不变（`$K/cpu1127/c739.txt`） |
| 短发射列 | `COMPASS_HOST_SHORT_LAUNCH=1`（mw3sl） | prefill W_launch 分段 LOSO MAE 5.9% → 2.6%；G 2.27%（不过）→ 1.39%（过） |
| decode 形式 | 补录后重拟合，预先登记的规则选 F3（共享上下文，`q38a1r_slds`）：F3 在每个 rung 上 G ≤ 0.23%，逐 rung 独立的 B0 在 rung 16/32/64/128 不过（G 2.46/1.27/1.08/1.15%）；LOSO step MAE 2.88% 对 3.32%，D-long* 段 3.66% 对 5.27%；15 对 42 个系数 | 补录前，冻结设计在 rung 256 上 G 6.07%，是冻结时接受的未过项 |
| decode 行数 | **F3rn**（`COMPASS_FIT_DECODE_ROWS=1`，`q38a1r_sldsr`） | F3rn 过门槛（G ≤ 0.33%）；LOSO step MAE F3 2.880 → F3rn 2.196，配对段 bootstrap −0.68 [−0.89, −0.49]；不选 F3rnb2（领先在 decode 段 bootstrap 上不显著，且加了未拟合的 32k hinge）。证据 `$K/diag_a1/739_rows_CAL_choice.txt`（11-28 07:52Z，写于任何目标验证之前） |
| draft propose | **T = [1, seqs, tokens]**（`COMPASS_FIT_PROPOSE_TOKENS=1`，最终 `q38a1r_sldsrpt`） | 规则预先登记于 `$Q/diag_prop/PREREG_RULE.txt`（11-28 08:59Z，sha256 `b6409312…`）；4 个候选中只有 T 过门槛（rank 3/3，VIF 1.17，G 0.72%；TQ G 2.85%、log2 8.1%、8192 分段 3.9% 都不过）；16 段 LOSO propose MAE 56.7% → 5.6%，bootstrap −51.1 pt [−129.8, −3.0]，没有段变差超过 0.8 pt；整个输出 prefill 步 LOSO 3.14% → 1.25%；CAL 内预演 P-sync TTFT p50 +18.9% → +5.3%，P-trickle TPOT p90 +332% → +6.9% |

已知留下的偏差（只在 CAL 侧）：prefill token 少于约 1.4k 的 propose 真跑 3.5–4.5 ms，law 给 2.0–2.8 ms（拟合把它们当作 paced 剔掉）。

最终采用：owner 11-29 03:3xZ 说「你自己决定这些事情，我只要最终结果满足10%的标准」，负责会话（6f）定 `q38a1r_sldsrpt` 为最终 law。

---

## 8. 仿真与验证

### 8.1 目标真跑（已有，复用即可）

- 每点：`compass record --gpu $G ... -- Q38_ARGS`，客户端在 CI collector 里跑 `client.sh OUT --agentx --concurrency C --duration 1800 --stop`（256k 语料，预热每 lane 10 次），记录 `$Q/a_c<C>/real<k>`（+ `-prom`）。全部在树 4f3146103、aiter 95d211284、KV 79,078 上录（已核对 run.json）。
- 目标点前先做 JIT sweep（`compass record --sweep` + `client.sh --sweep --traces 0-392`）：实际 q1 2h54m（未完，停在 YIELD 前）+ qs 1h27m。之后 c8 real1、c32 real1、c128 real1 各仍有 1 次现场编译（`_qsa_sparse_paged_gqa_kernel`），按 `TARGET_JIT_OK` 保留：c32、c128 的上界 0.21 / 0.06 pt；c8 real1 的那次落在计时窗口内（t 746.7 s），单独计算移动 TTFT P90 +0.98 pt（< 1 pt 的重录线），已记录在 `valid_c8_real1.txt`。
- c512：完整预热（约 5,600 个预热请求）在一个租约里做不完，改成 `--warmup-per-lane 2`，并把 aiperf 的 agentic 预热宽限从 1800 s 改为 3600 s（主线 `client.sh` 仍写死 1800，用本地包装 `$AS/752/glm/py_grace.sh`，`HC_REAL_PY=<python> HC_GRACE_S=3600`）。这是 11-29 负责会话的偏离，**仿真用同样的 2 + 3600**；`one_real.py` 会拒绝客户端参数不同的配对。
- 有效性（#823 规则）：计时窗口内 >1 s 且 GPU 确实停下的停顿使 TTFT P90 / TPOT P90 / 吞吐移动 ≥ 1 pt → 作废。工具 `$K/cpu1127/q38_valid.sh C K`（本地；用到本地的 stallscan3.py 和 m3.py）。外来 KFD 进程只标记（c128 real1 有 CONTAMINATED 标记，移动 0 pt，保留）；host 负载污染的真跑照常计入（6f 11-29 决定）。

| 点 | 有效真跑 | 真跑耗时（每次，min） |
|---|---|---|
| c1 | real1、real2 | 33.0 |
| c8 | real1、real2 | 33.4 |
| c32 | real1、real2 | 38.7 |
| c64 | real1、real2 | 86.2 |
| c128 | real1、real2 | 130.1 |
| c256 | real1 | 224.6 |
| c512（预热 2，宽限 3600） | real1 | 143.9 |

重新录一整套目标点约 17 GPU-h（只算记录时间，未含启动和 JIT sweep），c256 一次 3h48m 会越过 gpool 的 3 h YIELD。

### 8.2 仿真命令（原树，评分时的形式）

原脚本 `$K/cpu1127/q38_sim_one.sh a1sldsrpt C SEED`（c512 用 `$K/highc/sim_q38_hcg.sh a1sldsrpt 512 SEED 2 3600`）。展开：

```bash
export T=/var/tmp/perzhang_compass/tree/b3f2bedf/ATOM
Q=/var/tmp/perzhang_compass/q38; ST=$Q/diag_prop/store_q38a1r_sldsrpt; LAW=$Q/diag_prop/laws/q38a1r_sldsrpt/law.json
export MODEL=/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8 TRACES=/var/tmp/perzhang_compass/inputs/cc256k/traces.jsonl
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 PYTHONUNBUFFERED=1
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HOST_SHORT_LAUNCH=1          # 仿真开关（与 host 拟合一致）
export COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_HARNESS_SEND_ORDER_SEED=$SEED
cd /
$T/scripts/compass/compass run --step-linear $LAW --host-laws 186996e32206 --device mi355x --ptl disabled \
  --store $ST --out $O -- <§2.1 的参数，含 --spec-decode-acceptance-length 1.88> &
# 等到 $O/server.json 出现
HARNESS_PYTHON=/var/tmp/perzhang_compass/venv-sim/bin/python \
  $T/scripts/compass/client.sh $O --agentx --concurrency $C --duration 1800 --stop
# c512：client.sh 加 --warmup-per-lane 2，HARNESS_PYTHON 换成 py_grace.sh，另设 HC_REAL_PY=<venv-sim python> HC_GRACE_S=3600
PYTHONPATH=$T python3 $T/scripts/compass/one_real.py $Q/a_c$C/real1 $O > one_real_a1sldsrpt_s$SEED.txt
```
- 不开的开关：`COMPASS_HTTP_INTAKE_ORDER=send`（11-26 在 CAL 上评估过，结果正负都有，不采用）、连接池 / aiperf 发放顺序、aiperf 启动顺序模型（主线有，但参数只为 DSv4.1 拟合过）。
- 内存读数用 law store 里 G0 的真实读数（`ac658237ee63`）。
- 单 seed 仿真墙钟：c1 4.5 min、c8 6.6、c32 6.2、c64 4.1、c128 4.9、c256 6.3、c512 12.8（g08 负载下）。
- 主线上跑：先按 §6.4 重键，再把 `--step-linear` / `--host-laws` 换成新 token、`--store` 换成新 store。

### 8.3 评分

- 误差 = 仿真 / **该点所有有效真跑的平均** − 1。评分指标 TTFT P90、TPOT P90、吞吐/GPU；计时窗口前缀命中率按绝对 pt（±2），未命中 token 量 ±5%；TTFT p50、TPOT p50 只列不评（#823 规则，owner 11-26/27）。
- 及格线：#823 的通用硬线是 5%；**Qwen 与 GLM 由 owner 11-29 改为 10%**（较新的裁定，以此为准）。
- seed：c1、c8 用 3 个（0–2）；c32 用 12 个（0–11，初评 6 个时 −5.1%，按诊断建议加到 12 个）；其余 6 个（0–5）。
- 工具：`$K/cpu1127/q38_grade.py C REALS a1sldsrpt`（本地；对非 real1 的配对先用 `one_real.py <realK> <sim>` 生成 `one_real_<tag>.<realK>.txt`，驱动脚本 `$AS/hand06/grade_q38_in.sh`）。

### 8.4 结果（law `q38a1r_sldsrpt`，seed 平均 [最小..最大]，%）

| c | 真跑 | seeds | TTFT P90 | TPOT P90 | 吞吐/GPU | 命中 真跑/仿真 (pt 差) | 未命中 token | TTFT p50（只列） | TPOT p50（只列） | 真跑 / 仿真 (min) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | real1、real2 | 3 | −3.1 [−3.8..−1.9] | +1.7 | +2.4 | 91.62/91.61 (−0.01) | +2.6% | −4.6 | −0.9 | 33.0 / 4.5 |
| 8 | real1、real2 | 3 | −3.7 [−5.7..−2.6] | −3.8 | −0.7 | 94.85/95.01 (+0.16) | −4.1% | −9.8 | −0.8 | 33.4 / 6.6 |
| 32 | real1、real2 | 12 | −2.7 [−9.8..+4.8] | −3.9 | +2.5 | 88.36/88.75 (+0.40) | −1.2% | −5.5 | −1.7 | 38.7 / 6.2 |
| 64 | real1、real2 | 6 | −0.6 | +1.2 | −0.1 | 37.44/36.94 (−0.50) | +0.7% | −0.2 | −1.4 | 86.2 / 4.1 |
| 128 | real1、real2 | 6 | −0.2 | +2.3 [−3.5..+9.4] | +0.4 | 19.18/17.61 (−1.57) | +2.4% | −3.4 | +12.6 | 130.1 / 4.9 |
| 256 | real1 | 6 | −0.5 | −4.7 [−10.4..−0.7] | +0.5 | 5.34/4.86 (−0.49) | +0.8% | −22.7 | +20.7 | 224.6 / 6.3 |
| 512（w2，宽限 3600） | real1 | 6 | −3.5 | **−8.8** [−13.5..−5.1] | +0.2 | 6.81/4.84 (−1.97) | +2.4% | +7.8 | +4.6 | 143.9 / 12.8 |

来源：`$AS/hand06/grade_q38_final_1717.txt`（c1–c256，11-28 17:17Z）、`grade_q38_c512_0755.txt`（11-29 07:55Z）。与 #825（12-01）文字一致。看板：[Cell A](https://wuhuikx.github.io/LLM-Booster/compass/qwen38_cellA_dashboard.html)（文件在 wuhuikx/LLM-Booster `dashboard/compass/qwen38_cellA_dashboard.html`）。
c128/c256 的 TPOT p50 +13%…+21% 来自 rung 128 decode 的外推，只列不评。c512 TPOT P90 −8.8% 的诊断见 §10。

### 8.5 Cell B 1P1D：现状说清楚

时间线（较新的裁定在后）：
1. **11-25**：用户先说 Cell B「只做仿真」，约 12:00Z 又说「qwen cell B的仿真先取消」。设计 `$K/CELLB_SIM_DESIGN.md` 搁置（未实现）。原因：ATOM 的 `Qwen4ExpBackend.validate_config` / recipe 拒绝 Qwen3.8 的 P/D connector 和 `mooncake_store`（它们不搬 GDN/PLE 状态镜像），所以**不可能有真跑**。
2. **11-30 11:0xZ**：owner 重开 Cell B，**仅做仿真**（「最低要求是仿真有数据」）。实现为提交 `5a5bdaa67`（分支 `pit2/752-qwen38-cellbsim`，基于 b3f2bedf；原先只在 g08 worktree，12-14 已推到 jgong5 备份分支 `wip/752-qwen38-cellbsim`）：默认关闭的 `COMPASS_SIM_STATE_PD=qwen4_exp`（`COMPASS_SIM_STATE_PD_IMAGE=regions`）。ATOM 的检查在隐藏传输配置后照常运行，每次 P→D 写入按 QSA 页再加 117,157,920 B 的状态镜像定价；开关关时与 Cell A 完全一致（945/945 条客户端记录）。11-30 16:3xZ 完成 36 次仿真（c1、c8 各 3 seed，其余各 6），0 失败。12-01 在 #825 和 [看板（仅仿真）](https://wuhuikx.github.io/LLM-Booster/compass/qwen38_cellB_simonly_dashboard.html) 发布。
3. **12-01**：用户裁定 Cell A 按模型合入主线时，Cell B 的 `5a5bdaa67` 不随之合入（#4357 于 12-03 合并，Dev record 的 Left undone 也写明）。
4. **12-10**：用户裁定 Qwen3.8 P/D 仿真开关由邢健方移植：参考分支 jgong5 `wip/qwen38-pd-optin` @ `a6636604a`（`a82ab9518` = 5a5bdaa67 的移植版 + `a6636604a`：在新 ATOM 下让模拟的 P/D 实例保持 fork checkpoint，而不是 PAGE 镜像）。该分支「只用来参考，不会合入」，基点旧，上面 `test_pd_qwen38_state.py` 已有 2 失败 4 错误（邮箱 `to_xingjian/20261210-0924-perry-roofline-items-reply.md`）。**主线上没有这个开关**（`COMPASS_SIM_STATE_PD` 在主线 0 处）。移植是否完成，本次没有查到。

Cell B 仿真配置（`$K/cellb_sim/env_cellb_q38.sh`，本地）：P、D 两侧都是 §2.1 的参数；step / host law 两侧都用 Cell A 的 `q38a1r_sldsrpt` + `186996e32206`（kv_transfer_config 不进键）；**没有任何 P 侧或 D 侧专用的记录，也没有拟合任何 Cell B 专用的项**（例如 DSv4.1 Cell B 的 P 侧 W_recv）；链路用 `$AS/cellb/g08-gpuwrite-w1.json`（1.3 ms + 字节 / 8.2 GB/s，来自 DSv4.1 Cell B w1 的 Mooncake 写入），`deploy.sh run --kv-over-network --network $LINK`；router `atomesh --pd-disaggregation`，`--policy random --backend atom --disable-circuit-breaker --disable-health-check --disable-retries`；客户端同 Cell A（c512 同样 2 + 3600）。
运行脚本 `$K/cellb_sim/sim_cellb_one.sh 5a5bdaa67 C SEED`，数据 `$Q/cellb_sim/b_c<C>`，表 `$K/cellb_sim/cellb_tables.txt`。

仿真结果（seed 平均，**没有真跑，不能算误差**）：

| c | TTFT p50 | TTFT P90 | TPOT p50 (ms) | 吞吐/GPU (tok/s，按 2 卡) | KV 传输 p50 (ms) |
|---|--:|--:|--:|--:|--:|
| 1 | 581 ms | 1,347 ms | 5.02 | 5,910 | 257 |
| 8 | 528 ms | 1,138 ms | 6.15 | 21,720 | 273 |
| 32 | 1.29 s | 9.52 s | 10.66 | 64,324 | 474 |
| 64 | 249 s | 301 s | 6.32 | 18,836 | 276 |
| 128 | 39 s | 589 s | 8.65 | 20,867 | 263 |
| 256 | 364 s | 1,167 s | 6.19 | 14,968 | 201 |
| 512 | 708 s | 1,222 s | 5.69 | 13,910 | 209 |

开放中的 PR #4775（未合入）让 Qwen3.8 能真跑 Mooncake P/D，但**只限不开 MTP**；本线的 Cell A / Cell B 配置是 MTP 2，仍被拒绝。即使 #4775 合入，要有 Cell B 真跑也得换成不开 MTP 的新部署：law 键不同，需要新的 G0、CAL、拟合和验证。

---

## 9. 数据与工具位置

| 项 | 路径 / 分支 | 核实 |
|---|---|---|
| 主线 tip | jgong5/ATOM `feature/atomcompass_new` @ `18c659185b` | ✅ `git fetch jgong5 feature/atomcompass_new`，`git log -1` |
| Qwen Cell A 合并 | `0e09baf95`（#4357，MERGED 2026-12-03T10:26Z），`f649951af`（#4362） | ✅ `git cat-file -t`、`merge-base --is-ancestor`、`gh pr view` |
| 7 个 Qwen 提交 | 9304d295 c904a235 e5569b20 098a2698 e620f73f fde51bc1 b3f2bedf7（a6a33bf02 之上） | ✅ 均为主线祖先 |
| 快照分支 | jgong5 `wip/752-qwen38-cellA` = `b3f2bedf7`；`pit2/752-qwen38` = `4f3146103`；`pit2/752-qwen38-v2` = `e5569b207` | ✅ `git ls-remote jgong5` |
| 录制树 4f3146103 的 3 个提交 ↔ 主线 | 42b73833↔9304d295、558b82cd↔c904a235、4f3146103↔e5569b20 | ✅ patch-id 相同 |
| host 拟合树 | `b7ff792a`（只在 g08 worktree）≡ `098a2698`（主线） | ✅ g08 上 patch-id 相同、`git diff` 为空 |
| g08 快照树 | `/var/tmp/perzhang_compass/tree/{4f3146103,b3f2bedf,b7ff792a}/ATOM` | ✅ ls + `.compass-commit` |
| 镜像 | `rocm/atom-dev:nightly_202611151511` @ `sha256:ad256a94209d…099c` | ✅ g08 `docker images --digests` |
| 权重 | `/share_nfs/models/Qwen/Qwen3.8-Flash-Next-FP8` | ✅ ls（143 项） |
| 语料 | g08 `/var/tmp/perzhang_compass/inputs/cc256k/traces.jsonl`（sha256 `e39cd2ff3eba21d4…`，HF_REVISION `8fecd2fc…`） | ✅ sha256sum、cat |
| G0 | `$Q/memory`、`memory.ok`（`ac658237ee63`）、`probe_unforced`（c16、900 s）、`smoke_c8`、`acceptance_length` 1.88、`blocks` 79078 | ✅ ls、cat、client_run.json |
| CAL 记录 | `$Q/cal`、`$Q/cal.add1`、`$Q/cal.add1r`（dp0.jsonl `0334b8ba0746` / `13829977c10b` / `63f7cdeec793`），16 个 lane 导出 | ✅ sha256sum 与 law 的 runs 字段一致；lane 数 16 |
| 冻结设计 | `$Q/cal_design.FROZEN`（design8；`cellA_q38.json` `591faf2673182cf6`）、`$Q/cal_add1_design.FROZEN.txt`、`$Q/cal_add1r_design.FROZEN.txt`、`cal.add1r/VALIDITY.txt` | ✅ cat；本地配置文件 sha256 |
| 最终 law | `$Q/diag_prop/laws/q38a1r_sldsrpt`（law.json `dc2e9ed7…`，host_laws.json `308c61e5…`，NOTES.txt） | ✅ sha256sum、cat |
| 最终 store | `$Q/diag_prop/store_q38a1r_sldsrpt`（step `…-4a28b3f1de5b`、host `…-186996e32206`、memory `…-ac658237ee63`） | ✅ ls |
| 基础 store / JIT 库 | `$Q/store_cal_b2_mw3`；`$Q/store/jit`（16,482 个文件） | ✅ ls、find |
| 主线重键后的 store | g08 `/var/tmp/perzhang_land/nr4353`（step `4abab20ea21c`，host `ad090955b968`，摘要 `ced8cfb678b0`） | ⚠ 已删除（12-04 清理，ls 不存在）；需按 §6.4 重做 |
| 目标真跑 | `$Q/a_c{1,8,32,64,128}/real{1,2}`、`$Q/a_c256/real1`、`$Q/a_c512/real1`（+ `-prom`） | ✅ ls；run.json：树 4f3146103、aiter 95d211284、KV 79078 |
| 有效性记录 | `$K/cpu1127/valid_c*_real*.txt`，`$Q/valid/` | ✅ ls、cat（c512） |
| 评分仿真 | `$Q/a_c<C>/a1sldsrpt_s*`、`$Q/highc/a_c512/a1sldsrpt_w2g3600_s{0..5}` | ✅ ls（c1 3、c8 3、c32 12、其余 6） |
| 评分表 | `$AS/hand06/grade_q38_final_1717.txt`、`grade_q38_c512_0755.txt` | ✅ cat |
| 主线工具 | `scripts/compass/{compass,client.sh,gen_v1.py,plan_v1.py,dry_v1.sh,cal_v1.sh,check_v1.py,one_real.py,snapshot.sh,pair/rekey.py}`、`atom/compass/validate/stalls.py`、`.github/scripts/atomesh/observability/collect_metrics.py` | ✅ `git ls-tree` |
| 主线开关 | `COMPASS_FIT_DECODE_SHARED_CONTEXT`、`_DECODE_ROWS`、`_PROPOSE_TOKENS`、`COMPASS_HOST_SHORT_LAUNCH`、`COMPASS_PREFILL_WAITS_PREVIOUS`、`COMPASS_FIT_GRADED_ONLY`、`COMPASS_PREFILL_LABEL`、`COMPASS_ACCEPT_JIT_BUILDS`、`COMPASS_HARNESS_SEND_ORDER_SEED` | ✅ `git grep` 主线均有；`COMPASS_SIM_STATE_PD` 主线没有 |
| 本线工具包 | `$K/`：env_q38.sh、q38_gpu.sh、lease_env.sh、tools/check_record.py、caladd/*、diag_prop/fit_prop.sh、cpu1127/q38_sim_one.sh、q38_grade.py、q38_valid.sh、highc/sim_q38_hcg.sh、RUNBOOK.md | ✅ ls；⚠ **只在本地**：`/home/perzhang@amd.com` 权限 `drwxr-x---`，组外不可读，需要 Perry 复制给你 |
| 其它本地工具 | `$AS/752/glm/py_grace.sh`、`$AS/752/caladd/gen_add1.py`、`design_txt_add1.py`、`$AS/handover/tools/validity_stall/stallscan3.py`、`$AS/752/fix1126/xtra1127/m3.py`、`$AS/cellb/g08-gpuwrite-w1.json`、`$AS/tools/lease_chain.sh` | ✅ ls；⚠ 只在本地，同上 |
| 客户端 venv / Prometheus | g08 `/var/tmp/perzhang_compass/venv-client`、`venv-sim`、`inputs/prom/prometheus` | ✅ ls；g08 `/var/tmp/perzhang_compass` 为 `rwxrwxr-x`，g08 上其他用户可读 |
| Cell B 仿真 | 提交 `5a5bdaa67`（jgong5 备份分支 `wip/752-qwen38-cellbsim`，12-14 推送；g08 worktree 里的远端名 `g08/qwen38-cellbsim`）、快照 `$Q/cellb_sim/tree/5a5bdaa67`、数据 `$Q/cellb_sim/b_c*` | ✅ cat-file、`branch -r --contains`、ls |
| Cell B 移植参考 | jgong5 `wip/qwen38-pd-optin` @ `a6636604a`（含 `a82ab9518`），不在主线 | ✅ ls-remote、is-ancestor |
| 看板 | wuhuikx/LLM-Booster `dashboard/compass/qwen38_cellA_dashboard.html`、`qwen38_cellB_simonly_dashboard.html` | ✅ `gh api .../git/trees`；⚠ 发布后的 github.io 网址未直接打开 |
| 主线上名字带 qwen3.8 的 law | `scripts/compass/laws/qwen3.8-27b-tp1-mi308x-ptl-disabled-661ef7661.json.xz` | ✅ `xz -dc`：**不是 Flash-Next 的 law**。它是 Qwen3.8-27B 在 MI308X（gfx942）上的 law：bf16 KV、block 16、不开 MTP、ladder 到 512、host CPU Intel Xeon 8480C，model 键 `sha256:191e0af2…`（Flash-Next 是 `c22eb0a0…`） |
| 主线 recipe | `recipes/Qwen3.8-Flash-Next.md`、`recipes/Qwen3.8-Flash-Next-Mono-Program.md` | ✅ `git show`。Mono 那份写的是 MXFP4 + MTP3 + `--max-num-seqs 160` 的 Mono 部署；本线 FP8 / MTP2 下 Mono 自动关闭 |
| 主线模型目录 | `atom/models/qwen38/`（只有 `mono/` 包：Mono decode 程序） | ✅ `git ls-tree`；本线部署不走它 |

---

## 10. 已知局限与未闭环

1. **c512 TPOT P90 −8.8%**（在 10% 内，超 5%）。owner 12-01 要求缩到 5% 以内；诊断（diag_q512、diag_c512）：+300 s 处同一时刻约 250 个请求的突发在 1800 s 窗口关闭前排不完，仿真按请求体从小到大收（相关 +0.80..+0.93），真跑按发送顺序收（+0.94），仿真多完成了一批低 TPOT 的突发请求（148–155 对 100），拉低 P90；把发送顺序换成真跑顺序的推演可到 −1.6。owner 12-03 说「隔壁已有会话去开发仿真按顺序到达」，本线不再做。隔壁的 aiperf 启动顺序模型已随 IRSW4（#4480）进主线，但参数只为 DSv4.1 拟合过；**Qwen 从没用它重评过**。
2. **c512 的预热偏离**：真跑和仿真都用 `--warmup-per-lane 2` + 宽限 3600 s（标准是 10 + 1800），只靠本地的 py_grace.sh 实现；client_run.json 记 3600，workload.json 仍写 1800。
3. **原 CAL 含 3 次现场 JIT**（11-26 接受）。用户 12-04 规则要求 CAL 0 次编译；现有 law 没有按新规则复审。今天重录必须满足新规则。
4. **c128/c256 TPOT p50 +13%…+21%**：rung 128 decode 外推，只列不评，没有再修。
5. **c256 只有 1 次真跑**，c512 也只有 1 次（c512 与本组 GLM c256 在同一节点 g24 上并行录制，有效性检查干净：0 停顿、JIT 上界 0.22 pt、无污染标记）。
6. **主线上的 law 不可直接用**：law 不在 `scripts/compass/laws/`，只在 g08 `/var/tmp`（无备份）；主线摘要已变，#4357 重键后的 store 已删除；12-03 之后没有在新主线上做过逐步一致性检查（§6.4）。
7. **在主线上重拟合未验证**过能否得到同样的 law（§6.4 第 2 种）。§6.2 的原树重拟合本次也没有重跑，逐字节一致只是预期。
8. **重录即新校准**：录制树 4f3146103 的 ATOM 引擎代码早于主线；在新主线 / 新镜像上重录 CAL，内存读数、JIT 库、law 都要重做，而且**现有目标真跑也是旧引擎录的，必须一起重录**才能评分（约 17 GPU-h + JIT sweep 约 4.4 h）。
9. **工具大多只在本地**：本线工具包和评分、有效性、预热宽限、补充段生成工具都在 Perry 的 home（组外不可读）。主线有等价的通用工具（gen_v1 / plan_v1 / cal_v1 / check_v1 / one_real / validate.stalls），但 Qwen 专用的包装、check_record 的键与 KV 块检查、补充段生成器（gen_add1.py）没有进主线。
10. **Cell B**：没有真跑，没有 Cell B 校准，P/D 专用项全部缺失（两侧共用 Cell A law，链路借用 DSv4.1 的 g08 实测）。仿真开关不在主线，移植归邢健方（12-10 用户裁定），状态未知。#4775（未合入）只放开不开 MTP 的 Mooncake P/D。
11. **256k 截断语料**与其它模型的 /cc 全长语料不同，跨模型结果不可直接比。

开放 PR 对本 recipe 的影响（PerryZhang01，均未合入）：
- **#4596**（qwen4_exp：DP 填充的 eager decode 上按 GDN 槽数给 PLE 元数据）：TP1 单 rank decode 路径不变，不影响录制和拟合；它改 `qwen4_exp_attn.py`，合入后 atom 摘要会变，主线 law 要再重键一次。
- **#4773**（DP attention + EP 放开，叠在 #4596 上）：只放开新的部署（DEP2/DEP4），TP1 Cell A 不受影响；它也改 `qwen4_exp_attn.py`，同样会移动 atom 摘要。若以后要校准 DEP 部署，是一套新的 G0 / CAL / law。
- **#4775**（Mooncake P/D 搬 GDN 与 PLE 状态，叠在 #4773 上）：只对不开 MTP 的 P/D 生效，本线 MTP 2 的配置仍被拒绝；它在 compass 侧也给 Qwen 的状态槽定价（`_transferred_slot`），与 `wip/qwen38-pd-optin` 的仿真开关有重叠，移植时要协调。不改 Cell A recipe。
- **#4709**（step roofline 给 TP>1 的 Qwen3.8 定价）：只动 roofline 后端，不影响 step linear law 的校准。

---

## 附：来源

- wuhuikx/LLM-Booster：#825 正文（12-01 14:31Z 版，`$AS/recipes1214/src_i825_body.md`，「qwen3.8 flash」Cell A / Cell B 两节）；#823（评分规则、「其它模型」一行，12-09 版）；#824（「qwen3.8 flash」一行、未解决表）；#777（已于 12-07 关闭，正文是任务卡，无结果表）；#835（闭环标准：GLM、Qwen 按 10% 验收）；#739（选律方法）。
- jgong5/ATOM：#4357（合并 `0e09baf95`，Dev record 与 Evidence：重键 token、逐步一致性、nr4353 路径）、#4362、#4353；开放 PR #4596、#4709、#4773、#4775（`gh pr view`）。
- jgong5/ATOM 主线文件：`recipes/Qwen3.8-Flash-Next.md`、`recipes/Qwen3.8-Flash-Next-Mono-Program.md`、`atom/models/qwen38/`、`scripts/compass/laws/qwen3.8-27b-tp1-mi308x-ptl-disabled-661ef7661.json.xz`、`scripts/compass/calib/README.md`、`scripts/compass/README.md`（law 文件与重键）、`scripts/compass/pair/rekey.py`、`scripts/compass/client.sh`。
- 本线工具包 `$K`：`RUNBOOK.md`（G0、Step B、设计、目标点规则）、`env_q38.sh`、`q38_gpu.sh`、`lease_env.sh`、`cellA_q38*.json`、`caladd/`、`diag_a1/739_rows_CAL_choice.txt`、`diag_prop/fit_prop.sh`、`cpu1127/`（q38_sim_one.sh、q38_grade.py、q38_valid.sh、c739.txt、valid_*.txt）、`highc/`、`CELLB_SIM_DESIGN.md`、`cellb_sim/`（env、decisions.txt、cellb_tables.txt）。
- g08 数据：`$Q/cal*/real/run.json`、`$Q/*FROZEN*`、`$Q/cal.add1r/VALIDITY.txt`、`$Q/diag_prop/{PREREG_RULE.txt,laws/q38a1r_sldsrpt/*}`、`$Q/a_c*/real*/run.json`、`client_run.json`、`real1.ORIGIN.txt`。
- 决策日志 `$AS/decisions_1127.md`（会话 06 / 6f 的 Qwen 条目，11-27 至 12-03；12-04 清理条目）；评分表 `$AS/hand06/grade_q38_final_1717.txt`、`grade_q38_c512_0755.txt`。
- 邢健邮箱：`/share_nfs/xingjche/agent_chat_perry/to_xingjian/20261210-0924-perry-roofline-items-reply.md`。
- 记忆笔记（已逐条对照上述原始文件核实后才引用）：qwen38-line、land-models-1201、owner-10pct-1129、xingjian-mailbox-1208、cal-no-jit-rule。

来源之间的不一致与采用（新裁定优先）：
- Cell B：11-25 用户取消仿真 → **11-30 owner 重开为仅仿真**（已做 36 次）→ 12-10 用户定开关由邢健方移植、不进主线。以 11-30 / 12-10 为准。
- 及格线：#823 通用硬线 5% → **owner 11-29 对 Qwen / GLM 定 10%**；owner 12-01 另要求 c512 TPOT 进 5%，12-03 交给隔壁会话，未闭环。
- CAL 编译：11-26 coordinator 接受 3 次 JIT → **用户 12-04 要求 CAL 0 次编译**（适用于今后的重录）。
- 租约：#825 通用流程写整机独占 `-g 8` → Qwen 实际 1 卡（coordinator 11-28 的解释）；今天的 gpool 规则下整机独占需负责人要求并公告。
- 默认 law：11-27/28 曾以 `mw3sl`（目标点全过）作推荐 → 1c 11-28 07:3xZ 纠正为只按 CAL 选 → 最终 `q38a1r_sldsrpt`（6f 11-29 按 owner 授权定）。
- G0 probe 并发：`q38_gpu.sh` 默认 `PROBE_C=32`，RUNBOOK 与记录的 client_run.json 都是 16，以记录为准。
