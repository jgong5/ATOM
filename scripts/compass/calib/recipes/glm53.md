# GLM-5.3-Flash · Compass 校准复现 recipe（2026-12-14）

> 路径约定：`$AS` 指作者在 pit2 共享 `/home` 下的 `agent_scratch` 目录（组外读不到），`/var/tmp/...` 默认在 g08 上。详见 [README.md](README.md)。

> 读者：pit2 上有 gpool 权限的 MLSE 工程师，熟悉 ATOM / Compass，但没做过这条线。本文只给 GLM-5.3-Flash 特有的部分。通用流程请直接看 jgong5/ATOM `feature/atomcompass_new`（tip `18c659185b`）上的三份文档：
> `scripts/compass/calib/README.md`、`.claude/skills/compass-calibration/SKILL.md`、`atom/compass/design/07_calibration_toolchain.md`。
>
> 本文由只读核查写成（2026-12-14）：没有跑 GPU、拟合或仿真。下文的"预期输出"取自当初的运行记录（DONE 行、日志、文件 sha256），本次没有重跑复现。
>
> 路径约定（都在 g08 `pit2-p03-g08`）：
> - `R=/var/tmp/perzhang_compass/p752/glm`：Cell A 的数据根；
> - `RB=/var/tmp/perzhang_compass/p752/glmB`：Cell B 的真机记录；
> - `SIMR=/var/tmp/perzhang_compass/cellb_glm_sim`：Cell B 的律、拟合和仿真；
> - `TR=/var/tmp/perzhang_compass/tree/<sha>/ATOM`：`git archive` 快照，带 `.compass-commit`；
> - `K=$AS/752/glm` 和 `KB=$AS/752/cellb_glm{,_sim}`：脚本 kit。**只在作者的 home 下，其他用户读不到（`~` 权限是 drwxr-x---）**，见 §9、§10。

## 0. 速览

| Cell | 部署 | 最终律 / 配置 | 拟合 / 仿真代码 | 精度状态（误差 = sim / mean(VALID reals) − 1，阈值 10 %） |
|---|---|---|---|---|
| A（聚合，单实例） | TP4，MTP3（接受长度强制为 2.34），fp8 KV，prefix cache，mns 64 | 律 `calv2a12345_dmM0tqS2k`：step token `dd1b1cb6c138`，host token `1e5329554a01`；store `$R/caladd5/laws/store_calv2a12345_dmM0tqS2k` | 拟合树 `6ebf2a09a`，已在 main 上。录制树 `6eccd5dd4` 只在分支 `jgong5 pit2/752-glm` 上 | **7/7 在 10 % 内**（2026-12-02）。最大误差：c512 TTFT P90 +9.1 / thr +7.9，c128 TPOT −6.7，c32 TTFT −6.6 |
| B（1P1D PD 分离） | P TP4 + D TP4，Mooncake RDMA，atomesh round_robin，参数同上 | 配置 `glmBcal3`（PREREG 候选 3）：P 用 `law_P_cal2.json`，D 用 `law_D_cal3.json`，link 用 `glmB-cal1-link.json` | 仿真树 `45d500256`，已在 main 上 | **7/7 在 10 % 内**（2026-12-02 21:28Z）。最大误差：c512 TPOT +8.0，c256 TTFT −6.2 / TPOT −6.2 |

- **落地**：jgong5/ATOM#4435 于 2026-12-03 合入 `feature/atomcompass_new`，merge commit `48750c59f`，叠在 Qwen #4357（`0e09baf95`）之上。#4421（`wip/752-glm` = `45d500256`）的 10 个 commit 都在 main 上。录制树 `6eccd5dd4` 和设计树 `90e3696ac` 不在 main 上（§9）。
- **#823 表格**：https://github.com/wuhuikx/LLM-Booster/issues/823 。⚠ #823（最后更新 12-09）的 GLM 行还停在旧律 `calv2a123_dmM0tqS2k`（6/7，c64 −12.1），也没有 GLM 的分表，这是过时内容（§10、附）。最新结果见：
  - 仪表盘：https://wuhuikx.github.io/LLM-Booster/compass/glm53_cellA_dashboard.html 、https://wuhuikx.github.io/LLM-Booster/compass/glm53_cellB_dashboard.html （12-14 均 HTTP 200）；
  - 表格源文件：`$AS/752/dash/1130_glm_qwen/build/graded_glm{A,B}.txt`；
  - #824 的 GLM 节（12-09）。
- **三部分能复现到什么程度（12-14）**：
  1. 重拟合：数据都在 g08 上，可以重跑。脚本只在本地 kit 里，下文给出完整命令。
  2. 重录：可以重录，但部署要用旧镜像和旧树 `6eccd5dd4`。按 12-04 的 0-JIT 规则，`cal.v2` 必须重录。
  3. 验证：可以重跑。仿真和评分工具都是本地脚本。在 main tip 上跑，需要先 re-key，这一步没有验证过。

## 1. 环境

| 项 | 值 | 来源 / 核查 |
|---|---|---|
| 镜像 | `rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c`（tag `nightly_202611151511`） | g08 `docker images --digests`。栈：ROCm 7.2.4、aiter `95d211284`、rccl 2.27.7、torch `2.10.0+rocm7.2.4.git3d3aa833`（记录的 `platform_readings` 键）。注意：同名的较新 tag `nightly_202611240650` 是另一个镜像（`bb85c0194fb0`），不要用 |
| 权重 | `/share_nfs/models/zai-org/GLM-5.3-Flash`（306 GB FP8，62 个 shard） | `config.json` 的 sha256 为 `bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`。meta build 每个 rank 80,989,074,808 B |
| 模型结构 | 45 层：34 层 KDA + 11 层 DSA（k-pool indexer，NoPE MLA）；mHC；288 专家，top-8；MTP 层为第 45 层 | RUNBOOK |
| 录制树 | `6eccd5dd4`，atom digest `7d7bd41e`。组成：base `b8b35bc5c` + Kimi v2 KDA（`3532ef1ce f85d02cd3 aa0718b43 844d9b9cf`）+ ROCR 掩码 `75f03294b` + 2 个 GLM commit | **只在分支 `jgong5 pit2/752-glm` 上**，不在 main。快照：g08 `/var/tmp/perzhang_compass/tree/6eccd5dd4/ATOM` |
| 设计树 | `90e3696ac`。main 上等价的 KDA 设计 commit 是 `0851ff9ff8` | **只在分支 `jgong5 pit2/752-glm-design-v1` 上** |
| Cell A 拟合 / 仿真树 | `6ebf2a09a`（main），环境文件 `$R/caladd5/laws/env.txt` 里写的就是它；评分用 `a6a33bf02`（main） | g08 快照带 `.compass-commit` |
| Cell B 仿真树 | `45d500256` = `wip/752-glm` tip = #4421 的头（main） | `$SIMR/tree/45d500256/ATOM/.compass-commit` = `45d5002566e9ae…` |
| Cell B 拟合树 | `e280e6ebe`（host + link，main），`3c2e3a189`（amendment 5，main） | 同上 |
| 节点 / lease | Cell A 用半节点 `gpool acquire -g 4`；Cell B 用整节点 `-g 8`，P 在 NUMA-0 的 GPU，D 在 NUMA-1 的 GPU。两者都是测 perf，**不加 `--functional`**。用 UUID 选卡：`-e ROCR_VISIBLE_DEVICES=GPU-<hex>`，不能用 `HIP_VISIBLE_DEVICES` | 当初用过的节点：Cell A 在 g48、g23、g52、g53、g24、g07、g27；Cell B 在 g48、g24、g27。g08 只做 CPU 拟合 / 仿真主机。g07 于 12-09 离开 gpool（据 memory 笔记，本次未查 `gpool status`） |
| CPU 容器 | 拟合、仿真、评分当初都在 g08 的 `perzhang_752_cpu` 里跑（同一镜像，root，nice 19） | ⚠ 12-14 g08 上没有任何 perzhang 容器在跑。复现者要用上面的镜像自己起一个 CPU 容器，挂载 `/var/tmp/perzhang_compass`、`/share_nfs/models`（只读）和 home |
| 客户端 / 语料 | `TRACES=/cc/traces.jsonl`（g08 上 `/var/tmp/perzhang_compass/inputs/cc` 只读挂成 `/cc`）；`venv-client`、`venv-sim` 在 `/var/tmp/perzhang_compass/` | g08 `ls` |

## 2. 部署

### Cell A（单实例 TP4）
来源：`$K/env_glm.sh` 的 `GLM_ARGS`。memory 读数、所有记录和所有仿真都用这同一组参数。
```bash
MODEL=/share_nfs/models/zai-org/GLM-5.3-Flash
GLM_ARGS=(--model "$MODEL" --trust-remote-code -tp 4 --kv_cache_dtype fp8 --enable_prefix_caching
  --max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85
  --method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.34)   # 2.34 = $R/acceptance_length
# 环境：AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1；unset OMP_NUM_THREADS ATOM_GLM5_* PYTORCH_HIP_ALLOC_CONF
# 客户端：AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
# compass 平台参数：--device mi355x --ptl disabled
```

各参数的来源：

| 参数 | 来源 |
|---|---|
| TP4、mns 64、mnbt 8192、gmu 0.85、prefix cache、MTP 3 | CI cell "GLM-5.3-Flash kpool MTP prefix-cache TP4"，见 main 上的 extra_args：`--trust-remote-code --tensor-parallel-size 4 --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --enable-prefix-caching --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` |
| max-model-len 1048576 | 我们自己的选择，不同于 CI 的 16384：agentic 轨迹需要长上下文 |
| fp8 KV | ROCm/ATOM#3120（OPEN）和 draft fix ROCm/ATOM#3779（OPEN，仍是 draft，分支 `perzhang/glm53-flash-recipe-fp8-kv`）。⚠ `recipes/GLM-5.3-Flash.md` 在 feature `18c659185b` 和 ROCm main `cb2ebb3380` 上**仍写 bf16 KV**。CI 的 fp8-KV cell 走的是 vLLM plugin |
| MTP3 的接受长度强制为 2.34 | 用无强制的 probe 测得，写入 `$R/acceptance_length`（=2.34），见 §3 |
| 环境变量 | `ATOM_MONO_ENABLE=1`：GLM 没有 mono installer，按其他模型的写法照写 |

### Cell B（1P1D）
来源：`$KB/cellb_glm/env_cellb_glm.sh` 和 `rec/rec_env6.sh`。
```bash
REC_P_ARGS=(--model "$MODEL" --trust-remote-code -tp 4 --kv_cache_dtype fp8 --enable_prefix_caching --max-model-len 1048576
  --max-num-seqs 512 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 --enforce-eager --level 3
  --cudagraph-mode FULL --method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.34 --timeout-keep-alive 900)
REC_D_ARGS=(... 同上，但 --max-num-seqs 512 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94
  --cudagraph-capture-sizes '[1,2,4,8,16,24,…,256]'，不加 --enforce-eager)
REC_ROUTER=(--backend atom --log-level info --disable-health-check --disable-circuit-breaker
  --prefill-policy round_robin --decode-policy round_robin --atom-pd-rank-mapping-policy none)
# kv 配置：mooncake，protocol rdma，handshake 端口 5400/5401，ib_device 为 rdma0-3（P）/ rdma4-7（D）
# 公共环境：MC_* 系列、HSA_ENABLE_IPC_MODE_LEGACY=1、NCCL_IB_DISABLE=1 等；P 另加 MC_MAX_MR_SIZE
```

- 仿真侧在 `$KB/cellb_glm_sim/env_sim.sh` 中定义 `P_SIM_ARGS`、`D_SIM_ARGS` 和 `ROUTER_SIM`（多一个 `--disable-retries`）。这些假设写在 `ASSUMPTIONS.txt` 里。
- KDA state slot 47,071,236 B；KV block 470,016 B（每个 TP rank）。

## 3. 内存读数与冒烟

### Cell A：步骤 A（2026-11-24，g48 GPU 4-7，lease `L95eaf5`）
在 RUNBOOK 框架里执行 `glm_gpu.sh precheck memory probe smoke`，lease 框架见 §5。

- **`memory`**：输出 `$R/memory`。生成 `$R/memory.ok` 并发布 memory key **`7c11eda1d031`**（✅ 已在 g08 核对）。
- **`probe`**：无强制接受长度的 `compass record`，加 `--jit-ok`，输出 `$R/probe_unforced`。
  - 先发一个 greedy chat 请求，检查回复是否通顺。
  - 输出 `$R/acceptance_length` = **2.34**。
- **`smoke`**：强制接受长度的 agentx 跑法，c=8，300 s，加 `--jit-ok`，输出 `$R/smoke_c8`。
  - 用途：预热 JIT 库，端到端检查强制记录（接受长度均值要在 2.34 ± 0.05 内）。
  - **KV pool：`smoke_c8` 的 server.log 里 `num_kvcache_blocks=327384`，block 为 64 token**。后续每个记录的 `check_record.py --blocks` 都用这个值。
- **其他读数**：device probe `bf15784f949d` 沿用 DSv4.1 的（键只含 device + stack）；`platform_readings` 和 `jit` 从 DSv4.1 的 `store_pw` 播种到 `$R/store`。
- **engine key**：`check_record.ENGINE`，quantization 为 `f7d3f4f5…`（gfx950）。ladder 为 `[1..8,16,32,48,64]`，speculative 为 `["mtp",3]`。
- **代价**：53.9 GPU-min（memory 1.7 + probe 24.6 + smoke 9.3 + 共享 probe 18.3 × 2 GPU）。
- **树**：步骤 A 跑在早期快照 `tree/8dacb0de8` 上。它的 atom digest 与 `6eccd5dd4` 相同（`7d7bd41e`），RUNBOOK 的 "Step A's outputs on the new tree" 一节说明了为什么这些读数仍然有效。

### Cell B
- **memory 读数**：⚠ 没有实测。`prep_laws.py` 写入的是 **ASSUMED** 读数，见 `$KB/cellb_glm_sim/ASSUMPTIONS.txt`。
- **冒烟**：`smoke_lc.sh` → `smoke_node.sh`，耗时 19.9 min（整节点）。检查两侧 KDA slot region 在 Mooncake 注册、P→D ping 有返回。

## 4. 校准设计

通用的设计方法、覆盖检查和冻结规则见 main 上的 `07_calibration_toolchain.md` 和 SKILL.md。⚠ main 上的 `scripts/compass/calib/` 只有 `cellA_k31/m31/v1/v1x` 的 JSON，**没有 GLM 的设计 JSON**；GLM 的设计输入都在本地 kit 里。

### Cell A：共 23 段
| 记录 | 设计 JSON（本地） | 生成器 | 冻结的设计（g08） | 冻结 sha（目录 / txt） |
|---|---|---|---|---|
| `cal.v2`（10 段，预测服务时间 30.4 min） | `$K/cellA_glm.json` | `plan_v1.py` / `design_trace.py`，设计树 `90e3696ac` | `$R/cal_design/`、`$R/cal_design.txt` | txt 为 `55cfc55cd8d8bed5…`（✅ sha256sum） |
| `cal.add1` | `$K/caladd/cellA_glm_add1.json` | `$K/caladd/gen_glm.sh` | `$R/cal_add1_design{,.txt,.FROZEN.txt}` | `6eb09a177e284d5e` / `dfade6b4ff283772` |
| `cal.add2` | `…_add2.json` | `gen_glm2.sh` | `$R/cal_add2_design…` | `f3a7a973…` / `c31de798…` |
| `cal.add3` | `…_add3.json` | `gen_glm3.sh` | `$R/cal_add3_design…` | `9e280a76…` / `af95aaf1…` |
| `cal.add4` | `…_add4.json` | `gen_glm4.sh` | `$R/cal_add4_design…` | `7b96f781…` / `b13dc1f7…` |
| `cal.add5`（D-multi：rung 32/48/64 的长上下文 drain，以及满 64 行的 batch） | `…_add5.json` | `gen_glm5.sh` | `$R/cal_add5_design…` | `e248015e…` / `a0d76905…` |

各个生成器（例如 `gen_glm5.sh`）的步骤相同，都在 g08 主机上用 `perzhang_752_cpu` 跑，nice 19：
1. 用 `$AS/752/caladd/gen_add1.py` 从 JSON 生成 `design/`，`PYTHONPATH` 为设计树 `90e3696ac`。
2. 用 `scripts/compass/plan_v1.py` 生成 `plan.json` 和 `plan.md`，用 `calv2_pw` 律做 rehearsal。
3. 用 `design_txt_add1.py` 生成 `.txt` 文件。seed base 依次为：cal.v2 200-290，add1 500-540，add2 600，add3 700，add4 800-810，add5 900。
4. 用 `reh_add5.py` 在树 `6ebf2a09a` 上出每段报告。

如果目标目录已经存在，生成器会拒绝运行：冻结的设计不会再生成。其他检查：
- **dry run**：`dry_caladd{,p,d,b,e}.sh` 让 CPU 在模拟服务器上跑整个 `cal` 步骤。
- **可识别性**：`check_v1.py`，用法见 §5。

### Cell B：3 个 CAL 记录
`gen_cal_pd_v3.py` 生成 cal1，`v4.py` 生成 cal2，`v5.py` 生成 cal3。输出在 `$SIMR/cal/v3|v4|v5/`。

MANIFEST 的 sha256：
- v3：`8a19f02e…`
- v4：`58eec34d…`
- v5：`48ea2f39…`

`cal_env.sh` 用 `cal_manifest_ok` 校验 MANIFEST。

v5 是 PREREG amendment 4 的 cal3，覆盖 c256 的整个 body 范围，最长 prompt 950k token、body 8.3 MB：
- `ls`：单个增长会话；
- `lsi`：6 个独立的 300k–1M prompt；
- `lb4`：4 个增长会话同时跑；
- `ld64`：64 路流式 decode 加 2 个大会话。

模拟器 dry run：`cal_simdry.sh` 和 `start_simdry*.sh`。`CAL_SIM_MIN=22` 来自 `dry_sim_v5`。

## 5. 校准录制

### 通用门禁
每个记录都要通过以下门禁：
1. **`check_record.py REC $T --al 2.34`**（Cell A）或 **`check_pd.py`**（Cell B）。检查内容：
   - run.json、host key、no-JIT、no-PTL、客户端；
   - engine key = 仿真侧的 key，`dp0.engine.json` 的边界；
   - 每个 forward 行都有 `kda`；
   - MTP 标签：≥ 90 % 的 timed 行带 `d_target_ns`；
   - 接受直方图均值在 2.34 ± 0.05 内。
2. **有效性**（`valid_glm.sh C REAL` / `rec/valid_pd.sh`，输出 `$R/valid/`、`$RB/records/valid/`）：
   - stallscan3 按 `RULE_device_idle.txt` 统计 device-idle 停顿，**有被计入的停顿，记录就无效**，不得用于评分；
   - check_record OK；
   - 0 JIT。
3. **干扰检查**：`neighbours.sh` 监控全部租用 GPU 上的外来 KFD 进程，`contam_mark.py` 为受影响的记录写 `notes/CONTAMINATED.txt`。
4. **NUMA guard**：`numa_quiet.sh`，任一 NUMA 节点繁忙超过 25 % 就拒绝开录。
5. **0-JIT 规则**（用户 2026-12-04）：CAL 记录必须是 0 次 JIT 编译，先预热到 0，再逐段检查。GLM 的 CAL 全部录于这条规则之前，处理办法见下面的 JIT 表。

### Cell A：RUNBOOK 框架（`$K/RUNBOOK.md` §B）
```bash
GP=/share_nfs/yajizhan/gpu-pool/bin/gpool; M=$AS/752/glm
T=/var/tmp/perzhang_compass/tree/6eccd5dd4/ATOM; R=/var/tmp/perzhang_compass/p752/glm
$GP acquire -g 4 -p "GLM-5.3-Flash TP4 compass: calibration record (~45 min)"
eval "$(ssh $NODE bash $M/lease_env.sh $GPUS)"          # 得到 G=<rocm-smi id> 和 U=GPU-<uuid>,...
ssh $NODE "docker run -d --name perzhang_752_glm --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --network host --ipc host --shm-size 64g -e ROCR_VISIBLE_DEVICES=$U \
  -v $HOME:$HOME -v /var/tmp/perzhang_compass:/var/tmp/perzhang_compass \
  -v /var/tmp/perzhang_compass/inputs/cc:/cc:ro -v /share_nfs/models:/share_nfs/models:ro \
  rocm/atom-dev@sha256:ad256a94209d2f58bfa6b0a69c555e0f8aab4fd8b76673c3532258803599099c sleep infinity"
ssh $NODE "nohup docker exec -e G=$G -e T=$T perzhang_752_glm bash $M/glm_gpu.sh precheck cal $R/cal_design.txt > $R/logs/B.log 2>&1 &"
# 日志以 'EXIT OK' 或 'EXIT FAIL at <step>' 结束；之后：docker rm -f；rocm-smi 确认没有遗留进程；gpool release <LEASE> --note ...
```

- **非 g08 节点**：先同步输入，即 `tree/6eccd5dd4`、`$R/store`、`cal_design*`、`acceptance_length`、`memory*`、`inputs/cc`。`calB_lc.sh` 里有现成的 tar 管道。
- **`precheck` 的拒绝条件**：
  - 树的 digest 不是 `7d7bd41e`，或树里缺 ROCR 掩码修复、KDA 记录计数修复、GLM meta-build 修复；
  - 设置了 `OMP_NUM_THREADS` 或 `HIP_VISIBLE_DEVICES`；
  - `ROCR_VISIBLE_DEVICES` 不恰好是 `G` 的 UUID；
  - GPU 上有其他进程；
  - torch 看到的 PCI bus 与租到的不一致。
- **当初的实际做法**：cal.v2 用 `calB_lc.sh`，放在 `$AS/tools/lease_chain.sh` 下自动执行 grant → run → release。
- **addendum 的录法**：用 `$K/caladd/glm_gpu2{,p,d,b,e}.sh precheck caladd{,p,d,b,e} $R/cal_addN_design.txt`。runner 自己设置 `CALD=$R/cal.addN`，拒绝写其他目录。外层是 `t_lease2*q.sh`，带 NUMA guard。
- **录后检查**（CPU）：
  ```bash
  DT=/var/tmp/perzhang_compass/tree/90e3696ac/ATOM
  PYTHONPATH=$DT python3 -P $DT/scripts/compass/check_v1.py <design> <record> --law <law.json> --host <host_laws.json>
  ```
  检查每段的 step 组合是否符合 plan，以及 GPU-bound step 上的可识别性。

| 记录 | 日期 / 节点 / lease | JIT（run.json 的 `aiter_jit_builds`，12-14 复核） | 处理 |
|---|---|---|---|
| `$R/cal`（第一次录） | 11-25 01:27–02:42Z，g23 GPU 0-3，`L304d9a` | `_causal_conv1d_metadata_kernel`、`_triton_gather_kv_b_proj_flat` | **check_record FAIL**，未拟合，保留作排除记录 |
| `$R/cal.v2`（重录） | 11-25 13:48–15:05Z，g52 GPU 0-3，`L81a140`，JIT 库已预热 | `_gluon_fp8_mqa_logits_kernel`（约 0.4 s，step 32 被拖慢 +0.455 s） | 用 `COMPASS_ACCEPT_JIT_BUILDS=1` 拟合（沿用 DSv4.1 c8 的先例）。拟合的 warm cut 去掉 step 0-3 和 step 32，所以这次停顿不进律。**按 12-04 规则，此记录不合格，需要重录** |
| `cal.add1` | 11-28，g53，`L6dd2c1` | 0 | — |
| `cal.add2` | 11-29，g24，`Lfd9fcb`（retake A3） | 0 | A2 因主机争用判为 INVALID，重录 |
| `cal.add3` | g48，`Lc25cff` | 0 | — |
| `cal.add4` | g07，`L972690` | 0 | — |
| `cal.add5` | 11-30，g27 GPU 4-7，`L65dcc7` | 0 | — |

**GPU 代价（Cell A）**：
- 步骤 B 的 CAL 共 171.0 wall-min × 4 GPU：cal.v2 74.5、add1 16.4、add2 3.8、add3 28.0、add4 27.4、add5 21.0 min。
- 加上步骤 A，合计约 **863 GPU-min ≈ 14.4 GPU-h**。
- 白耗的部分：第一次录的 cal 用掉 74.4 serve-min，A2 用掉 3.8 min。
- 7 个目标记录另计，每个 1800 s 客户端时间，墙钟 34–160 min，按 ×4 GPU 计。
- 只重录 CAL 的话，计划约 171 wall-min × 4 ≈ **11.4 GPU-h**，再加启动开销。冷启动的 JIT 最长约 25 min。

### Cell B（整节点）
入口链：`cal_queue.sh`（在 VM 上 nohup 运行）→ `lease_chain.sh -g 8` → `cal_lc.sh` → `cal_node.sh RUN_ID`（加 `--dry` 只打印命令）。
- `cal_node.sh` 就是 record kit v6 的 `rec_node6.sh`，只把客户端换成冻结设计的 `cal_in.sh` / `cal_lanes.sh`，客户端放在 `-prom` collector 内。
- 其余流程照旧：precheck（整节点空闲、NUMA guard、镜像、模型、树、venv、8 个 HCA）→ 容器 `perzhang_cellb_glm_cal` → `deploy.sh record` → 预发检查（KDA slot 注册，P→D ping）→ 客户端 → `cal_check.py`。
- 退出码：0 OK / 10 已录但检查失败 / 1 失败 / 5 拒绝。

| 记录 | 日期 / 节点 / lease / 设计 | JIT（12-14 复核） | 处理 |
|---|---|---|---|
| `$RB/cal/cal1` | 11-30，g48，`Ld6a69d`，v3 | P 与 D：`_triton_gather_kv_b_proj_flat` | `ACCEPT_JIT`。P 的 step 128/130（在 dl16 里）排除：P 的 host 拟合去掉 dl16 的导出，link 拟合用 `--exclude-steps` |
| `$RB/cal/cal2` | 12-01，g24，`La86e00`，v4 | `_triton_gather_kv_b_proj_flat`、`merge_attn_states_kernel` | 同上，排除 P step 238/285（`JIT="cal2:238,285"`） |
| `$RB/cal/cal3` | 12-02，g27，`L480ef7`，v5 | 0 | — |

- 有效性文件：`$SIMR/cal/val/VALIDITY_cal{1,2,3}.txt`。
- **GPU 代价（Cell B 增量）**：109.4 wall-min × 8 GPU ≈ **14.6 GPU-h**（smoke 19.9、cal1 58.9、cal2 9.7、cal3 20.9）。另有 CPU 拟合 5.1 min。
- 按 12-04 规则，cal1 和 cal2 都要重录。

## 6. 拟合

拟合的通用参数（`fit steps --backend step-linear --form history --model …`、`fit host`、store 的用法）见 main 上的 `calib/README.md` 和 SKILL.md。GLM 有两个特点：
- `--model $MODEL` 打开 5 个 KDA prefill 列（34 个 KDA 层）和 MoE 路由（288，top-8）。
- draft 律（MTP：prefill、decode rung、`propose`、`draft_kv`）不带 KDA 列，由 main 上的 `tests/compass/test_step_linear_kda_mtp.py` 固定。

### Cell A：律 `calv2a12345_dmM0tqS2k`
全部开关都在 main 上：`COMPASS_FIT_DRAFT_MIDDLE`、`FIT_PREFILL_SHORT`、`FIT_PROPOSE_QUERY_CACHED`、`FIT_PROPOSE_TOKENS`、`FIT_PADDED`、`FIT_DECODE_SHARED`、`FIT_GRADED_ONLY`、`PREFILL_LABEL`、`PREFILL_WAITS_PREVIOUS`、`DECODE_QUEUED`、`ACCEPT_JIT_BUILDS`。

```bash
# 在 CPU 容器里运行（本地脚本：$K/caladd/fit_add5.sh -> fit_add1.sh，RECS 为下列 6 个记录）
OUTROOT=$R/caladd5/laws bash $K/caladd/fit_add5.sh calv2a12345_dmM0tqS2k 6ebf2a09a \
  COMPASS_FIT_DRAFT_MIDDLE=1 COMPASS_FIT_PREFILL_SHORT=2048 COMPASS_FIT_PROPOSE_QUERY_CACHED=1 COMPASS_FIT_PROPOSE_TOKENS=1
# 脚本内容等价于：
T=/var/tmp/perzhang_compass/tree/6ebf2a09a/ATOM; L=$R/caladd5/laws/calv2a12345_dmM0tqS2k; SS=$R/caladd5/laws/store_calv2a12345_dmM0tqS2k
RECS=($R/cal.v2 $R/cal.add1 $R/cal.add2 $R/cal.add3 $R/cal.add4 $R/cal.add5)
# SS = 复制 $R/store，去掉 step_linear_law 和 host_laws
# CR = 每个 $c/*/*/artifacts/client_run.json 各加一个 "--client-run $c/real <json>"
unset ${!COMPASS_*}
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1 COMPASS_FIT_PADDED=1 \
  COMPASS_FIT_DECODE_SHARED=moe_tokens COMPASS_PREFILL_WAITS_PREVIOUS=1 \
  COMPASS_FIT_DRAFT_MIDDLE=1 COMPASS_FIT_PREFILL_SHORT=2048 COMPASS_FIT_PROPOSE_QUERY_CACHED=1 COMPASS_FIT_PROPOSE_TOKENS=1
$T/scripts/compass/compass fit steps --backend step-linear --form history --model $MODEL "${RECS[@]/%//real}" "${CR[@]}" --store $SS --out $L/steps
COMPASS_DECODE_QUEUED=1 $T/scripts/compass/compass fit host "${RECS[@]/%//real}" "${CR[@]}" --store $SS --out $L/host
# law.json = steps/step_linear_law.json 的 ['params']；token 取自日志里的 "published … as TOKEN"
```

- **预期输出**：`$L/DONE` 为 "steps rc=0 host rc=0 81 s tokens dd1b1cb6c138 1e5329554a01"（step 73.6 s + host 5.8 s）。
- **当初产物的 sha256**：`law.json` 为 `dd566dcf42d6202c…`（✅ 12-14 sha256sum），`host_laws.json` 为 `515c0282864a…`。
- **符号链接**：`$R/laws/calv2a12345_dmM0tqS2k` 指向 `caladd5/laws/calv2a12345_dmM0tqS2k`。
- `ACCEPT_JIT_BUILDS=1` 只是为了接纳 cal.v2 的那一次 JIT。cal.v2 按 0-JIT 规则重录之后，应该去掉这个开关。
- ⚠ 本次没有重跑，所以不能保证 law.json 逐字节相同（律里可能写有路径）。可以期望的是 token 相同。

### Cell B：配置 `glmBcal3`
步骤 1、4、5 的命令行写在 `$KB/cellb_glm_sim/` 的脚本头里。

1. **每侧的 step 律**：`prep_laws.sh` 调用 `prep_laws.py`，把 Cell A 的 `calv2a12345_dmM0tqS2k` 按 P 和 D 分别 re-key，写出 `$SIMR/laws/law_{P,D}.json`，里面带 host 律和 ASSUMED memory 读数。store 用 Cell A 的。
2. **link**：
   ```bash
   cal_link_fit.py $RB/cal/cal1 $SIMR/cal/fit/glmB-cal1-link.json --exclude-steps 128 130
   ```
   树 `e280e6ebe`，开关为 `slot_bandwidth_bytes_per_s`。结果：0.708 ms，block 6.998 GB/s，slot 19.06 GB/s。文件 sha256 `5ffb8380…`。
   命令行按脚本头的用法写出；当初的实际命令没有日志，排除的 step 与 link JSON 的 notes 和 `fit/link_fit.txt`（5095 个传输、3384 个 solo）一致。
3. **host**：`fit_host_cal.sh`，在 cal1 上每侧跑 `compass fit host`。
   - 环境同 Cell A 的 host 拟合，外加 `COMPASS_DECODE_QUEUED=1`。
   - 输出 `$SIMR/cal/fit/host_{P,D}/`。
   - `kv_write_req_s` = 0.000368 s，取 P t_receipt − D t_send 的中位数。
   - `router_s` 取下限（PREREG 预先规定）。
4. **候选 2**：`build_cal_laws.py`，ADOPT "D"，后缀 2。
   - `law_P_cal2.json` = Cell A 的 host + `kv_write_req_s` 0.368 ms，sha256 `561a52a7…`；
   - `law_D_cal2.json` = CAL 拟合的 D host；
   - ⚠ 这两个文件当初的确切调用参数没有在日志里找到，是根据脚本头和 `ADOPTION.txt` 推断的。
5. **amendment 5**：
   ```bash
   JIT="cal1:128,130 cal2:238,285 cal3:" python3 amend5.py fit $SIMR/cal/amend4/amend5_fit.json
   ```
   在 CPU 容器里运行，`PYTHONPATH` 为树 `3c2e3a189` 加上 kit 目录。结果是分段线性的 D `http_intake`：
   - 空闲 1.3573 ms，fixed 0.7763 ms；
   - knot 2,278,932 B 以下 14.281 ns/B，以上 7.618 ns/B；
   - 拟合的 body 范围 747..8,731,528 B。
6. **候选 3**：`python3 build_cal3_laws.py` 在主机上运行，用上面的 intake 替换 `law_D_cal2.json` 里的 intake，得到 `law_D_cal3.json`（sha256 `2c062ab4…`）。P 不变。
- re-key 到 #4421/#4435 的落地版本：digest `ced8cfb678b0`。
  - 原件 `/var/tmp/perzhang_land/nr4421` 已于 12-04 清理。
  - 副本在 g08 `/var/tmp/perzhang_rl791/glm/inputs/nr4421/`：
    - `stores/calv2a12345_dmM0tqS2k-ced8/store`：step `564c52a5e9aa`，host `6066dafa4c9e`，memory `aba2bfae7593`；
    - `laws_b_ced8/law_P_cal2.json`（`81c9999e…`）、`laws_b_ced8/law_D_cal3.json`（`47bbc459…`）。
- **main tip `18c659185b` 要再 re-key 一次**（`scripts/compass/pair/rekey.py`，在 main 上）：从 `48750c59f` 到 tip，有 703 个非 compass 的 atom 文件变了，atom digest 已经不同。⚠ 这一步还没有做过，也没有验证过。

## 7. 选定

规则是 #739：先过门禁（VIF ≤ 10，G ≤ 1 % / 2 %），再看 CAL LOSO，最后选改动最少的；只在 CAL 数据上拟合和选择，目标记录只做验证；规则预先登记（PREREG），并用 sha 冻结。

### Cell A
- **规则**：`$K/caladd/PREREG_RULE_decform2.txt`，sha256 `03363001e70ac1fc…`，冻结于 2026-11-30T07:45:02Z。候选 P = 在 cal.v2 + add1..5（23 段）上直接重拟合 6 个记录。
- **门禁与 LOSO**（产物在 `$R/caladd5/{decgate.out, gate/c739_P.out, loso/}`，工具 `lane_gate5.sh`、`decgate5.py`、`loso_glm5.sh`、`loso_boot3.py`）：
  - prefill 门禁通过：base 行 VIF ≤ 3.18，G 0.216 %；
  - decode 门禁通过：VIF 最大 7.30；
  - LOSO：decode −1.98 pt [−3.21, +0.47]，prefill +0.02 [−0.27, +0.19]。
- **准则 (iii) 未通过**：D-m56 +1.11、cal.v2 D-v1 +1.06、D-v3low +1.005 pt，阈值是 1.0 pt。
- **owner 裁决**：2026-11-30 约 11:0xZ，「c64接受P」。所以 P 是按 owner 裁决采纳的，不是严格按规则通过的。
- **历史**：11-29 曾把 `calv2a1_dmM0tqS2k` 记为最终律，后来先后被 `calv2a123_dmM0tqS2k` 和 `calv2a12345_dmM0tqS2k` 取代。

### Cell B
规则文件：`$KB/cellb_glm_sim/PREREG_cellb_cal.txt`，369 行，当前 sha256 `52ec93f5c6f29f01…`；基础版冻结于 11-30T15:54Z，之后有 amendment 1–7。

- **amendment 1**（cal1）：
  - link **采纳**：11/11 段的 LOSO 不差于 w1 link；
  - D host **采纳**：LOSO 中位数 5.43 %，旧值 6.32 %；
  - P host **不采纳**：relay 项没过门禁。
  - 结果是候选 2：`glmBcal2`。它有 receive-pricing 缺陷，c256 一度为 −12.9。
- **amendment 3**：relay **不采纳**（只有 8/14 段在 50 % 内，要求 11 段）。
- **amendment 4**：cal3 的样本外测试失败（I1 +45.4 %），什么都没采纳。
- **amendment 5**（当时的 PREREG sha `cea782a0…`）：
  - intake **采纳**：G1–G4 全过，LOSO 19/19 ≤ 50 %，中位数 12.7 %；留出的 cal1 为 14.7 %，cal2 为 15.5 %；
  - relay **不采纳**：G3 14/19，G4 的 cal2 为 51 %；
  - off-identity 检查：`glmBa5off` c8 s0 与 `glmBcal2_s0` 相同（客户端指标、代价和 uuid 掩码后的 step 都一致）。
  - 结果是**候选 3 = `glmBcal3`**。
- **amendment 6 和 7**：i3xC 移植、客户端 dispatch，两者都没过 CAL 验收，没有采纳。
- **定稿依据**：jgong5/ATOM#4435 的 merge message 写的是 `glmBcal3`。

## 8. 仿真与验证

### 评分规则
- **误差的定义**：按 #823，误差 = sim 的 seed 均值 / mean(VALID reals) − 1，评分指标为 TTFT P90、TPOT P90、thr/GPU。
  - P50 和命中率只展示，不评分；
  - 无效（stalled）的 real 不参与评分。
- **阈值**：owner 11-29 定为 10 %。
- **seed 数**：#823 规定 c1/c8 用 3 个，c ≥ 32 用 6 个。⚠ Cell B 按自己的 PREREG，所有点都只用 seed 0–2。
- **追加 real**：要事先承诺。owner 12-02 对 c64 说「同意，c64 再录 2-3 次真跑…」，对 c256 说「继续」。

### Cell A
在 CPU 容器里运行，脚本都是本地的：
```bash
source $K/env_glm.sh
# 单个点：$K/tools/sim_one_glm.sh NAME C SEED TREE，内容等价于：
COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HARNESS_SEND_ORDER_SEED=$sd \
  $T/scripts/compass/compass run --step-linear $L/law.json --host-laws $L/host/host_laws.json --device mi355x --ptl disabled \
  --store $SS --out $O -- "${GLM_ARGS[@]}"
HARNESS_PYTHON=$SIM_PY $T/scripts/compass/client.sh $O --agentx --concurrency $C --duration 1800 --stop
# c256：$K/highc/sim_glm_hc.sh NAME 256 SEED 6ebf2a09a 3                    （--warmup-per-lane 3）
# c512：$K/highc/sim_glm_hcg.sh NAME 512 SEED 6ebf2a09a 1 3600              （--warmup-per-lane 1，py_grace.sh 设 grace 3600 s）
```
任务清单见 `$K/highc/jobs_a12345.txt`。

评分：
- 单个 real：`$K/tools/grade_glm.sh`，调用 `scripts/compass/one_real.py`（main 上有）。
- 多个 real 取均值：`$AS/hand06/grade_glm_in.sh`，调用 `$AS/qwen38/cpu1127/q38_grade.py C REALS NAME`，`PYTHONPATH` 为树 `a6a33bf02`。
- 汇总表：`$AS/752/dash/1130_glm_qwen/build/gq.py`（`build_dash_gq.sh`）。

| c | VALID reals | seeds | TTFT P90 | TPOT P90 | thr/GPU | real / sim 墙钟（min） |
|---|---|--:|--:|--:|--:|--:|
| 1 | real1-3 | 3 | +0.6 | −3.9 | +0.5 | 33.9 / 3.8 |
| 8 | real1-2 | 3 | +1.8 | −1.2 | −0.6 | 34.5 / 5.6 |
| 32 | real1-3 | 6 | −6.6 | −5.3 | +0.6 | 40.2 / 6.3 |
| 64 | real1-9（12-02 事先承诺的追加） | 12 | −5.6 | −3.1 | +0.9 | 70.9 / 7.0 |
| 128 | real1-2 | 6 | +3.8 | −6.7 | −0.5 | 159.1 / 7.0 |
| 256（`_w3`） | real1-2 | 6 | −0.6 | +5.9 | −0.7 | 126.0 / 7.5 |
| 512（`_w1g3600`） | real1-2 | 5（缺 s1） | +9.1 | −1.9 | +7.9 | 132.3 / 10.0 |

数据来自 `graded_glmA.txt`（2026-12-02 11:24Z）。仿真加速 6–23×。命中率误差在 ±1.8 pt 内；c512 的 uncached 为 +9.2 %，只展示。

### Cell B
在 CPU 容器里运行，脚本都是本地的：
```bash
# $KB/cellb_glm_sim/sim_cellb2.sh NAME C SEED（WARMN 可选），任务清单在 jobs_cal3.txt：
T=$SIMR/tree/45d500256/ATOM LINK=$SIMR/cal/fit/glmB-cal1-link.json LP=$SIMR/laws/law_P_cal2.json LD=$SIMR/laws/law_D_cal3.json
export COMPASS_PREFILL_WAITS_PREVIOUS=1 COMPASS_HARNESS_SEND_ORDER_SEED=$sd OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
$T/scripts/compass/deploy.sh $DEP run --kv-over-network --network $LINK \
  --step-linear $LP --step-linear $LD --host-laws $LP --host-laws $LD "${PLAT[@]}" --store $SS \
  --prefill -- "${P_SIM_ARGS[@]}" --decode -- "${D_SIM_ARGS[@]}" --router -- "${ROUTER_SIM[@]}"
$T/scripts/compass/client.sh $DEP --agentx --concurrency $C --duration 1800 "${WARM[@]}" --stop
```
- warmup：c ≤ 128 默认每 lane 10 次；c256 为 `--warmup-per-lane 3`；c512 为 `--warmup-per-lane 1`，grace 3600 s。
- c128 用 `glmBcal3w5`（`WARMN=5`），对应真机 c128 的 warmup 5。
- 评分：`grade_cellb2.py SPEC NAME`，`PYTHONPATH` 为 `<tree>:<tree>/scripts/compass:<kit>`。

| c | VALID reals | seeds | TTFT P90 | TPOT P90 | thr/GPU | real / sim 墙钟（min） |
|---|---|--:|--:|--:|--:|--:|
| 1 | real1 | 3 | −3.1 | −0.1 | +0.4 | 33.9 / 6.3 |
| 8 | real1 | 3 | −2.9 | +0.6 | +0.3 | 35.6 / 8.9 |
| 32 | real1 | 3 | −1.0 | +2.3 | −1.7 | 39.6 / 11.9 |
| 64 | real2（real1 无效：JIT 加干扰） | 3 | +2.7 | −0.2 | −2.2 | 98.0 / 11.6 |
| 128（w5） | real1 | 3 | −2.4 | −2.6 | +1.9 | 104.6 / 12.9 |
| 256 | real1-4（12-02 事先承诺的追加） | 3 | −6.2 | −6.2 | −1.8 | 125.9 / 20.6 |
| 512 | real1 | 3 | +0.1 | +8.0 | −0.1 | 132.1 / 21.5 |

数据来自 `graded_glmB.txt`（2026-12-02 21:28Z），共 21 个仿真，intake 拒绝 0 次。

## 9. 数据与工具位置

| 项 | 路径 / 分支 | 核查 |
|---|---|---|
| 通用流程文档 | main `18c659185b`：`scripts/compass/calib/README.md`、`.claude/skills/compass-calibration/SKILL.md`、`atom/compass/design/07_calibration_toolchain.md` | ✅ `git ls-tree 18c659185b` |
| 落地 commit | `48750c59f`（#4435，12-03）；`0e09baf95`（Qwen #4357） | ✅ `git cat-file` + `merge-base --is-ancestor … 18c659185b` |
| 拟合 / 仿真代码 | `6ebf2a09a`、`a6a33bf02`、`e83b2308b`、`c0eb3f179`、`f469bbfc4`、`e280e6ebe`、`3c2e3a189`、`45d500256`：**都在 main** | ✅ 同上 |
| 录制树 | `6eccd5dd4`：**只在分支** `jgong5 pit2/752-glm`；g08 有快照 `tree/6eccd5dd4` | ✅ `git branch -r --contains`；`.compass-commit` |
| 设计树 | `90e3696ac`：**只在分支** `jgong5 pit2/752-glm-design-v1`（另有 `7dcd8e7f1` = `pit2/752-glm-design`）；main 上等价的是 `0851ff9ff8` | ✅ `git branch -r --contains` |
| 旧的 host-wait 分支 | `1ae03dae6` = `pit2/752-glm-mw`，已被 main 上 `a6a33bf02` 的 `COMPASS_PREFILL_WAITS_PREVIOUS` 取代 | ✅ |
| amendment 6/7、F1 的树 | `65a19e2a5`、`6794896c7`、`ef5553d8e`：**只在 g08 本地**，远端没有 | ✅ `git cat-file` 找不到；g08 `$SIMR/tree/` 下有快照 |
| main 上的工具 | `check_v1.py`、`one_real.py`、`rdma_link.py`、`plan_v1.py`、`design_trace.py`、`pair/rekey.py`、`deploy.sh`、`client.sh` | ✅ `git ls-tree` |
| 本地工具（他人不可读） | `check_record.py`、`valid_glm.sh`、`stallscan3.py`、`valcal.py`、`q38_grade.py`、`gq.py`、`glm_gpu*.sh`、`gen_glm*.sh`、`fit_add*.sh`、`sim_*`、`grade_*`、`cal_*`、`amend*.py`、`build_cal*_laws.py`、`prep_laws.py` | ✅ `ls`。⚠ 只在 `$AS/…` 下 |
| 通用租用 / 有效性工具 | `lease_chain.sh`、`hold_guard.sh`、`RULE_device_idle.txt`：LLM-Booster `compass/handover/tools`（#835 的 commit 53cf119） | ⚠ 未核实（只读到 #835 的正文，没有 checkout 那个 commit） |
| 镜像 | `rocm/atom-dev@sha256:ad256a94…` | ✅ g08 `docker images --digests` |
| 权重 | `/share_nfs/models/zai-org/GLM-5.3-Flash` | ✅ `ls`；`config.json` sha256 已在 g08 核对 |
| Cell A 的 CAL 记录 | g08 `$R/cal`（排除）、`$R/cal.v2`、`$R/cal.add1..5`（add1..5 带 `VALIDITY.txt`） | ✅ ssh `ls`；JIT 列表 12-14 复核 |
| Cell A 的设计 | g08 `$R/cal_design{,.txt}`、`$R/cal_add{1..5}_design{,.txt,.FROZEN.txt}`；JSON 在 `$K/cellA_glm.json`、`$K/caladd/cellA_glm_add{1..5}.json` | ✅ `cal_design.txt` sha256 为 `55cfc55c…`；其余 sha 取自生成日志 |
| Cell A 的律 | g08 `$R/caladd5/laws/calv2a12345_dmM0tqS2k`（`law.json` `dd566dcf…`，`host_laws.json` `515c0282…`）；store `store_calv2a12345_dmM0tqS2k` | ✅ sha256sum；`DONE`、`env.txt` |
| Cell A 的选定证据 | `$R/caladd5/{decgate.out,gate/c739_P.out,loso/}`；`$K/caladd/PREREG_RULE_decform2.txt` | ✅ ls；sha256 与 `.sha256` 文件一致 |
| Cell A 的读数 | `$R/memory.ok`（`7c11eda1d031`）、`$R/acceptance_length`（2.34）、`$R/smoke_c8`（327384 blocks） | ✅ ssh `cat` / `grep` |
| Cell A 的目标 real 和仿真 | `$R/a_c{1..512}/real*`、`…/calv2a12345_dmM0tqS2k_s*`、`$R/highc/a_c{256,512}/…` | ✅ ls |
| Cell B 的 CAL 记录 | g08 `$RB/cal/cal{1,2,3}`（带 `-prom`、ORIGIN、VALIDITY） | ✅ ls；JIT 列表 12-14 复核 |
| Cell B 的设计 | g08 `$SIMR/cal/v3,v4,v5`（MANIFEST `8a19f02e…`、`58eec34d…`、`48ea2f39…`） | ✅ sha256sum |
| Cell B 的律和 link | `$SIMR/laws/law_P_cal2.json`（`561a52a7…`）、`law_D_cal3.json`（`2c062ab4…`）；`$SIMR/cal/fit/glmB-cal1-link.json`（`5ffb8380…`）；`ADOPTION*.txt`；`cal/amend4/amend5_fit.json` | ✅ sha256sum |
| Cell B 的规则 | `$KB/cellb_glm_sim/PREREG_cellb_cal.txt`（`52ec93f5…`） | ✅ sha256sum |
| Cell B 的目标 real 和仿真 | `$RB/records/a_c*/real*`、`$RB/records/valid/`；`$SIMR/runs/c*/glmBcal3*_s0-2` | ✅ ls |
| re-key 到落地版的律 | g08 `/var/tmp/perzhang_rl791/glm/inputs/nr4421/`（原件 `/var/tmp/perzhang_land/nr4421` 已删） | ✅ ls、sha256sum |
| 评分表和仪表盘 | `$AS/752/dash/1130_glm_qwen/build/graded_glm{A,B}.txt`；仪表盘见 §0 | ✅ 读取；`curl` HTTP 200 |
| CPU 容器 `perzhang_752_cpu` | g08 | ⚠ 未运行（12-14 `docker ps` 里没有） |
| main tip 上的 re-key | `scripts/compass/pair/rekey.py` | ⚠ 未核实（硬规则禁止运行） |
| mi308 主机 | — | 不涉及：GLM 没有在 308 上跑过，也没有查 |

## 10. 已知局限与未闭环

1. **kit 只在本地**：作者的 home 是 drwxr-x---，其他人读不到上面列出的本地脚本，GLM 的设计 JSON 也不在 main 上。要让别人复现，得先把 kit 打包，或者把工具合入仓库。
2. **0-JIT 规则（12-04）**：Cell A 的 `cal.v2` 有 1 次 JIT，Cell B 的 cal1 和 cal2 也有 JIT，当初都是用 `ACCEPT_JIT` 加排除 step 处理的。按现行规则，这三个记录都要重录，然后重拟合。
3. **main tip 的 digest**：`18c659185b` 的 atom digest 与 `7d7bd41e` 和 `ced8cfb678b0` 都不同，要用 `pair/rekey.py` 再 re-key。在 tip 上跑仿真的精度没有验证过。
4. **Cell A 的选定靠 owner 裁决**：P 没过准则 (iii)，超阈值的幅度在 0.005–0.11 pt。11-30 的「c64接受P」是 owner 裁决，不是规则通过。
5. **Cell A 的点位细节**：
   - c512 只有 5 个 seed（缺 s1），TTFT P90 +9.1、thr +7.9，离阈值近；
   - c64 的 seed 区间宽，为 [−17.8, +7.0]；
   - padded 和满 rung decode 之间约 13–17 ms 的差距由 `COMPASS_FIT_PADDED` 吸收。
6. **Cell B 的模型假设**：
   - memory 读数是 ASSUMED；
   - `router_s` 取下限；
   - relay 项没有采纳；
   - D 侧 rung > 64 的值沿用 rung 64；
   - 只用 3 个 seed；
   - c1–c32、c128、c512 都只有 1 个 VALID real；c64 只用 real2；c128 的 warmup 是 5，与其他点不同；
   - amendment 6/7（启动突发时的 intake 顺序）没过验收，这个问题仍然开着。
7. **部署层面**：
   - ROCm/ATOM#3779 仍是 draft，#3120 仍 OPEN，recipe 和 CI 原生精度都还是 bf16 KV。fp8 KV 在这个模型上的正确性，只用 probe 的通顺回复和接受长度检查过。
   - 镜像 `nightly_202611151511` 已经旧了，新镜像改变 stack 键，读数需要重测。
8. **#823 没更新**：GLM 行还是旧律，c64 −12.1，6/7。
9. **`build_cal_laws.py` 的调用参数是推断的**，见 §6 第 4 步。
10. **4 个 open PR 对校准 recipe 的影响**（jgong5/ATOM，作者 PerryZhang01，12-14 均 OPEN）：
    - **#4780**（`task-4779` → `task-4755`）：**影响 Cell B**。kpool 尾部（98,304 B）改为随 state slot 一起传，非 DCP 的 index page 改为分段传；compass 的 `_transferred_slot` 也给这个尾部计价。合入后，Cell B 的真机记录和 link 律描述的都是修复前的传输方式，需要重录 CAL 和目标，或至少重新验证。
    - **#4770**（`task-4769` → feature）：KDA 混合模型在 DEP4 下的 prefill TBO（`--enable-tbo`），校准的两个配置都不用。但它改动 ATOM 模型代码，会改变 atom digest，律需要 re-key，系数不变。
    - **#4757**（`task-4755` → `task-4724`）：DCP 下的 MTP3，`eagle_proposer` 的改动只在 DCP 下生效，校准配置不受影响。digest 会变，需要 re-key。
    - **#4725**（`task-4724` → feature）：GLM TP4 的 DCP。校准配置不用 DCP；compass 侧的改动只在 step-roofline 的 modules 里，不碰 step-linear 律。但它改动 ATOM 模型代码，digest 会变，需要 re-key。

## 附：来源

- **Issue（wuhuikx/LLM-Booster）**：
  - #752：总任务；
  - #739：选定规则；
  - #823：评分表，12-09 版，GLM 部分过时；
  - #824：问题、原因与解决，12-09；
  - #825：GLM 两个 Cell 的说明，12-01 版，Cell B 仍是 `glmBcal2`；
  - #835：Kimi 交接及工具，12-02；
  - #769：结案评论，12-07；
  - #799：DSv4.1 的复现格式，作为写法参照。
- **PR**：
  - jgong5/ATOM：#4421（`wip/752-glm` = `45d500256`）、#4435（→ `48750c59f`）、#4357（→ `0e09baf95`），以及 open 的 #4725、#4757、#4770、#4780；
  - ROCm/ATOM：#3120、#3779。
- **owner 裁决**：
  - 11-29：GLM 的阈值是 10 %；
  - 11-30：「c64接受P」；
  - 12-02：c64 追加真跑「同意，c64 再录 2-3 次真跑…」、c256「继续」；
  - 12-04：CAL 必须 0 JIT。
  - 决策记录在 `$AS/decisions_1127.md`。
- **文件**：
  - `$AS/752/glm/RUNBOOK.md`、`env_glm.sh`、`calB_lc.sh`、`caladd/*`、`highc/*`、`tools/*`；
  - `$AS/752/cellb_glm/{env_cellb_glm.sh,rec/*}`、`$AS/752/cellb_glm_sim/{env_sim.sh,ASSUMPTIONS.txt,PREREG_cellb_cal.txt,sim_cellb2.sh,jobs_cal3.txt,grade_cellb2.py,cal/*}`；
  - `$AS/752/fix1126/prework/glmqwen/PREWORK_glmqwen.md`（GPU 代价）、作者的看板生成目录 `hub1204_ov`（Cell B 代价）、`$AS/rl791/glm/LOG.md`（nr4421 副本）；
  - g08 上 `$R`、`$RB`、`$SIMR` 的 DONE、env.txt、VALIDITY、ADOPTION 等文件。
- **来源冲突及采用哪一条**：
  - #823（12-09）写 `calv2a123_dmM0tqS2k`，6/7，c64 −12.1；#825（12-01）写 `calv2a12345`，6/7，c64 −11.6，Cell B 为 `glmBcal2`；#835（12-02）写 Cell A c64 −11.6 未闭环，Cell B c256 −12.9。
  - 更新的来源都指向两个 Cell 7/7、Cell B 定为候选 3：#824（12-09）、#769 的结案评论（12-07）、owner 12-02 的追加 real 裁决、#4435 的 merge（12-03，写明 `glmBcal3`）、`graded_glm{A,B}.txt`（12-02）。
  - 本文以这些较新的来源为准。#823 的 GLM 行属于没有同步更新，不是更新的裁决。
