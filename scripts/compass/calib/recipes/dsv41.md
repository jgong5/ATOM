# DeepSeek-V4.1-Flash · Compass 校准复现 recipe（2026-12-14）

> 路径约定：`$AS` 指作者在 pit2 共享 `/home` 下的 `agent_scratch` 目录（组外读不到），`/var/tmp/...` 默认在 g08 上。详见 [README.md](README.md)。

本文给出 DeepSeek-V4.1-Flash 在 MI355X（pit2）上各 Cell 最终 law 的复现方法，分三条路径，顺序如下：

1. **重拟合（Re-fit）**：用现有的 CAL 真机记录重建最终 law，只用 CPU。见第 6 节，选律见第 7 节。
2. **重录（Re-record）**：在 GPU 上重录 CAL。见第 2–5 节。
3. **验证（Validate）**：仿真对目标真跑评分。见第 8 节。

另外几节：
- 位置与核实状态集中在第 9 节，做不到或没做过的事集中在第 10 节。
- 通用流程不重复，按主线文档做（jgong5/ATOM `feature/atomcompass_new`，tip `18c659185b`）：
  - `scripts/compass/calib/README.md`
  - `.claude/skills/compass-calibration/SKILL.md`
  - `atom/compass/design/07_calibration_toolchain.md`
- 本文只写这条模型线特有的配置、命令、数据和裁定。

约定：
- 「主线」= jgong5/ATOM `feature/atomcompass_new`。
- 「仅分支」= 只在 jgong5 的 wip/pit2 分支上。
- 「仅本地」= 只在 pit2-vm `$AS/` 下。这个 home 目录权限为 `drwxr-x---`，其他用户读不到，需要时请找 Perry 拷贝，或先入库。
- g08 上 `/var/tmp/perzhang_*` 的数据目录对其他用户可读（`drwxrwxr-x`）。
- `C=/var/tmp/perzhang_compass/p752/cellA2`、`R2=/var/tmp/perzhang_compass/p752/depa2`、`CB=/var/tmp/perzhang_cellb2`，都在 pit2-p03-g08 上。

## 0. 速览

| Cell | 部署 | 最终 law / 配置 | tokens（录制树摘要 7d7bd41e 下） | 仿真开关 | 代码基准 | 精度（#823） |
|---|---|---|---|---|---|---|
| Cell A v2 D 配置 | DPA4：TP4 DPA4，MoE TP4，不开 EP，fp8 KV，DSpark 5（4 卡） | `hcT6PF_hkbc`（owner 11-26） | step `dcef599e3ea7`、host `480610071d0b` | `COMPASS_PREFILL_PHASE_MAX=1` | 11-29 随 #4292 合入主线 `09121af34`；重新登记后的 tokens `d3aa574c73be 27320be49601`（摘要 181ef317aaf4） | 7 个并发全部在 10% 以内；超 5% 的两格：c64 TPOT P90 +5.01、c256 TPOT P90 −5.7 |
| Cell A v2 P 配置 | DEPA2：TP2 DPA2 + EP2（MoRI），fp8 KV（2 卡） | `de2PbPMf1PLFBL_hkb`（PLF+BL，owner 11-28；law 参数即 `de2PbPMf1_hkb`） | step `1ef15307edea`、host `a5c20afd8f67` | `COMPASS_PREFILL_PHASE_MAX=1 COMPASS_HARNESS_CONN_POOL=1 COMPASS_HARNESS_SEND_ORDER=aiperf COMPASS_TOKENIZER_BATCH_LONGEST=1` | 752/dev `ce8c29f13` → 主线 `09121af34`；重新登记后 `cdad87b5af63 8235d050383b` | 全部在 10% 以内；超 5% 的有 c128 三项（−8.5 / −9.3 / +5.5）和 c512 TPOT P90 +6.5 |
| Cell B 1P1D | P = DEPA2（GPU 4,5），D = DPA4 + mns 128（GPU 0–3），Mooncake Store（6 卡） | **IRSW4**：law 集 `v2gA_h0bsq_r3kpsC` + IRSW4 环境（owner 12-06）；12-08 起按 IRSW4-R 评分 | `.laws` 顺序为 P step、D step、P host、D host：`1ef15307edea 9d1144915c99 78e61d86647c 81218f891e9b` | 见 8.1：r3k 基础环境 + `combos/i3xcarsw4.env` 的 `VSW` | `wip/752-irsw4` `7df2238af` → 主线 `4ff46b140`（#4480，12-06）；换键后 `188dc34c0b3a 696b83187c31 57c5cd5bd3de 00fb71323687`（摘要 ced8cfb678b0…） | IRSW4-R：6 点全部在 10% 以内，w1 c16 TTFT P90 +7.2（对三次真跑平均） |
| Cell C 2P2D | 两机，每机按布局 A，各 1P1D | 与 Cell B 相同（只做检验，从不拟合） | 同 Cell B | 同 Cell B（用 `COMPASS_ROUTER_SEED_FROM_ORDER=1`） | 同 Cell B | c2_r3：TTFT P90 **−15.3 ± 1.2**（6 seed），owner 12-06 接受为闭环残差；Store 命名空间问题跟进见 jgong5/ATOM#4514（OPEN） |

- 精度表：https://github.com/wuhuikx/LLM-Booster/issues/823 ；各 law 的拟合与选定：#825；IRSW4 的拟合、复现与 CAL 设计：#799 的三条评论（7450224637、7452110254、7453753263）及 12-08 的评论 7515989651；问题排查：#824。
- **注意 token 是键哈希，不是内容哈希**：DEPA2 与 Cell B 的 P step law 都叫 `1ef15307edea`，但内容不同（Cell B 的 P step law 加了 F2′ 列）。两个 store 不能混用。
- **Cell A v1（DPA4-EP4，bf16 KV，max-num-seqs 64）已被取代**：
  - owner 11-24 决定改为 v2，拆成 DPA4 / DEPA2 两种单机配置。理由是与 Cell B 的 P、D 共用配置与定律，统一用 fp8 KV、block 16。
  - v1 当时的最优 law 是 hkb：c1–c256 平均绝对误差 TTFT P90 4.1%、TPOT P90 2.6%、吞吐 1.5%（#766，#666）。
  - v1 的设计和工具仍在主线：`scripts/compass/calib/cellA_v1.json`、`cellA_v1x.json`、`scripts/compass/DSV41_MI355.md`。注意后者只写了 v1，没有 v2 内容。
  - v1 的数据在 g08 `/var/tmp/perzhang_compass/dsv41-mi355/`。
  - 本文不再展开 v1。

三条路径各自的现状：

| 路径 | DPA4 | DEPA2 | Cell B IRSW4 | Cell C |
|---|---|---|---|---|
| 重拟合（CPU） | 可做。记录在 g08；脚本仅本地；树需要两个本地补丁（第 6.1 节） | 可做，但 PM 重拟合当时是手工组装（第 6.2 节） | **可一条命令重跑，逐字节核对过**（数据包 + `repro_irsw4.sh` / `repro_ext.sh`） | 不拟合 |
| 重录（GPU） | 设计已冻结，脚本仅本地 | 同左 | 录制工具在数据包里；主线 `scripts/compass/pair/calibrate.sh` 只在桩服务上测过，**从未在 GPU 上端到端跑过** | 录制工具仅本地 |
| 验证（CPU 仿真） | 第 8 节命令；表在 #823 | 同左 | 同左 | 同左 |

## 1. 环境

| 项 | 值 | 说明 |
|---|---|---|
| 录制、拟合、合入前仿真的镜像 | `rocm/atom-dev:nightly_202611151511`（g08 image id `ad256a94209d`，aiter `95d211284`） | 所有 CAL 记录、law 拟合和 #823 的仿真都在 atom digest `7d7bd41e…` 的树上，用这个镜像 |
| 合入后主线所需镜像 | `rocm/atom-dev:nightly_202611240650`（g08 image id `bb85c0194fb0`，aiter `82b6b4f19`） | 11-24 之后的主线用旧镜像部署会缺 `aiter.ops.triton.fusions.fused_mixed_sample`（#799 §7）。换键命令中的 stack 串写 `rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7` |
| 模型 | g08 `/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（`config.json` sha256 `8be45ce0…`），容器内只读挂成 `/models/dsv41` | 拷贝时要带上 `encoding/` 目录（depa2 RUNBOOK）。g53 上的拷贝在 `/var/tmp/perzhang_compass/models/...` |
| 负载 | g08 `/var/tmp/perzhang_compass/inputs/cc/traces.jsonl`（1847151435 B，sha256 `29b6a19e751ff523…`），容器内挂成 `/cc/traces.jsonl` | 与数据包里的 `$PKG/inputs/workload/traces.jsonl` 字节相同 |
| CPU 容器（g08） | `perzhang_752_cpu`（Cell A）、`perzhang_cellb2_cpu`（Cell B，挂了 `/var/tmp/perzhang_cellb2` 与 `/home`） | 都是上面那个旧镜像；venv 为 `/var/tmp/perzhang_compass/venv-sim`（仿真）和 `venv-client`（真跑客户端） |
| Python | 拟合 law 用镜像内的 3.12；`fit_loop.py`、`aps_fit.py` 要用 **3.10**（g08 主机 3.10.12） | 3.12 的 `sum()` 用补偿求和，末位会变（相对 ~1e-13），结果不再逐字节一致（#799 §0） |
| 录制节点（历史） | DPA4：cal 在 g52，add1/2/3、addPM、addHit 在 g48；DEPA2：g53；Cell B：cal / hi / caladdps 在 g53，addp 在 g27；Cell C：c2_r4 在 g37+g52 | 节点无特殊要求，但要整机安静（见第 5 节的门） |
| gpool 租约形状 | DPA4：`-g 4`；DEPA2：`-g 2`（smoke / memory），之后的 cal 和目标在**隔离整机** `-g 8` 上只用 2 卡；Cell B：**整机 `-g 8`**；Cell C：`-n 2 -g 8 -t 2h30m` | Cell B 的录制树 0510b4492 带的 Mooncake 把 `ROCR_VISIBLE_DEVICES` 当整数解析，所以 Cell B 必须整机、不设 mask（`$PKG/tools/recording/README_zh.md`）。CPU 仿真和拟合不要租约。录制前先读 gpool 规则（`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`） |

代码树（全部是 jgong5/ATOM 的提交）：

| 用途 | 提交 | 是否在主线 |
|---|---|---|
| Cell A / Cell B CAL 录制树 | `0510b4492`（feature 的快照，digest 7d7bd41e） | 主线 |
| DEPA2 录制与设计树 | `523da05e2`（752/dev） | 主线。设计时另加本地补丁 `calib_indicator_columns.patch`，只影响 plan，不影响 traces |
| DPA4 设计树 TB | `4020b7bd9`（`pit2/752-cellA2`），其中设计代码为 `42c8cc4a5`（`pit2/752-design`、`wip/752-design`） | **仅分支** |
| Cell B addp 录制树 | `96fe994d4`（`pit2/cellb-parkstamp` = 752/dev 523da05e2 + D 侧 park 打点） | **仅分支** |
| DPA4 step law 拟合树 | g08 `$C/diagLC/tree/f161ed24e-pmf/ATOM` = `f161ed24e` + 两个本地补丁：运行侧 PM 补丁 `$AS/752/cellA2/diagLC/patch/history_phase_wait.patch`，拟合侧补丁 `$AS/752/depa2/diagHC/patches/0002-compass-fit-COMPASS_FIT_PREFILL_PHASE_MAX-k-fits-the.patch`（`fit_lc.sh` 文件头：「752/dev f161ed24e + runner PM + fit-side 0002」） | f161ed24e 在主线；两个补丁仅本地。同内容的提交已在主线：`4306108e36`（运行）和 `1c066cd4c7`（拟合），都在 09121af34 / ce8c29f13 之内 |
| DPA4 host law 拟合树 | `f0639c85e`（`pit2/752-a2fit`） | **仅分支**；主线上的等价提交为 `d98bb7323c` |
| DPA4 仿真树 | law 的 `run_env` 写的是 `TREEDIR=$C/diagLC/tree/4b9hc-pm/ATOM`（`4b9c9f229` + tail_peers 补丁 + PM）；#825 写的是 `f161ed24e` + `history_phase_wait` | 两者在 #825 里记为逐步一致；4b9c9f229 和 f161ed24e 都在主线 |
| DEPA2 拟合树 | `f2d202a4e`（752/dev） | 主线 |
| DEPA2 PLF+BL 仿真树 | `a69594a94`（`pit2/752-plfbl`）；#823 说明该表对 `ce8c29f13` 同样成立 | 两者都在主线 |
| Cell B P host / P step 拟合树 | `cd5fd9683` / `07db70f49` | 主线（都是 7df2238af 的祖先） |
| Cell B D 侧两个 law 的拟合树 | `f2d202a4e` | 主线 |
| IRSW4 本身 | `7df2238af`（`wip/752-irsw4`），落地为 `4ff46b14072c`（#4480） | 主线 |
| IRSW4 拟合工具 | `wip/752-irsw4-tools` `4b58367c70` → 4ff46b140 中的 `scripts/compass/fit/dsv41_irsw4/`；**12-11 起改到 `scripts/compass/pair/`**（#4701 等，见 6.3） | 主线 |
| 换键后的 Cell A law 所用合入树 | `09121af34`（#4292，11-29，digest 181ef317aaf4） | 主线 |

快照方式：`git -C ATOM archive --prefix=ATOM/ <sha> | tar -x -C <dir>; echo <sha> > <dir>/ATOM/.compass-commit`，或用主线 `scripts/compass/snapshot.sh`。拟合会把树路径写进 law 的出处，按原路径摆放才能逐字节比较。

## 2. 部署

所有配置的公共参数（owner 11-24 定，#766）：

```
--kv_cache_dtype fp8 --index-cache-dtype fp8 --enable_prefix_caching --block-size 16
--state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
--method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41
--dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
--moe-backend standard --all2all-backend high-throughput
```

- block 16 在 ATOM 里解析为 128。
- 接受长度强制为实测的 3.51。

### 2.1 Cell A v2 DPA4（单机聚合，4 卡）

来源：本地 `$AS/752/cellA2/env_cellA2.sh`（sha256 `c25e11f9…`）的 `args agg`。

```
-tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput --kv_cache_dtype fp8
--index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 32768
--attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16 --state-checkpoint-interval-tokens 8192
--level 3 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64]' --method dspark
--num-speculative-tokens 5 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}'
--spec-decode-acceptance-length 3.51
```

- 不开 EP，`ATOM_DISABLE_MORI_EP` 不设。
- capture 档位里没有 40，这样与 Cell B D 的阶梯一致。带 40 的旧冻结设计和记录已作废，见 `prep/FROZEN.md`。
- 环境变量：`ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000`。
- CAL 录制另用设计 plan 规定的路由环境：`ATOM_DP_SESSION_AFFINITY=1 ATOM_DP_LB_REQ_EQUIV=1000000000`。这两个变量不进 law 的键。
- 设备参数 `P="--device mi355x --ptl disabled"`。
- KV 池：`kv_tokens` 57,050,240（445705 块 × 128）。

### 2.2 Cell A v2 DEPA2（单机聚合，2 卡）

来源：本地 `$AS/752/depa2/env_depa2.sh`（sha256 `5661a997…`，与 `FROZEN.md` 记录的一致）。

```
-tp 2 --enable-dp-attention --enable-expert-parallel --moe-backend standard --all2all-backend high-throughput
--kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85 --max-num-seqs 64
--max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching --block-size 16
--state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
--cudagraph-capture-sizes '[1,2,4,8,16,24,32,40,48,64]' --method dspark --num-speculative-tokens 5
--tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
--disable-uvicorn-access-log
```

- DP 路由用 ATOM 默认的 least_requests。没有 offload 层时 ATOM 拒绝 `share_cache`（RUNBOOK，11-25 的 CPU 检查）。
- KV 池：每个 rank `kv_tokens` 20,348,416（158972 块 × 128）。

### 2.3 Cell B 1P1D（单机，布局 A，6 卡 + Store）

来源：
- 本地 `$AS/cellb/env_cellb.sh`（sha256 `522c1b5c…`；数据包里有同一套 kit：`$PKG/tools/recording/kit/`）；
- #799 评论 7453753263 的部署表。

- **P**：GPU 4,5，NUMA 1，Store 客户端用 `rdma4,rdma5`。
  ```
  -tp 2 --enable-dp-attention --enable-expert-parallel --moe-backend standard --all2all-backend high-throughput
  --dp-load-balance share_cache --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.85
  --max-num-seqs 64 --max-num-batched-tokens 32768 --attn-prefill-chunk-size 65536 --enable_prefix_caching
  --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,40,48,64]' --method dspark --num-speculative-tokens 5
  --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
  --disable-uvicorn-access-log
  ```
  P 侧环境（`p_env`）：`ATOM_KV_OFFLOAD=mooncake_store`，`ATOM_KV_OFFLOAD_EXTRA_CONFIG` 里 load / save 池各 1024 MiB，`OFFLOAD_MIN_LOAD_TOKENS=512 OFFLOAD_LOAD_WORKERS=4 OFFLOAD_COPY_WORKERS=4 MC_MAX_MR_SIZE=1073741824`；评分用的录制另加 `P_EXTRA_ENV=OFFLOAD_PROFILE=1`。
- **D**：GPU 0–3，NUMA 0。
  ```
  -tp 4 --enable-dp-attention --moe-backend standard --all2all-backend high-throughput
  --dp-load-balance least_requests --kv_cache_dtype fp8 --index-cache-dtype fp8 --gpu-memory-utilization 0.75
  --max-num-seqs 128 --max-num-batched-tokens 1024 --attn-prefill-chunk-size 16384 --enable_prefix_caching
  --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' --method dspark --num-speculative-tokens 5
  --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}' --spec-decode-acceptance-length 3.51
  --disable-uvicorn-access-log
  ```
- **P→D**：Mooncake RDMA，`kv_cfg` 为 `{"kv_role":"kv_producer|kv_consumer","kv_connector":"mooncake","protocol":"rdma"}`。
- **Store**：
  - owner 网卡 `rdma6`（NUMA 1，2 MB 大页）；
  - 容量为 `c × 1376278201 B`，部署启动前按第一个点的并发挂好，之后每点清空或缩小（只缩不涨）；
  - ldl / ldl2 保留 ldp 写入的前缀。
- **router（atomesh，`--pd-disaggregation`，录制用 `ROUTER_REC`）**：
  ```
  --dp-aware --prefill-policy cache_aware --decode-policy cache_aware --cache-threshold 1.0
  --balance-abs-threshold 0 --balance-rel-threshold 1.0 --atom-pd-rank-mapping-policy none --backend atom
  --model-path $MODEL --disable-circuit-breaker --request-timeout-secs 1800 --prepare-queue-timeout-ms 5000
  --prepare-timeout-ms 15000
  ```
  仿真用 `ROUTER_SIM`：去掉三个墙钟超时，另加 `--disable-health-check --disable-retries`。
- **与 Cell A 的差别**：
  - D 的 max-num-seqs 是 128（Cell A DPA4 是 64），档位到 128，mnbt 1024，HBM 0.75；
  - P 用 `share_cache`；
  - 所以 Cell B 的 D law 与 DPA4 的 law 键不同，不能混用。
- 主线的对应写法：`scripts/compass/pair/calibrate.sh` 用 `PREFILL_ARGS`、`DECODE_ARGS`、`PREFILL_ENV`、`ROUTER_ARGS` 等变量（见 `scripts/compass/pair/README.md` 的 Recording 一节）。参数值仍取上面这些。

### 2.4 Cell C 2P2D（两机，只做检验）

- 每台机器按布局 A 部署（P0/D0 在 A 机，P1/D1 在 B 机）。参数与 Cell B 相同（`CELLB_TREE=0510b4492` 下的 `env_cellb.sh`）。
- A 机：router、Store master 和 owner A、客户端。两个 owner 的 Store 共 `600 × 1376278201 B`，`OWNER_A_FRAC 0.3243`。
- 负载：`c600:900`，seed_k 17（`--random-seed 118`），每 lane 预热 10。
- 来源：本地 kit `$AS/752/c2rec/launch_c2r3.sh` 的文件头。

## 3. 内存读数与冒烟

| 配置 | 读数 token（store 的 `memory_readings`） | 冒烟 | 用时（#823 / PREWORK） |
|---|---|---|---|
| DPA4 | `574a182f7da0`（g52，阶梯不含 40）。store 里另有作废的 `66b95ba6e102`（含 40 的阶梯）和 CPU 键 `c4db257d0e4d` | c8 冒烟记录 `$C/smoke_c8` | 录前准备合计 48.8 GPU 分钟：内存 + 冒烟 + 11-18 的设备测量 |
| DEPA2 | `4ab0e55a2c1d`（g53，7.0 分钟） | `$R2/smoke_c8`（9.7 分钟，0 次 JIT，`check_record_depa2.py` OK） | 35.0（含共用的设备测量） |
| Cell B | P `6281b2dfba98`、D `91db1d203dbc`（`$PKG/inputs/store/memory_readings/`） | P→D 冒烟 + railwarm（见第 5 节） | 未单列 |

- **设备测量**：DSv4.1 的设备测量（platform_readings 和 probe_record，`pit2-p03-g08-MI355X-…-bf15784f949d`）是 11-18 做的一次（18.3 分钟，2 卡），v1、DPA4、DEPA2、Cell B 都复用它。那次早于 gpool，没有租约记录。
- **命令**：
  - Cell A 用 `compass measure memory --gpu $G --out $R/memory $S -- $(args agg)`，再用 `compass record` 跑 c8 冒烟，冒烟可以有 JIT 编译，目的就是预热。
  - Cell B 用 `compass measure memory --gpu $G --out $CB/mem/D $S -- "${CELLB_D_ARGS[@]}" --kv-transfer-config "$(kv_cfg D)"`；P 侧先 `p_env_export rdma4,rdma5`，见 `env_cellb.sh` 文件头。
  - 主线 `calibrate.sh` 的 `memory_prefill` / `memory_decode` 两步做的是同一件事。
- **DPA4 的已知坑**：
  - `memory.check` 拒绝 DP4 的日志（各 rank 的 non_torch 9.40–9.65 GB 记在不带 rank 的行上），要逐 rank 对照读数（`cellA2/RUNBOOK.md` A 节）；
  - 冒烟记录要用 `check_record_a2.py --jit-ok` 检查，并从中读出真实 KV 池和 prefill 桶，再生成设计（第 4 节）。
- 脚本仅本地：`cellA2_gpu.sh precheck seed memory smoke`、`depa2_gpu.sh precheck memory smoke own`。

## 4. 校准设计

通用做法：按 #739 第 2.2 条，规则在录前冻结；设计在规划 law 上空跑，看预测 GPU 时长和覆盖。步骤与字段说明见主线 `scripts/compass/calib/README.md` 和 `07_calibration_toolchain.md`。生成和规划工具 `scripts/compass/gen_v1.py`、`plan_v1.py`、`dry_v1.sh`、`cal_v1.sh`、`check_v1.py` 在主线。

### 4.1 DPA4（`prep/FROZEN.md`，仅本地）

- 冻结的设计文件：

  | 文件 | sha256 |
  |---|---|
  | 设计配置 `$AS/752/cellA2/prep/cellA_v2.json`（本次重算一致） | `f62ee90c7ceefd84…` |
  | `$C/design/design.json` | `143317300b219c19…` |
  | `$C/design/plan.json` | `d28cdd05a8da7d61…` |
  | 14 条 lane trace 拼接 | `48c222da7056d7e3…` |

- 生成：在设计树 TB（`4020b7bd9`，**仅分支**）上运行
  ```
  PYTHONPATH=$TB python3 -P $TB/scripts/compass/gen_v1.py $AS/752/cellA2/prep/cellA_v2.json $C/design --record $C/smoke_c8
  PYTHONPATH=$TB python3 -P $TB/scripts/compass/plan_v1.py $C/design --law $PR/laws/sbF5_u0/law.json --host $PR/laws/sbF5_u0/host/host_laws.json
  ```
  其中 `PR=/var/tmp/perzhang_compass/p752/cellA2prep`。
- 空跑：`dry.sh smk8_r9 smk8_sbF5` 通过，预测 25.8 GPU 分钟（规划 law `smk8_sbF5`）。
- 补充校准（都按同样方式先冻结再录）：

  | 段 | 设计文件 | sha256 | 内容 |
  |---|---|---|---|
  | add1 | `cellA2/diag/addendum/cellA_v2_add1.json` | `ff731141…` | 长历史多 rank prefill |
  | add2 | `cellA2/diag/addendum/cellA_v2_add2.json` | `3facd0bd…` | decode 高档位覆盖 |
  | add3 | g08 `$C/diag5c/addendum_b/cellA_v2_add3`（由 `run_add3.sh` 引用） | 未重算 | 同上补齐 |
  | addPM | `dsv41tune/cellA_v2_addPM.json` | `246a95ba…` | 深浅 rank 同时 prefill 的 `phase` 段 |
  | addHit | `dsv41tune/cellA_v2_addHit.json` | `f956ed36…` | 128–512k 前缀命中行上的 1–16 档 decode |

  - 生成器 `diag/addendum/gen_plan.sh` 是 gen_v1 + plan_v1 在 TB 上运行。
  - addPM 用到的 `phase` 段当时是本地补丁 `dsv41tune/patch/0001-compass-calib-a-phase-segment-….patch`，现已在主线 `3bf6f65d43`。
- 冻结标准里 prefill 的 VIF 门槛没过：cal 记录的 query_square VIF 为 10.2（tokens 10.0）。owner 11-24 裁定：标准不放宽，记为 FAILED，prefill 向量改按最坏预测误差 G 判定（0.86%，上限 2%）。

### 4.2 DEPA2（`depa2/FROZEN.md`、`FROZEN_ADD1.md`，仅本地）

- 冻结的设计文件：

  | 文件 | sha256 |
  |---|---|
  | 设计配置 `$AS/752/depa2/cellA_depa2.json`（本次重算一致） | `47b221fb6860c6d3…` |
  | `$R2/design/design.json` | `e2071aef26dae614…` |
  | `$R2/design/plan.json` | `665cd60c5c2bf653…` |
  | 22 条 lane trace 拼接 | `b109f74dda246d27…` |

- 设计树为 `$R2/patchtree/ATOM` = 523da05e2 + `calib_indicator_columns.patch`（本地补丁；不加补丁时 traces 和 design.json 字节相同）。
- 空跑 `dry.sh frozen2 standin` 通过，预测 43.1 GPU 分钟。
- add1：`cellA_depa2_add1.json`（`49fcca59…`），长上下文停留段，6 条 lane（`901e0c25…`），空跑 22.2 GPU 分钟（合计 65.3）。

### 4.3 Cell B（IRSW4 的四条 CAL 记录）

- **当初的生成方法（数据包，逐字节可复现）**：
  - `design_b.py traces_v5 --ldl` 生成 sd、sp、b40、b48、ldp、ldl、ldl2、pb64；
  - `design_pbadd.py OUT --plan plan.json` 生成 pbadd；
  - 工具在 `$PKG/tools/recording/`（带 `README_zh.md`），说明见 #799 评论 7453753263。
  - agentx 点（cC:S）是生产负载，不是设计段。
- **主线现在的写法**：
  ```
  scripts/compass/pair/design.py OUT scripts/compass/pair/dsv41.json --prefill <P 的 ATOM 参数> --decode <D 的 ATOM 参数>
  ```
  它写出 IRSW4 的 9 个段和两个 plan，每个文件的 sha256 都等于数据包里登记的值（#4707，`tests/compass/test_pair_design.py` 固定了这些哈希）。
  - 12-06 的 #799 设计评论说「`atom/compass/calib/design.py` 表达不了这些段」，那是指旧的单部署 design.py。12-11 的 `pair/design.py` 已解决这一点。
- 每点的种子、并发、Store 容量写在主线 `scripts/compass/pair/dsv41.json` 的 `records` 里：

  | 记录 | 点（种子） |
  |---|---|
  | cal | sd 101、sp 102、b40 103、b48 104、ldp 111、ldl 112、ldl2 113（后两个保留 Store）、pb64 114、c64:600 105、c32:600 106、c16:600 107、c8:600 108（agentx 点每 lane 预热 2） |
  | hi | c307:900 117（预热 10）、c256:900 110 |
  | caladdps | c307:900 120（预热 10） |
  | addp | pbadd 119 |
  | check | c307:900 117 |

- Cell B 设计没有 Cell A 那种 plan_v1 空跑覆盖记录。#799 只给出生成命令和录后检查（`rungs.py`、`check_record.py`）。

## 5. 校准录制

公共门（所有 CAL 记录）：
- 录前整机检查：无他人 GPU 进程、无 CPU 仿真、KFD 干净、显存空。
- **每点 0 次 JIT 编译**（#3739 JIT 门；用户 12-04：「校准记录必须 0 次 JIT」）。有 JIT 的点要在同一租约内重录；重录不了的，拟合时加 `COMPASS_ACCEPT_JIT_BUILDS=1`，并在报告里写明。
- 录后跑 `check_record`（键、上下界、接受长度 3.51、日志里没有 REFUSED / Traceback），再跑 `check_v1.py`（组合是否覆盖 plan）。
- 每条记录开始和结束时记 `uptime`。

目标真跑（验证用）的有效性规则（#823）：
- 计时窗口内超过 1 s、且 GPU 确实停下的停顿，如果让 TTFT P90、TPOT P90 或吞吐变动 ≥ 1 个点，该真跑作废（数据保留）。
- 「GPU 确实停下」按设备时间判：停顿前后三次前向的设备空档，加上超出正常耗时的设备时间，至少占停顿时长的一半。
- KFD 驱逐只记录，不作为作废条件。
- 工具 `stallscan3.py --pause 1.0 --seed 1.0 --device-idle 0.5`，**仅本地**（`$AS/handover/tools/validity_stall/stallscan3.py`，sha256 `3b0e4f44…`）。
- 被停顿挪动的真跑无效，不能拿来评分，要重录。

### 5.1 DPA4（4 卡）

- **CAL 记录**（每段 GPU 分钟，#823）：
  - cal 17.5（g52，租约 L4a320e）；
  - add1 6.9、add2 3.9、add3 5.2；
  - addPM 5.6、addHit 6.0（g48，隔离整机）。
  - 合计 45.1 分钟；加上录前准备，**339 GPU 分钟（5.6 GPU-h）**。另有 47 GPU 分钟作废重录，未计入。
- **命令**（仅本地）：
  - 主记录在租约内运行：
    ```
    docker exec -e G=$G -e TB=$TB perzhang_cellA2_gpu bash $AS/752/cellA2/prep/cal_gpu.sh $C/design $PR/laws/sbF5_u0
    ```
    它从 TB 起**一个**服务器（`cal_v1.sh ... record --gpu $G --store $ST -- $(args agg)`），11 个段按事件串起来，lane 按 `data_parallel_rank` 固定。
  - 补充校准：`diag/addendum/record_add1.sh`、`run_add3.sh`、`dsv41tune/run_addPM.sh`、`run_addHit.sh`；租约包装 `lease_addPM.sh`、`lease_addHit.sh`。
- **门**：
  - `check_record_a2.py`（0 次 JIT，键，接受长度 3.51）；
  - 每条 lane 的导出里没有缺 response id 的请求；
  - `check_v1.py`。
- **记录位置**（g08）：
  - `$C/cal/real`、`$C/add1/cal/real`、`$C/add2/cal/real`、`$C/add3/cal/real`；
  - `$C/dsv41tune/rec/addPM/cal/real`、`$C/dsv41tune/rec/addHit/cal/real`。
  - 6 条的 `run.json` 都没有 `aiter_jit_builds`（本次 grep 核对）。
- **已知**：add1/add2/add3 的步骤日志报 `check_v1` 覆盖不足（`EXIT FAIL at post`），按设计保留并参与拟合。
- **目标真跑**：
  - `$C/a_c{1,8,32,64,128,256,512}/real{1,2,3}`；
  - 命令：`compass record --gpu $G --out $C/a_cC/real1 $S -- $(args agg)`，配 `collect_metrics.py ... -- client.sh ... --agentx --concurrency C --duration 1800 --stop`，然后 `check_record_a2.py --al 3.51 --log`；
  - 7 个点各一次真跑合计 315.7 分钟。

### 5.2 DEPA2（2 卡，隔离整机租约）

- **CAL 记录**：
  - cal 36.8 分钟（g53，租约 Ld126ef，0 次 JIT），add1 15.6 分钟；
  - 合计 52.4；加上录前准备，**175 GPU 分钟（2.9 GPU-h）**。
  - 隔离整机实际占用远多于此：RUNBOOK 记 B+C 共用 17 GPU-h，隔离占用 69 GPU-h。
- **命令**（仅本地）：
  - VM 上运行 `block_lease.sh B1` / `block_lease_v2.sh B2..B4`；
  - 容器里运行 `depa2_gpu.sh cal`，即 `cal_v1.sh $R2/design $R2/cal record --gpu $G --store $ST -- $(args agg)`；之后跑 `check_record_depa2.py`。
- **记录位置**：`$R2/cal/real`、`$R2/add1/real`；目标在 `$R2/a_c*/real{1,2,3}`。

### 5.3 Cell B（整机，6 卡 + Store）

**当初的做法（数据包，`$PKG/tools/recording/README_zh.md`）**：

- 每条记录的流程：
  1. 预检（显存、KFD、拓扑、NUMA 空闲内存、CPU 容器安静）；
  2. 丢弃 page cache；
  3. 挂 Store；
  4. 起部署：关 THP，router `ulimit -n 65536`，D 进程绑 NUMA 0；
  5. P→D 冒烟；
  6. **railwarm**：agentx c=8，seed 100，直到 8 个 `PD_RAIL_READY`，再跑 60 s 后排空，不计分；
  7. 逐点运行：Prometheus 采集 + 客户端 + 排空 + JIT 门；
  8. 停服务，跑 `rungs.py`、`check_record.py`。
- 命令例（hi 用 `launch.sh A hi c307:900 c256:900`；caladdps 用 `run_caladd.sh`（内部 `launch_ps.sh`，另做 py-spy 采样）；addp 用 `run_addp.sh`）：
  ```
  ssh pit2-p03-gXX "cd /; export CELLB_TREE=0510b4492; eval \"\$(bash $K/lease_env.sh 0-7)\"; G=\$G U=\$U LEASE=$LEASE LEASE_CHECK=0 setsid nohup bash $K/launch.sh A cal sd sp b40 b48 ldp ldl ldl2 pb64 c64:600 c32:600 c16:600 c8:600 > /var/tmp/perzhang_cellb2/runs/cal.nohup 2>&1 < /dev/null &"
  ```
- 各记录：

  | 记录 | 树 | 节点、日期 | 时长 / 用途 |
  |---|---|---|---|
  | cal | 0510b4492 | g53，11-25 | 约 97 分钟（#825 记为「GPU 分钟」，按各点时长相加看是整机墙钟） |
  | hi | 0510b4492 | g53，11-25 | c307 41 分 18 秒，c256 35 分 39 秒，约 92 分钟 |
  | caladdps | 0510b4492 | g53，11-29 | 43 分 42 秒 |
  | addp | **96fe994d4**（仅分支） | g27，11-26 | 3 分 58 秒；**JIT 门没过**，只作拟合输入（P wake、admit loop） |

- 合计约 4.5 小时整机，即约 **36 GPU-h**（`atom/compass/design/19_adoption.md` D123）。
- 记录位置：g08 `$CB/runs/{cal,hi,caladdps,addp}`；数据包里有拷贝，在 `$PKG/inputs/runs/`，四条都带 `real/decode`。

**主线的一条命令（12-11 起）**：

```
MODEL=<checkpoint> TRACES=<agentx traces.jsonl> HARNESS_PYTHON=<客户端 Python> PREFILL_GPU=4,5 DECODE_GPU=0,1,2,3 \
  PREFILL_ARGS=<2.3 节 P 参数> DECODE_ARGS=<2.3 节 D 参数> PREFILL_ENV=<p_env 的 NAME=VALUE> DECODE_ENV=<...> \
  ROUTER_ARGS=<ROUTER_REC> STORE=<store> STORE_ENTRY=<Store 的 run-file entry> STORE_RESET=<命令> RAILS=<数> \
  setsid nohup scripts/compass/pair/calibrate.sh OUT scripts/compass/pair/dsv41.json &
```

- 步骤依次为 `memory_prefill`、`memory_decode`、`design`、`record_<r>`、`fit`、`derive`、`params`、`pair`。每步写一行 `OUT/status`，可以断点续跑。
- 只有 record 步骤占 GPU；之后可以停下，到能看到 `OUT`、`STORE`、`MODEL` 的 CPU 节点上续跑。
- 单条记录：`record.sh OUT dsv41.json <记录>`。
- **这条命令只在桩 `deploy.sh` / `client.sh` 上测过（#4726），从没在 GPU 上跑过一次真录制。**
- 复现用的头部检查记录 `record.sh OUT dsv41.json check`（hi 的 c307:900 单点）也从没跑过：#4492 的 12-09 裁定把它列为 backlog。
- 用这条命令重录是一次新的、未验证的流程，要预留排障时间。

### 5.4 Cell C（两机，只做检验，不参与拟合）

- 本地 kit `$AS/752/c2rec/`：`chain_c2r3.sh`、`run_c2r3.sh`、`launch_c2r3.sh`、`record_c2r3.sh`、`hold_guard_sq.sh`、`nic_check.sh` 等，用 `lease_chain.sh dsv41_c2r3 -n 2 -g 8 -t 2h30m` 排队。
- 录制树 0510b4492，镜像 `ad256a94209d`。railwarm 要等到 16 个 `PD_RAIL_READY`。两台机器都要过 JIT 门。
- 真跑：

  | 真跑 | 状态 |
  |---|---|
  | c2_r2 | owner 12-04 降为参考（旧引擎、P 未开 OFFLOAD_PROFILE、P0 在共用的 g08 上） |
  | c2_r3 | #823 的评分基准 |
  | c2_r4 | 12-10 在 g37+g52 录制（租约 L466403），有效，墙钟 71 分钟，约 19 GPU-h（16 卡）；只作 INFO，见第 8.5 节 |

- 位置：g08 `/var/tmp/perzhang_cellbc/c2node/runs/{c2_r2,c2_r3,c2_r4}`。

## 6. 拟合

拟合只用 CAL 记录（#739）；目标真跑和 Cell C 数据从不参与（owner 11-26，11-30 重申）。

### 6.1 DPA4 `hcT6PF_hkbc`（CPU，g08 `perzhang_752_cpu`）

**step law `U6tPFo`（token `dcef599e3ea7`，939 s，`DONE`：`steps rc=0 939 s token dcef599e3ea7`）**，命令为本地 `$AS/752/dsv41tune/fit6.sh`（sha256 `c8b5fa7e…`）：

```
T=$C/diagLC/tree/f161ed24e-pmf/ATOM bash $AS/752/dsv41tune/fit6.sh U6tPFo \
  COMPASS_FIT_TAIL_PEERS=1 COMPASS_FIT_PREFILL_PHASE_MAX=1
```

它实际执行的命令（记录 = 6 段 CAL，每条 lane 的 `artifacts/client_run.json` 作 `--client-run REC FILE`；共 76 条 lane）：

```
env COMPASS_FIT_GATHER_ROWS=pad COMPASS_FIT_UNEVEN_ROWS=1 COMPASS_FIT_MOE_SELECT=fallback COMPASS_FIT_MOE_BOTH=1 \
    COMPASS_FIT_ROWMOD_VIF=1 COMPASS_FIT_MOE_FOLDS=covered COMPASS_FIT_TAIL_PEERS=1 COMPASS_FIT_PREFILL_PHASE_MAX=1 \
    COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1 COMPASS_ACCEPT_JIT_BUILDS=1 \
  $T/scripts/compass/compass fit steps --backend step-linear --form history --model /models/dsv41 --cold-peer-rows \
    $C/cal/real $C/add1/cal/real $C/add2/cal/real $C/add3/cal/real $C/dsv41tune/rec/addPM/cal/real $C/dsv41tune/rec/addHit/cal/real \
    --client-run ... --store $O/store --out ...
```

- 输出写进 `$C/store` 的一个新拷贝。
- `COMPASS_ACCEPT_JIT_BUILDS=1` 是脚本统一设的；6 条记录实际没有 JIT 编译。
- 树问题：g08 这棵树的 `atom/compass/backends/step_linear_fit.py` 与 f161ed24e 不同（本次比对 sha256），差别就是两个本地 PM 补丁。用主线等价提交重拟合（4306108e36、1c066cd4c7 都已在 09121af34 内）**没做过**，而且合入后的树 digest 已变。所以要逐字节复现，就照 g08 这棵 7d7bd41e 的树做：在 `f161ed24e` 的快照上应用 `cellA2/diagLC/patch/history_phase_wait.patch`（或 `apply_pm.py`）和 `depa2/diagHC/patches/0002-compass-fit-COMPASS_FIT_PREFILL_PHASE_MAX-k-fits-the.patch`。

**host law `cA2D_hkb`（token `480610071d0b`，约 0.4 分钟）**：本地 `cellA2/fit/fit_a2.sh cA2D_hkb D hkb`，树 `f0639c85e`（仅分支），只用 cal 记录：

```
env COMPASS_FIT_HOST_KIND_BLOCKS=1 COMPASS_FIT_GRADED_ONLY=1 $T/scripts/compass/compass fit host $C/cal/real \
  --client-run $C/cal/real <非 D-* 段的 client_run.json> ... --decode-client-run $C/cal/real <D-* 段的 client_run.json> ... \
  --store $ST --out $O/host
```

- 同一脚本也拟合了 step law（`STEPSET=D`：`GATHER_ROWS=pad UNEVEN_ROWS=1 MOE_SELECT=fallback`），但最终只用它的 host。

**组装**：
- 用本地 `cellA2/diagHC/build_hc.sh` 把 step law 和 host laws 组成 law 目录 `$C/dsv41tune/laws/hcT6PF_hkbc/`（11-26 09:05Z）。
- 目录内容：`tokens` = `dcef599e3ea7 480610071d0b`；`env.txt` 记 step law sha256 `a310e07677e61f23…`、host laws `166f64916dd7699a…`；`run_env` = `TREEDIR=$C/diagLC/tree/4b9hc-pm/ATOM` + `COMPASS_PREFILL_PHASE_MAX=1`。
- **预期**：token 不变。token 是键哈希，内容是否一致要比 `params` 和 `report`。DPA4 没有 `repro_compare.py` 那样的现成比对，可以用主线 `scripts/compass/pair/repro_compare.py law` 做路径归一后的比较，但**没对 Cell A 用过**。

**换键到合入树**：
- 11-29 用 `task-4291/rekey.py`（现为主线 `scripts/compass/pair/rekey.py`）登记到 09121af34，结果在 g08 `/var/tmp/perzhang_land/nr4291/stores/hcT6PF_hkbc`，tokens `d3aa574c73be 27320be49601`。
- Cell A 没有 Store，不需要 `HOST_TERMS`。

### 6.2 DEPA2 `de2PbPMf1PLFBL_hkb`（CPU）

三步（本地 `$AS/752/depa2/fit/fit_depa2.sh`，sha256 `4fdf3ad9…`）：

1. **基础 law `de2Pb_hkb`**：`fit_depa2.sh de2Pb_hkb P b hkb`，树 `f2d202a4e`，记录 `$R2/cal/real $R2/add1/real`，14 条 client lane + 14 条 decode lane，`DONE` 222 s。命令：
   - step：`COMPASS_FIT_MOE_BOTH=1 COMPASS_FIT_ROWMOD_VIF=1 COMPASS_FIT_MOE_FOLDS=covered COMPASS_FIT_PEER_TOKENS=2,4,8,16,24,32,40,48,64 COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1 compass fit steps --backend step-linear --form history --model /models/dsv41 --cold-peer-rows <两条记录> <client runs>`；
   - host：`COMPASS_FIT_HOST_KIND_BLOCKS=1 COMPASS_FIT_GRADED_ONLY=1 compass fit host <两条记录> --client-run ... --decode-client-run ...`。
2. **prefill 向量按 PM 规则重拟合 → `de2PbPMf1_hkb`**：
   - 当时用的系数来自 LOSO 作业 `loso_pm.py` 的 `diagHC/loso/lpms_C_pm1`（14.9 分钟，含 20 次 LOSO 和 2 次 LORO），再用 `set_prefill.py` 写进 `law.json`（11-25 19:07:52Z）。**这是手工组装，不是流水线直接生成。**
   - 等价的独立拟合 `de2PbPMfit_hkb`：上面的 step 命令加 `COMPASS_FIT_PREFILL_PHASE_MAX=1`，树为分支 `pit2/752-depa2hc` 的 worktree（`793ac48e9`，仅分支），121 s。PREWORK 核对过它的 prefill 系数和 decode 与 `de2PbPMf1_hkb` 完全相同（它的 host 拟合 rc=1，不用）。
   - **复现时用这条独立拟合**，再把 host laws 换成 `de2Pb_hkb` 的。
   - 仿真树为 `8e9b2fc2a`（`run_env` 中 `TREE=8e9b2fc2a`，`COMPASS_PREFILL_PHASE_MAX=1`）。
3. **PLF+BL**：不拟合。law 目录 `/var/tmp/perzhang_compass/p752/fix1126/c1fix/laws/de2PbPMf1PLFBL_hkb` 的 `store` 软链到 `$R2/laws/de2PbPMf1_hkb/store`；`run_env` 写仿真树 `a69594a94` 和四个开关（第 0 节）。

- 拟合用时（#823）：5.7 分钟（step 2.0 + host 1.7 + PM 重拟合 2.0）。
- 换键到 09121af34：tokens `cdad87b5af63 8235d050383b`（g08 `/var/tmp/perzhang_land/nr4291/stores/de2PbPMf1PLFBL_hkb`）。

### 6.3 Cell B IRSW4 `v2gA_h0bsq_r3kpsC`（CPU，有数据包，逐字节可复现）

**数据包与环境**：
- 数据包 `PKG=/var/tmp/perzhang_cellb2/repro_irsw4/pkg/compass_dsv41_irsw4_calib/`（g08，9.1 GB；对其他用户可读）。
- 先校验：`cd $PKG && sha256sum -c --quiet MANIFEST.sha256`（29030 行；MANIFEST 本身 sha256 `70466d50…`）。
- 包内说明：`README.md`、`RECIPE_zh.md`、`INVENTORY.md`、`REPRO_RESULT.md`、`CAL_DESIGN_zh.md`、`trees.txt`。
- #799 曾说要搬到 `/share_nfs/perzhang@amd.com/compass_dsv41_irsw4_calib/`，**没有搬**；该目录现在只有 `brec/` 和 `c64_inputs_xingjian/`。

**一条命令全部重跑**（#799 评论 7452110254 §1）：在 g08 主机上运行；容器 `perzhang_cellb2_cpu`，镜像 `nightly_202611151511`；`RUN` 为一个尚不存在的新目录。

```
bash $PKG/tools/repro/repro_irsw4.sh $PKG $RUN   # admit / aps / P wake / P 侧两个 law（原始树 + 7df2238af），约 21 min
bash $PKG/tools/repro/repro_ext.sh $PKG $RUN     # D 侧两个 law + 由记录重新生成派生输入，约 65 min（D step 占 54 min）
cat $RUN/VERDICTS
```

换机器时只改脚本开头的容器名、树路径和 `CB`。

**逐步命令**（`D=$PKG/tools/repo/scripts/compass/fit/dsv41_irsw4`，即 4ff46b140 中 `scripts/compass/fit/dsv41_irsw4/` 的逐字节拷贝）：

1. r3k → r3kps：P host law `78e61d86647c`，树 `cd5fd9683`，约 3 分钟。
   ```
   RUNS=$RUN/src/runs STORE=$PKG/inputs/store $D/fit_host.sh $RUN/src/fits/intake/parksave_on_cd5fd $T_cd5fd9683 burst \
     'COMPASS_FIT_HOST_QUEUE=8:prefill.E,prefill.W_pre,prefill.E_out;16:prefill.W_inputs,prefill.W_launch,prefill.W_post;4:dummy.E' \
     COMPASS_FIT_HOST_EQUAL_RUNS=prefill.E,prefill.W_pre,prefill.E_out,prefill.W_launch,prefill.W_post \
     COMPASS_FIT_DUMMY_LOOP=1 COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1
   python3 $D/graft_law.py $PKG/laws/v2gA_h0bsq_r3k $RUN/src/laws/v2gA_h0bsq_r3kps $RUN/src/fits/intake/parksave_on_cd5fd \
     --kind host_laws --token 78e61d86647c --same http_intake
   ```
2. r3kps → r3kpsC：P step law `1ef15307edea`（F2′ 拷贝争用），树 `07db70f49`，约 3.5 分钟；结果 load = 8.127 ms/GB。
   ```
   RUNS=$RUN/src/runs STORE=$PKG/inputs/store MODEL=$PKG/inputs/model_dsv41 $D/fit_steps.sh $RUN/src/c2fix_f2p/fits/c07 $T_07db70f49 \
     COMPASS_FIT_COPY_CONTENTION=load
   python3 $D/graft_law.py $RUN/src/laws/v2gA_h0bsq_r3kps $RUN/src/laws/v2gA_h0bsq_r3kpsC $RUN/src/c2fix_f2p/fits/c07 \
     --kind step_linear_law --token 1ef15307edea --fit-env append --label 'P step law 1ef15307edea refit by c2fix_f2p fit_f2p.sh c07'
   ```
3. 核对：
   ```
   python3 $D/repro_compare.py law $PKG/laws/v2gA_h0bsq_r3kpsC $RUN/src/laws/v2gA_h0bsq_r3kpsC \
     --map /var/tmp/perzhang_cellb2=$RUN/src --map /models/dsv41=$PKG/inputs/model_dsv41
   ```
   预期 `VERDICT SAME`：r3kps 为 7013 个文件逐字节相同 + 2 个路径归一后相同；r3kpsC 为 7010 + 5。
4. D 侧两个 law：D step `9d1144915c99`、D host `81218f891e9b`。
   - 树 `f2d202a4e`，读 `inputs/runs/{cal,hi}/real/decode`。
   - 环境：`sD_A` 为 `COMPASS_FIT_MOE_FOLDS=covered COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1`；`hD_h0` 为 `COMPASS_FIT_GRADED_ONLY=1`。
   - 命令写在各自 `entry.json` 的 `produced_by` 中，由 `repro_ext.sh` 重跑（D host 约 10 分钟，D step 约 54 分钟），`params` / `report` 路径写回后逐字节相同。
5. 参数（拟合输入是 `inputs/derived/`）：

   | 参数 | 工具与命令 | 用时 | 预期 |
   |---|---|---|---|
   | admit `dsv41_cal2` | `fit_admit.py` + `fit_loop.py` + `mk_admit_params.py`，用 python3.10，完整命令见 #799 §3 | 约 40 s | `NORMALIZED (max rel 0)`；用原始脚本时与发布文件逐字节相同（sha256 `75c63ce1…`）；用入库脚本时只差 `fit_tool_sha256` |
   | aiperf start `dsv41_cal2` | `aps_fit.py ... --miss-feats mb,convmb --miss-yield --boot 100 --seed 752 --boot-sweeps 1 --jobs 8` + `mk_aps_params.py` | 约 1.5 分钟 | 把 `fit_tool_sha256` 写回 `6538dd75…` 后逐字节相同（sha256 `9f78bb60…`） |
   | P wake `dsv41_cal1` | `pwfit.py $RUN/src/pbaddpf/data/wakes_real.json.gz` | < 1 s | 输出 `probe_s = 0.000000, phase2_s = 0.000518323, phase2_per_token_s = 8.800349e-09` |

6. 派生输入：由 `tools/extractors/` 从记录重新生成，20 个里 18 个解压后逐字节相同。**`real307`、`real256` 不能复现**：旧版 `seg.py` 没有保留。
7. 换键到合入树（不重拟合）：
   ```
   HOST_TERMS='{"idle_group_period_s": 0.00542, "dp_wake_s": 0.00134}' \
   PYTHONPATH=$HEAD python3 $HEAD/scripts/compass/pair/rekey.py $PKG/laws/v2gA_h0bsq_r3kpsC $NEW_STORE \
     $(cd / && PYTHONPATH=$HEAD python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())') \
     'rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7' 1ef15307edea 9d1144915c99 -- 78e61d86647c 81218f891e9b
   ```
   - 在 4ff46b140 上 `rekey.py` 的路径是 `scripts/compass/fit/dsv41_irsw4/rekey.py`。
   - 在 4ff46b140（digest `ced8cfb678b0…`）上应得 step `188dc34c0b3a 696b83187c31`、host `57c5cd5bd3de 00fb71323687`。g08 上已有结果：`$CB/laws/v2gA_h0bsq_r3kpsC_4ff46/`。

**主线 `scripts/compass/pair/` 的新写法（12-11）**：
- `MODEL=<checkpoint> STORE=<store> scripts/compass/pair/fit.sh OUT scripts/compass/pair/dsv41.json [TREE]` 从 `dsv41.json` 的 `fits` 逐字生成上面四条 `compass fit` 命令（#4703）。
- 它会拒绝 atom digest 与记录不同的 TREE，所以 TREE 必须是 7d7bd41e 的树（例如 `7df2238af`），不能是主线 tip。
- 原来的 `fit_host.sh` / `fit_steps.sh` 已从主线删掉，只在数据包和 4ff46b140 中保留。
- `fit.sh`、`derive_*.py`、`write_pair.py` 只在合成记录和数据包输入上测过，**没在真实 IRSW4 记录上端到端跑过一次 `fit.sh`**。
- `derive_admit.py` 的路由行关联还有一个未修的问题：jgong5/ATOM#4708（OPEN）。
- 主线 pair 测试：`python -m pytest tests/compass/test_pair_*.py`（CPU，约 2 分钟，夹具是合成数据）。

**IRSW4 数据包覆盖的范围**：
- 数据包能从记录重建四个 law 条目：P 侧两个在 IRSW4 线上重拟合，D 侧两个是沿用 #4292 的 v2gA、由 `repro_ext.sh` 重跑核对。
- 数据包也能从记录重建三组参数，并做换键。
- **数据包不覆盖**：
  - 基础 store（`inputs/store`：内存读数 G0、platform_readings、probe_record、JIT）全是 GPU 实测的，原样拷贝；
  - r3k 之前的选律过程（R3 的候选比较见第 7 节）；
  - `real307` / `real256` 两个派生输入。
- **从 GPU 全量重录还需要**（每一项都没有现成的一条命令被验证过）：
  1. 两侧内存读数（`compass measure memory`，见第 3 节），以及确认设备测量能否沿用。
  2. 四条 CAL 记录：用 `launch.sh` / `launch_ps.sh` / `run_addp.sh`，或主线 `calibrate.sh` + `dsv41.json`。约 4.5 整机小时，约 36 GPU-h。addp 当初在 96fe994d4（仅分支）上录，JIT 门没过。
  3. 四个 law 的拟合（约 1.5 小时 CPU）。
  4. 派生输入与三组参数。
  5. 换键到目标树。
  6. 按第 8 节重跑验证点。验证用的目标真跑（w1、w1r2、r240、r2p1d2、Cell C）也要重录，否则新 law 与旧真跑之间隔着代码和镜像变化。

## 7. 选定

规则（#739，#825 通用流程第 5 条）：
1. 先过门槛：VIF ≤ 10；G ≤ 1%（decode）/ 2%（prefill）；每档 ≥ 60 步；≥ 3 个取值。
2. 再比校准侧留一段（LOSO）误差。
3. 最后选改动最少的。

只用 CAL 数据拟合和选律；目标真跑只做验证；Cell C 数据不参与选律、不调开关。

在已选定的 law 上加开关或加列时，用 **1 pt 规则**：
- 校准侧各点的评分误差都不能变差超过 1 pt，目标点整体要更好，达标格不能变差。
- 短校准段（b48、pb64、pbadd）按 6 个 seed 的平均评，较长的 CAL 点按规范 seed + s1 评（owner 11-30）。

| law | 门槛 | LOSO 证据 | 为什么选它 | 证据文件（仅本地，除非注明） |
|---|---|---|---|---|
| DPA4 `hcT6PF_hkbc` | prefill VIF ≤ 2.54（PM 形式）；cal 记录的冻结 VIF 10.2 按 owner 11-24 裁定改以 G 0.86% 判 | prefill 5 段留一段：MAE / p90 误差由 hcT 的 2.93 / 4.69% 降到 hcTPMf1 形式的 2.78 / 3.84%。decode 6 段留一段：MAE 2.06%，p90 4.16%；加 `ctx_hinge` 列反而变差（2.11%），不采用 | owner 2026-11-26 按 #739 的 LOSO 选出；PLF 在 DPA4 上新增 c128、c8 超线，owner 11-28 不采用 | `dsv41tune/loso_pm6.py`、`loso_dec.py`、`run_loso6.sh`；g08 `dsv41tune/h2h/lpms_*.log`；#825 |
| DEPA2 `de2PbPMf1_hkb`（+PLF+BL） | 全部门槛通过，VIF 最大 9.22；decode peer_tokens VIF ≤ 7 | prefill 留一段：MAE 1.99 → 1.49%，MAD 1.97 → 1.03%，p90 3.88 → 2.58%。`de2Pb` 对 `de2Ab`：LOSO 总体更低（`depa2/fit/FIT.md`） | PLF+BL 是两个不拟合的仿真开关。全部开关关闭时与原 law 逐字节一致。owner 11-27 的条件是「c1–c256 全量检查不新增超线格」；11-28 按闭环标准（c512、c1 进 10%）定为最终配置 | `depa2/fit/FIT.md`、`diagHC/loso_pm.py`；#823、#824 第 9、10 条 |
| Cell B r3k → IRSW4 | R3：P host 各段 VIF ≤ 3；step law query_square VIF 10.5，按 M3.1 10.88、DSv4.1 Cell A 10.2 的先例接受 | R3：P host 按 lane 留一段 14.1% → 4.7%（p90 37.5% → 9.6%）。IRSW4 各部件的形式用 leave-one-record-out 选，F2′ 的 load 系数 VIF 1.3，各折 7.3–8.3 | IRSW4 每个改动先在 PLAN 里登记验收条件（PLAN_admit 修正案 1–8g），再过门测（与 r3kps 比，用噪声感知的 1 pt 规则）：short（b48 / pb64 / pbadd × 6 seed）、long（c64:600 × 8 顺序、hi c307 × 4、hi c256 × 4）、canon（r240、w1c16、w1c64、p2c128），以及验证（2P2D × 6 seed、2P1D × 3）。pbadd 剩下约 +7% 来自真机引擎线程与输入线程的竞态，owner 裁定保持确定性、按例外处理。owner 12-06 定 IRSW4 落地 | #799 评论 7450224637 §8–9；本地 `$AS/752/admitorder/notes/PLAN_admit.txt`、`c2int/out/i3xcarsw4/` |

## 8. 仿真与验证

### 8.1 仿真开关（逐项标出是否在主线）

| 配置 | 开关 | 主线状态 |
|---|---|---|
| DPA4 | `COMPASS_PREFILL_PHASE_MAX=1` | 主线（4306108e36） |
| DEPA2 | `COMPASS_PREFILL_PHASE_MAX=1`；PLF：`COMPASS_HARNESS_CONN_POOL=1 COMPASS_HARNESS_SEND_ORDER=aiperf`；BL：`COMPASS_TOKENIZER_BATCH_LONGEST=1` | 都在主线（ce8c29f13 → 09121af34） |
| Cell B 基础（来自 r3k） | `COMPASS_HOST_QUEUE=1 COMPASS_DP_DUMMY_NO_DRAFT=1 COMPASS_INTAKE_HULL_EXTRAP=1.10` | 主线 |
| | `COMPASS_DP_WAKE_S=0.00134 COMPASS_IDLE_DP_GROUP_PERIOD_S=0.00542`；`sim.sh` 另设 `COMPASS_IDLE_DP_GROUP_S=0.0045` | **只有合入前的树 7df2238af 三个都读**。4ff46b140 已不读前两个（#4437 起 `dp_wake_s`、`idle_group_period_s` 从 host law 读，换键时用 `HOST_TERMS` 写入），但仍读 `COMPASS_IDLE_DP_GROUP_S`。主线 tip 三个都不读（#4518 `876e723846` 删除了 `COMPASS_IDLE_DP_GROUP_S`，见 8.5、第 10 节）。本次在三棵树上 `git grep` 核对 |
| Cell B IRSW4 | F10：`COMPASS_HTTP_INTAKE_UVLOOP=1 COMPASS_ROUTER_POOL=1 COMPASS_HTTP_INTAKE_ORDER=send COMPASS_RELAY_LATENCY=fixed COMPASS_DP_WAKE_ASYM=1 COMPASS_TOKENIZER_GIL=1`，以及只做诊断、不定价的 `COMPASS_SIM_INTAKE_STAMPS=1`；xPyD：`COMPASS_NIC_MODEL=1 COMPASS_STORE_OWNER_MODEL=1`；F2′：`COMPASS_COPY_CONTENTION=load`；`COMPASS_HARNESS_AIPERF_START=dsv41_cal2 COMPASS_HTTP_ADMIT=dsv41_cal2 COMPASS_P_WAKE=dsv41_cal1 COMPASS_LP_PLACE=2` | 全部在主线（4ff46b140），默认关闭。参数文件在主线：`atom/compass/admit_params/dsv41_cal2.json`、`compass_harness/compass_harness/aiperf_start_params/dsv41_cal2.json`，P wake 在 `atom/compass/run/__init__.py` 的 `P_WAKE_PARAMS`（12-11 起 `COMPASS_P_WAKE` 也接受文件路径，#4723） |
| Cell B 1P 点的 router 种子 | 12-08 起用 `COMPASS_ROUTER_SEED_FROM_ORDER=1`（IRSW4-R，即 `VSW`），代替 `COMPASS_ROUTER_POOL_SEED=auto` | 主线（818b9f115） |
| 2P1D / 2P2D | 一直用 `COMPASS_ROUTER_SEED_FROM_ORDER=1` | 主线 |

- 完整开关集在本地 `$AS/752/c2int/combos/i3xcarsw4.env`（sha256 `09f05fc9…`）：`TREE=7df2238af`，`LAW=v2gA_h0bsq_r3kpsC`，以及 `SW`（旧的 1P 集合）和 `VSW`（现用集合）两个字符串。
- 主线 `scripts/compass/pair/dsv41.json` 的 `run_switches` 是同一组开关（不含诊断用的 `SIM_INTAKE_STAMPS`），`write_pair.py` 再按路径加上三组参数开关。

### 8.2 仿真命令

**DPA4 / DEPA2**（g08 `perzhang_752_cpu`，仅本地脚本）：

```
# DPA4：$AS/752/dsv41tune/sim_one5.sh NAME C SEED
# DEPA2：$AS/752/fix1126/c1fix/sim_one.sh NAME C SEED
source <law 目录>/run_env                       # TREEDIR / TREE + 运行开关
source $AS/752/cellA2/env_cellA2.sh   # DEPA2 用 depa2/env_depa2.sh
export COMPASS_HARNESS_SEND_ORDER_SEED=$SEED COMPASS_ACCEPT_JIT_BUILDS=1
read -r LAW HOST < <law 目录>/tokens
$T/scripts/compass/compass run --step-linear $LAW --host-laws $HOST --device mi355x --ptl disabled --store <law 目录>/store --out $O -- $(args agg) &
HARNESS_PYTHON=$SIM_PY $T/scripts/compass/client.sh $O --agentx --concurrency $C --duration 1800 --stop
PYTHONPATH=$T python3 $T/scripts/compass/one_real.py <目标真跑> $O
```

- `compass run`、`client.sh`、`one_real.py` 在主线。
- 调用 `args` 时要在 `cd /` 之后，否则 capture 列表的方括号会被 shell 当成 glob。
- #823 的表由 `dsv41tune/final_table.py`（DPA4）和 `fix1126/c1fix/tab823.py`（DEPA2）汇总，对每个并发的全部有效真跑取平均。

**Cell B / Cell C**（g08 主机，仅本地）：

```
bash $AS/752/c2int/tools/run_int4.sh TREE LAWSET TAG SEED NAME=POINT[=LAYOUT] ...
```

- `run_int4.sh` 的参数含义：
  - `TREE=7df2238af`；
  - `LAWSET` 为四个 token；
  - `EXTRA` 是 `i3xcarsw4.env` 的 `VSW`，加在 r3k 基础环境之后；
  - `POOL_SEED=auto` 只在 b48 / b40 / pb64 / pbadd 上映射为回放 CAL 记录，其余点为 0；
  - NIC / Store owner 模型自动带上布局的拓扑文件（`components.sh` 的 `TOPO_A`、`TOPO_2p1d`）。
- 它在 `perzhang_cellb2_cpu` 里调用 `$AS/cellb/sim.sh NAME POINT SEED`：
  ```
  deploy.sh <dep> run --kv-over-network --network $LINK --step-linear SP --step-linear SD --host-laws HP --host-laws HD ... \
    --prefill ... -- <P 参数> --decode -- <D 参数> --router -- $ROUTER_SIM
  ```
  - 链路 `LINK` 为 1.3 ms + 字节 / 8.2 GB/s；
  - Store 容量为 `c × 1376278201 B`；
  - 客户端种子为 101 + K，K 按点固定：c307 16、c256 9、c240 14、c64 4、c16 6、c600 17；
  - 每 lane 预热 2，c307 / c600 为 10。
- 评分工具：`grade_cb.sh`（`$AS/752/c2fix/tools/`）、`one_real.py`。
- 合入后的主线上：用 `nightly_202611240650` 镜像和 4ff46b140 的换键 store。命名空间问题见 8.5。

### 8.3 评分规则（#823，owner 11-26 ~ 11-27，之后的补充注明日期）

- 误差 = 仿真 / 真跑 − 1。每个并发和该并发**所有有效真跑的平均**比。
- 硬线 5%（TTFT P90、TPOT P90、吞吐/GPU）。命中率按计时窗口、绝对 ±2 pt，同时要求未命中 token 在 ±5% 以内。**闭环标准是所有评分格在 10% 以内**（owner 11-28 / 11-29）。
- P50 只列出，不评分（owner 11-27）。
- seed 数：c ≥ 32 用 6 个，c1、c8 用 3 个（c1 的仿真是确定性的）。
- 有拒绝（refusal > 0）的仿真无效，必须是 0 次拒绝、自己跑完。
- DEPA2 c256、c512 每个 seed 有 1 个请求体比校准上限大 2.9%。按「超出不到 10% 的线性外推并标记」处理，评分保留。
- **Cell B IRSW4-R（12-08）**：
  - 每点 canon + s1..s5，共 6 次 router 抽签，取平均。统计口径事先写在 `c2int/out/i3xcarsw4r/PLAN.txt`，不剔除任何一次。
  - c307、c256 是 CAL 内的点（hi 记录也参与了 P host law 的拟合）。
  - **w1 c16 对 w1、w1r2、CAL c16 三次真跑的平均评分**（1149 / 1053 / 1299 ms，用户 12-08 定），见第 10 节冲突 1。
- Cell C 只做检验：c2_r3 为基准（owner 12-04），6 个 seed。

### 8.4 结果摘要（详表见 #823）

| 配置 | 点 | TTFT P90 | TPOT P90 | 吞吐/GPU | 备注 |
|---|---|---|---|---|---|
| DPA4 | c1 / 8 / 32 / 64 / 128 / 256 / 512 | −1.6 / −3.8 / −2.8 / +3.7 / +4.2 / +0.8 / −3.5 | −1.1 / +2.5 / −2.7 / **+5.01** / −1.6 / **−5.7** / −4.9 | +0.8 … +4.2 | 命中率误差 ≤ 0.4 pt；36 次仿真 0 次拒绝 |
| DEPA2 | c1 / 8 / 32 / 64 / 128 / 256 / 512 | +3.5 / +3.1 / −2.2 / +0.6 / **−8.5** / −1.8 / −1.4 | −1.6 / −3.5 / −2.5 / +2.0 / **−9.3** / +1.1 / **+6.5** | c128 **+5.5**，其余 ≤ 2.4 | c8 的 6 个 seed 只有 3 种结果（PLF 在低并发下按 credit 号排序） |
| Cell B IRSW4-R | c307* / c256* / r240 / w1 c16 / w1 c64 | +0.3 / +3.2 / +1.7 / **+7.2** / +1.4 | −1.4 / −2.6 / +0.2 / −0.3 / −1.3 | 0.0 / +0.3 / −0.4 / −0.1 / −0.1 | 平均绝对误差 TTFT 3.0%、TPOT 1.1%、吞吐 0.3%；26 次新仿真 0 次拒绝 |
| Cell B 2P1D | c128（对 r2p1d2，3 seed） | +4.1 | −0.9 | −0.7 | |
| Cell C 2P2D | c600:900（c2_r3，6 seed） | **−15.3 ± 1.2**（−18.9 ~ −10.9） | — | — | owner 12-06 接受为残差 |

- 耗时（#823）：DPA4 每点仿真 7–42 分钟，提速 1.6–4.6×（g08 负载 80–250）；DEPA2 提速 3.6–9.9×。
- 一次性准备：DPA4 合计 110.0 分钟（GPU 93.9 + 拟合 16.1），另有选律 69 分钟 CPU；DEPA2 合计 93.1 分钟（GPU 87.4 + 拟合 5.7），选律 64 分钟。

### 8.5 合入后主线上运行的现状

- **Cell A**：11-29 在 09121af34 上，三个规范 seed 与已评分结果逐步一致（#825 页首）。**主线 tip `18c659185b` 上没有重跑过**：tip 的 atom digest 已变，要再换键一次。Cell A 不受 #4437 / #4518 影响，因为它没有 Store，而且 law 含 decode 第 1 档。
- **Cell B 1P 点**：在 4ff46b140 上逐步一致（#799 §7，w1c16 canon 在 g08 和 mi308-22 上核对过）。
- **在主线 tip 上，换键后的 P step law `1ef15307edea` 会被拒绝**：
  - 拒绝来自 #4518（12-08，在 4ff46 之后合入）：DP2 的 step law 既没有 `idle_group_s`，在阶梯第一档也没有 decode 向量，就会被拒；
  - 补救是给这个 law 加测量值 `idle_group_s` = 0.0045 s；
  - `rekey.py` 的 `STEP_TERMS` 设计上做的就是这件事，但它只写在 `19_adoption.md` D123 里，属于 backlog，主线 `rekey.py` 里**没有**；
  - 头部检查记录也从没跑过。
  - **结论：今天要复现 #823 的 Cell B 数值，应在 `7df2238af` 上用原 store + 旧镜像，或在 `4ff46b140` 上用 `_4ff46` store + 新镜像。不要在主线 tip 上跑。**
- **Cell C 的 Store 命名空间**：
  - 真机记录（c2_r2、c2_r3、CAL、2P1D）和合入前的仿真都用旧命名空间 `atomkv1-9b1679d9…`；合入后的主线用新命名空间 `atomkv1-c9b78877`（经 #4111 带入的 kv_store 拆分，`614feb4a3e`），chunk key 全部改变，两个 owner 的 Store 上 `owner_of` 的分配随之改变；
  - 所以主线上测得的 2P2D −8.7 ± 2.5 不是更忠实的结果（12-07 更正），−15.3 才是与真机一致的值；
  - 在主线上做多 owner 对比时，命名空间要与被比较的真机部署一致，跟进见 jgong5/ATOM#4514（OPEN）。
- **c2_r4（12-10，INFO，未发布）**：
  - IRSW4 对 c2_r4 为 −6.9（−10.8 ~ −2.0），对 mean(c2_r3, c2_r4) 为 −11.3；
  - c2_r4 本身比 c2_r3 的 TTFT P90 低 9.1%；
  - 基准是否改由用户决定；#823 仍以 c2_r3 为准；
  - 本地 `$AS/752/c2rf/out/RESULT_c2r4.txt`、`R3R4_WHY.txt`。

## 9. 数据与工具位置

| 项 | 路径 / 分支 | 核实 |
|---|---|---|
| 主线 tip | jgong5/ATOM `feature/atomcompass_new` @ `18c659185bf9396f321245884f164b0568a51dcc` | ✅ `git fetch` + `rev-parse`（12-14） |
| #4292 合入 | `09121af34`（PR MERGED 2026-11-29） | ✅ `gh pr view`、`cat-file` |
| #4480 合入（IRSW4） | `4ff46b14072c`（PR MERGED 2026-12-06） | ✅ `gh pr view`、`cat-file` |
| 752/dev | `ce8c29f13`，在主线 | ✅ `ls-remote`、`merge-base --is-ancestor` |
| `wip/752-irsw4`、`wip/752-irsw4-tools` | `7df2238af`、`4b58367c70`，都在主线 | ✅ `ls-remote`、祖先检查 |
| 拟合 / 录制树 | `cd5fd9683`、`07db70f49`、`f2d202a4e`、`0510b4492`、`523da05e2`、`f161ed24e`、`4b9c9f229`、`8e9b2fc2a`、`a69594a94` | ✅ 均为主线祖先 |
| 仅分支的树 | `96fe994d4`（`pit2/cellb-parkstamp`）、`f0639c85e`（`pit2/752-a2fit`）、`4020b7bd9`（`pit2/752-cellA2`）、`42c8cc4a5`（`pit2/752-design`）、`793ac48e9`（`pit2/752-depa2hc`） | ✅ `ls-remote`，不是主线祖先 |
| `1a94121a8`（`i3xcarsw4.env` 的 `RKTREE`） | g08 `$CB/tree/1a94121a8` | ⚠ 未核实（本地 git 里没有这个对象，只有 g08 上的目录；看名字是换键树，用途未查清） |
| PM 补丁（DPA4 拟合树） | 本地 `$AS/752/cellA2/diagLC/patch/{history_phase_wait.patch,apply_pm.py}`、`$AS/752/depa2/diagHC/patches/0002-compass-fit-COMPASS_FIT_PREFILL_PHASE_MAX-k-fits-the.patch`；同内容在主线 `4306108e36`、`1c066cd4c7` | ✅ `ls`；g08 树的 `step_linear_fit.py` 与 f161ed24e 的 sha256 不同 |
| 镜像 | `rocm/atom-dev:nightly_202611151511`（`ad256a94209d`）、`nightly_202611240650`（`bb85c0194fb0`） | ✅ g08 上 `docker images` |
| 模型 | g08 `/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`，`config.json` sha256 `8be45ce0…` | ✅ ssh `ls`、`sha256sum` |
| 负载 | g08 `/var/tmp/perzhang_compass/inputs/cc/traces.jsonl` = `$PKG/inputs/workload/traces.jsonl` | ✅ 两边 sha256 相同（`29b6a19e…`） |
| DPA4 law | g08 `$C/dsv41tune/laws/hcT6PF_hkbc/`（`tokens`、`env.txt`、`run_env`、`store/`）；step `$C/dsv41tune/laws/U6tPFo`；host `$C/laws/cA2D_hkb` | ✅ ssh 读取 `env.txt`、`tokens`、`memory_readings` |
| DPA4 CAL 记录 | g08 `$C/{cal,add1/cal,add2/cal,add3/cal}/real`、`$C/dsv41tune/rec/{addPM,addHit}/cal/real` | ✅ ssh `ls`；`run.json` 中无 `aiter_jit_builds` |
| DPA4 目标与仿真 | g08 `$C/a_c*/real{1,2,3}`；`$C/dsv41tune/a_c*/hcT6PF_hkbc_s*`（36 个，各有 `one_real_*.txt`） | ✅ ssh 计数 |
| DPA4 设计 / 脚本 | 本地 `$AS/752/cellA2/`（`RUNBOOK.md`、`env_cellA2.sh`、`prep/`、`fit/fit_a2.sh`、`diag/addendum/`、`diagHC/build_hc.sh`）、`$AS/752/dsv41tune/`（`fit6.sh`、`sim_one5.sh`、`loso_*.py`、`final_table.py`、补充设计） | ✅ `ls`、`sha256sum`；**仅本地，别人读不到** |
| DEPA2 law | g08 `/var/tmp/perzhang_compass/p752/fix1126/c1fix/laws/de2PbPMf1PLFBL_hkb/`（store 软链到 `$R2/laws/de2PbPMf1_hkb/store`）；`$R2/laws/{de2Pb_hkb,de2PbPMf1_hkb,de2PbPMfit_hkb}` | ✅ ssh 读取 `run_env`、`tokens`、`env.txt` |
| DEPA2 记录 / 目标 / 仿真 | g08 `$R2/{cal,add1}/real`、`$R2/a_c*/real{1,2,3}`；仿真在 `.../fix1126/c1fix/depa2/a_c*/`（62 个 PLFBL 评分文件） | ✅ ssh `ls` |
| DEPA2 设计 / 脚本 | 本地 `$AS/752/depa2/`（`FROZEN*.md`、`env_depa2.sh`、`fit/fit_depa2.sh`、`fit/FIT.md`、`diagHC/loso_pm.py`、`set_prefill.py`、`depa2_gpu*.sh`、`block_lease*.sh`）；`$AS/752/fix1126/c1fix/sim_one.sh` | ✅ `ls`、`sha256sum`；**仅本地** |
| 合入树下的 Cell A / r3k 换键 store | g08 `/var/tmp/perzhang_land/nr4291/stores/{hcT6PF_hkbc,de2PbPMf1PLFBL_hkb,v2gA_h0bsq_r3k}` | ✅ ssh `ls` |
| IRSW4 数据包 | g08 `/var/tmp/perzhang_cellb2/repro_irsw4/pkg/compass_dsv41_irsw4_calib/`（9.1 GB） | ✅ ssh `ls`；抽取 26 个文件跑 `sha256sum -c` 通过；**全量 `-c` 未跑**（9.1 GB） |
| 数据包的 share_nfs 拷贝 | `/share_nfs/perzhang@amd.com/compass_dsv41_irsw4_calib/` | ⚠ 不存在（目录里只有 `brec/`、`c64_inputs_xingjian/`） |
| Cell B law | g08 `$CB/laws/v2gA_h0bsq_r3kpsC{,.laws}`、`v2gA_h0bsq_r3kpsC_4ff46{,.laws}`、`v2gA_h0bsq_r3k` | ✅ `cat .laws` |
| Cell B 记录与验证真跑 | g08 `$CB/runs/{cal,hi,caladdps,addp,r240,r2p1d2,w1,w1r2}` | ✅ ssh `ls` |
| Cell B 内存读数 | `$PKG/inputs/store/memory_readings/…-6281b2dfba98`、`…-91db1d203dbc` | ✅ ssh `ls` |
| IRSW4-R 评分 | g08 `$CB/views/i4r_/`（42 个 `grade_i4r_*.txt` + `summary.txt`） | ✅ ssh `ls` |
| IRSW4 / IRSW4-R 仿真输出目录 | 原在 g08 `$CB/c2int/sims/`，IRSW4-R 的仿真在 mi308-23、mi308-18 上跑 | ⚠ 未核实（g08 上该目录已不存在；没有 ssh 到 308 主机） |
| Cell B kit | 本地 `$AS/cellb/`（`env_cellb.sh`、`launch.sh`、`record.sh`、`sim.sh`、`check_record.py`、`RUNBOOK.md`）；拷贝在 `$PKG/tools/recording/kit/` | ✅ `ls`、`sha256sum`；本地版别人读不到，数据包里的拷贝可读 |
| IRSW4 仿真驱动 | 本地 `$AS/752/c2int/tools/run_int4.sh`（`bf30b4dd…`）、`combos/i3xcarsw4.env`（`09f05fc9…`）、`out/i3xcarsw4r/PLAN.txt` | ✅ `sha256sum`；**仅本地** |
| Cell C 真跑 | g08 `/var/tmp/perzhang_cellbc/c2node/runs/{c2_r2,c2_r3,c2_r4}` | ✅ ssh `ls` |
| Cell C 录制 kit | 本地 `$AS/752/c2rec/` | ✅ `ls`；**仅本地** |
| 停顿检查 | 本地 `$AS/handover/tools/validity_stall/stallscan3.py`（`3b0e4f44…`） | ✅ `sha256sum`；**仅本地**，本地 git 的所有引用中都没有 |
| 主线 pair 流水线 | `scripts/compass/pair/`（`calibrate.sh`、`record.sh`、`fit.sh`、`design.py`、`derive_*.py`、`fit_admit.py`、`fit_loop.py`、`aps_fit.py`、`pwfit.py`、`mk_*`、`write_pair.py`、`rekey.py`、`graft_law.py`、`repro_compare.py`、`digest.py`、`dsv41.json`、`README.md`） | ✅ `git ls-tree 18c659185b`、读 `dsv41.json` 和 README |
| 主线通用校准工具 | `scripts/compass/{gen_v1.py,plan_v1.py,dry_v1.sh,cal_v1.sh,check_v1.py,one_real.py,client.sh,deploy.sh,snapshot.sh}`、`scripts/compass/calib/{README.md,cellA_v1.json,cellA_v1x.json}` | ✅ `git ls-tree` |
| 主线参数文件 | `atom/compass/admit_params/dsv41_cal{1,2}.json`、`compass_harness/compass_harness/aiperf_start_params/dsv41_cal{1,2}.json` | ✅ `git ls-tree` |
| `STEP_TERMS` | 只在 `atom/compass/design/19_adoption.md` 中出现 | ✅ 在主线上 `git grep`：`rekey.py` 中没有 |
| 一次性准备的明细 | 本地 `$AS/752/fix1126/prework/PREWORK.md` | ✅ 读过；**仅本地** |
| v1 数据 | g08 `/var/tmp/perzhang_compass/dsv41-mi355/` | ✅ ssh `ls` |
| 308 主机上的身份 / 确定性核对 | mi308-22、23、18 | ⚠ 未核实（没有 ssh 到 308 主机，只引用 #799 的说法） |

## 10. 已知局限与未闭环

1. **本地工具别人读不到**：
   - Cell A 的设计、录制、拟合、组装、仿真和评分脚本，以及 Cell C kit、`stallscan3.py`、`run_int4.sh`，都只在权限为 `drwxr-x---` 的 `$AS/` 下。
   - Cell A 的设计树（4020b7bd9）和 host 拟合树（f0639c85e）只在分支上。
   - 只有 Cell B 有可读的数据包和入库工具。
2. **DPA4 拟合树带两个本地补丁**（PM 运行与拟合）。同内容已在主线，但「在主线等价树上重拟合得到同一 law」没有验证过。
3. **DEPA2 的 PM 重拟合是手工组装的**（LOSO 作业输出 + `set_prefill.py`），树内没有脚本化的重拟合。独立拟合 `de2PbPMfit_hkb` 与之相同是 PREWORK 的核对结论，本次没有重算。
4. **IRSW4 的派生输入 `real307`、`real256` 不能复现**（旧版 `seg.py` 没有保留）。用现版重新生成后，`head_s_per_byte` 仍为 6.0 ns/B，平均 ρ 为 0.9456（发布值 0.9514）。
5. **aps 工具的发布版本 `6538dd75…` 没有保留**。现存的 `e96412ff…` 加 `--boot-sweeps 1` 给出相同的点估计和 ci90，但 `fit_tool_sha256` 要手工写回。
6. **主线 tip 上跑不了 Cell B**：P step law 缺 `idle_group_s`，`STEP_TERMS` 是 backlog，头部检查记录从没跑过（#4492 12-09 裁定）。Cell A 在 tip 上也没重跑过。
7. **主线 `calibrate.sh` / `record.sh` / `fit.sh` 从没在 GPU 或真实记录上端到端跑过**：只在桩服务和合成记录上测过（#4703、#4726）。`derive_admit.py` 还有 #4708（OPEN）。
8. **Cell C 残差 −15.3% 未修**：
   - 已定位到「约 20 分钟预热结束时会话轮次对齐不同」：真机突发前 10 秒的未缓存 token 多 13–17%。这是闭环结果，不拟合（#799 7450224637 §10）。
   - Store 命名空间问题见 #4514（OPEN）。
   - 新真跑 c2_r4 给出的偏差更小，但基准没有改。
9. **DPA4 c64 TPOT +5.01、c256 TPOT −5.7 两格超 5%**（在 10% 以内）。试过的修法（随机慢 tick、分词锁进队、PLF）都不改变超线格数。
10. **DEPA2 已知局限**：
    - 两个 rank 都在 6–16M 上下文、40–64 档的 decode 超出校准覆盖（约 +3–4%）。补录约 20 GPU 分钟，owner 决定暂不做。
    - c8 的 seed 失去差异。
    - c256 / c512 各有 1 个请求体做了外推。
11. **Cell B 的 addp 记录 JIT 门没过**，而且录在仅分支的 96fe994d4 上。它只作 P wake 和 admit loop 的拟合输入，和「0 JIT」规则有出入（规则 12-04 才定，addp 录于 11-26）。
12. **DPA4 的 add1–add3 `check_v1` 报覆盖不足**，按设计保留。
13. **#823 的看板还是 12-08 之前的单次值**（用户 12-08：「dashboard先不动」）。2P2D 一行仍显示旧配置 i3xC 的 −9.4%。以 #823 的表为准。
14. **主线 `scripts/compass/DSV41_MI355.md` 只写了 v1**，没有 v2 / IRSW4 的内容，读者不要按它复现本文的 law。

**来源冲突**（按日期，以最新的 owner / 用户裁定为准）：

1. **w1 c16 的评分基准**：
   - 11-28 owner 定为「真跑波动、不影响闭环」，当时对 w1、w1r2 平均为 +13.2%；
   - 12-04 owner 要求必须进 10%；
   - 12-08 `PLAN.txt` 事先登记的口径仍是对 w1、w1r2 平均；
   - **12-08 用户改为对 w1、w1r2、CAL c16 三次真跑平均 → +7.2%（以此为准）**；
   - 换别的基准：只对 w1、w1r2 为 +13.6%，只对 CAL c16 为 −3.7%。注意这个基准里含一段校准数据。
2. **Cell B 的配置**：
   - #825 正文的 Cell B 一节仍是 r3k（11-30），已被 IRSW4（owner 12-06）和 IRSW4-R（12-08）取代；
   - #799 的 12-06 评论写 1P 点用 `COMPASS_ROUTER_POOL_SEED=auto`，12-08 的评论改为 `COMPASS_ROUTER_SEED_FROM_ORDER=1`，以 12-08 为准。
3. **DPA4 的仿真树**：
   - #825 写的是 `f161ed24e` + `history_phase_wait`；
   - law 的 `run_env` 写的是 `4b9hc-pm`（4b9c9f229 + tail_peers + PM）；
   - #825 称两者逐步一致，本次没有重验；合入后在 09121af34 上逐步一致。
4. **IRSW4 工具路径**：
   - #799 的复现评论（12-06）写 `scripts/compass/fit/dsv41_irsw4/`，主线 12-11 起改为 `scripts/compass/pair/`（#4701）；`fit_host.sh` / `fit_steps.sh` 在主线已被 `fit.sh` 取代（#4703）。
   - #799 设计评论说 design.py 表达不了 Cell B 的段，那是 12-11 之前的状态，`pair/design.py`（#4707）已经可以。
5. **Cell C 的数值**：
   - #823 和 owner 12-06：−15.3 ± 1.2（c2_r3）；
   - 主线上重测的 −8.7 ± 2.5 已于 12-07 更正为不忠实；
   - 12-10 的 c2_r4 INFO（−6.9 / −11.3）没有发布，用户保留 c2_r3 基准。
6. **Cell B CAL 的「GPU 分钟」**：#825 记 cal 97、hi 92 「GPU 分钟」，按 #799 各点时长相加，这两个数与整机墙钟相当；`19_adoption.md` 给的是约 4.5 整机小时、约 36 GPU-h。本文按后者估 GPU-h。

## 附：来源

- **wuhuikx/LLM-Booster**：
  - #823（精度结果，12-09 版）、#825（各 law 的拟合与选定）、#824（问题排查）、#835 §7、#766、#666；
  - #799 评论 7450224637（IRSW4 组成与门测）、7452110254（IRSW4 复现配方，本目录 `src_c799_irsw4_recipe.md`）、7453753263（CAL 设计与录制）、7515989651（IRSW4-R，12-08）。
- **jgong5/ATOM**：
  - PR #4292（09121af34）、#4480（4ff46b14072c）；
  - #4701、#4703、#4705、#4707、#4723、#4726（pair 流水线，12-11）；
  - #4437、#4518（876e723846）；
  - #4492（CLOSED，head check 列入 backlog）、#4514（OPEN）、#4708（OPEN）、#4729（OPEN）、#4012；
  - 文件：`scripts/compass/pair/README.md`、`scripts/compass/pair/dsv41.json`、`atom/compass/design/19_adoption.md`（D123）、`scripts/compass/DSV41_MI355.md`、`scripts/compass/calib/README.md`。
- **g08（只读 ssh）**：
  - `$C/dsv41tune/laws/{hcT6PF_hkbc,U6tPFo}/env.txt`；
  - `.../fix1126/c1fix/laws/de2PbPMf1PLFBL_hkb/run_env`；
  - `$CB/laws/*.laws`；
  - `$PKG/{trees.txt,MANIFEST.sha256,inputs/store}`；
  - 各记录、目标、仿真目录，`docker images`。
- **本地（pit2-vm）**：
  - `$AS/752/{cellA2,depa2,dsv41tune,fix1126/prework/PREWORK.md,fix1126/c1fix,c2int,c2rec,c2rf/out}`、`$AS/cellb/`；
  - 记忆笔记（`land-dsv41-752-main.md`、`land-dsv41-irsw4.md`、`dsv41-2p2d-kit.md`、`cal-no-jit-rule.md`、`rulings-1130.md`、`rulings-1201.md`、`stalled-real-invalid.md`、`cellb-dsv41-redo.md`、`dsv41-c2rf-diag-1209.md`）。引用前都与上面的一手来源对过。
