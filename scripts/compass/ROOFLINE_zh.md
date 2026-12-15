<!-- SPDX-License-Identifier: MIT -->
# 只用 step roofline 的 Compass：不做校准的预测

本页预测一个配置服务 agentic 负载的表现，每一步前向只用 step roofline 计价（[#2661](https://github.com/jgong5/ATOM/issues/2661)）：依据卡的 datasheet、在卡上探测到的峰值，以及 ATOM 构建出的模型的各个模块，不用任何拟合自真实运行的 law。这样一个配置只需几分钟 GPU 取显存读数，而不是几小时的校准，于是没人跑过的形状也能计价，多种形状可以放在同一基准上比较。案例是 DeepSeek-V4.1-Flash 在 MegaMoE 上的 prefill DEP4 和 decode DEP8（[LLM-Booster#778](https://github.com/wuhuikx/LLM-Booster/issues/778)），按 1P1D 和 2P1D 部署，再把这两种形状作为一次寻优。[English](ROOFLINE.md)。

[USER_QUICKSTART.md](USER_QUICKSTART.md) 用拟合自真实运行的 step linear law 预测单个配置；[ADVICE.md](ADVICE.md) 是 `compass advice` 的参考文档；[PD_CONFIG_SEARCH_zh.md](PD_CONFIG_SEARCH_zh.md) 在校准过的 law 上做 P/D 配比寻优。

## 依据什么，不计哪些时间

- **只给前向计价。** ATOM 的调度器、前缀缓存、KV 池、API server 和路由都作为真实代码跑在仿真时钟上，和所有 Compass 运行一样（[设计文档](../../atom/compass/design/README.md)）。
- **一步是各模块 roofline 之和。** 一个 rank 的每个模块从 ATOM 在 meta 设备上构建的模型中读出，耗时为 `max(t0, F / peak, M / BW(M))` 加上它参与的集合通信，峰值取卡上可达的峰值：在卡上探测的平台读数，没有则取 datasheet（[10_analytical_laws.md，D64](../../atom/compass/design/10_analytical_laws.md#d64-the-attainable-peak-roofline-at-step-and-op-level)）。不拟合任何东西；没有计价公式的模块按名字拒绝。
- **不计 host 时间。** 没有 host law 的运行把调度、输入准备、kernel 发射、tokenizer、HTTP 接收和转发都记为 0 s，进程之间的每一跳取下限 2^-14 s（`compass/engines/atom/run/__init__.py::HOP_FLOOR_S`）。运行摘要在 `uncharged_host_terms` 和 `unmeasured_hops` 下列出它们。
- **是下界，不是预测。** roofline 对 GEMM 的 tile 跳变和 attention 的平台段是平滑的（[D65](../../atom/compass/design/10_analytical_laws.md#d65-four-places-roofline-is-known-to-be-wrong-with-numbers)），它自己的门槛是计价不超过实测时间（[D67.1](../../atom/compass/design/10_analytical_laws.md#d671-the-accuracy-goal-for-the-analytical-method)）。所以结果用来在形状之间排序，不拿去和真实运行对比打分。在 2026-12-04 的实验里（[下文](#与-2026-12-04-实验对照)），recipe 的 c512 2P1D 在 roofline 下 P90 交互性为 413 tok/s/user，用真实录制拟合的 step linear law 为 230，真实运行为 225；两种仿真都把一个 D DEP8 排在两个 D DEP4 之前。
- **显存来自真实启动。** 每一侧的 KV 池按该侧配置真实启动一次时取得的显存读数确定大小，和用 law 时一样。

## 一次运行需要什么

| 输入 | 运行从哪里读 | 由什么生成 |
|---|---|---|
| 模型的配置、tokenizer、index 和每个分片的 safetensors 头 | `--model` | `hf download` 和 `shard_headers`（[第 0 步](#0-准备)） |
| 卡的 datasheet；跨节点的 KV 链路 | `--device`，在 `compass/cost/devices/` 下；`--network`，在 `compass/cost/networks/` 下 | 树里自带 |
| 卡的平台读数 | store，没有则用 [laws/platform_readings/](laws/platform_readings/) 下提交的副本 | 在两张卡上跑 `compass measure device` 和 `compass fit device`，做法见 QUICKSTART 的 [Environment](QUICKSTART.md#environment) |
| 每种实例配置的显存读数 | `--store` 指定的 store | 在它的卡上跑 `compass measure memory`（[第 1 步](#1-显存读数)） |
| prefill 卸载到 Mooncake Store 时，Store 的计价条目 | `--mooncake-store` | 拟合自这一对的 1P1D 录制，[PD_CONFIG_SEARCH_zh.md 第 3 步](PD_CONFIG_SEARCH_zh.md#3-用-irsw4-校准每一对-pd-两侧) 在这一对的 IRSW4 校准（这一对的设计过的真实 1P1D 录制，用 IRSW4 的工具拟合）之外拟合它 |

`compass run --step-roofline <flags> --check <side> -- <ATOM args>` 列出该侧缺的每项输入以及生成它的命令，缺任何一项时退出码为 1。在这份清单和退出码之外，它还列出 roofline 在这些参数构建的模型上无法归类的每个模块（[FAQ](#faq)）。

## 案例：DeepSeek-V4.1-Flash 的 P DEP4 和 D DEP8

两侧取自 LLM-Booster#778，即 ROCm/ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` 的 c256 点：prefill DEP4 和 decode DEP8，都用 MegaMoE、DSpark 的 5 个草稿 token 和 fp8 KV cache，prefill 卸载到 Mooncake Store。两种形状都用 agentx 客户端，64 个并发，跑 600 仿真秒。下面每个命令块都是 2026-12-09 实际运行的样子，树为本页所在的树（ATOM digest `691724f6a2d2`），容器为 AMD EPYC 9575F 主机上的 64 核，镜像 `rocm/atom-dev:nightly_202611240650`。

### 0. 准备

一个不挂 GPU 设备的容器，按 USER_QUICKSTART 的 [Environment](USER_QUICKSTART.md#environment) 启动，镜像用 `scripts/compass/README.md` 指定的那个（[The CPU gate container](README.md#the-cpu-gate-container)），树按它的 [Set up](USER_QUICKSTART.md#set-up-once) 克隆。然后在容器里：

```bash
DATA=<data dir>
T=$DATA/ATOM
AIPERF_WHEEL=<the aiperf wheel>   # README.md: "The compass_harness tests need an agentx-harness wheel"
hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --exclude '*.safetensors' --local-dir $DATA/DeepSeek-V4.1-Flash
PYTHONPATH=$T python3 -m atom.compass.drive.shard_headers $DATA/DeepSeek-V4.1-Flash \
  --repo deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6
hf download semianalysisai/cc-traces-weka-062126 traces.jsonl --repo-type dataset \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729 --local-dir $DATA/cc-traces
/opt/venv/bin/python3 -m venv --system-site-packages $DATA/venv
echo 'import site; site.addsitedir("/opt/venv/lib/python3.12/site-packages")' \
  > $DATA/venv/lib/python3.12/site-packages/zz_opt_venv.pth
$DATA/venv/bin/pip install -q --no-deps $AIPERF_WHEEL -r $T/scripts/compass/cpu_gate_aiperf_deps.txt
rm -rf /tmp/ch_src && cp -r $T/compass_harness /tmp/ch_src
$DATA/venv/bin/pip install -q --no-deps --no-build-isolation /tmp/ch_src
```

- **模型**目录只有配置、tokenizer、index、`encoding/` 和每个分片的头，共 27 MB：`shard_headers` 不到 30 s 写完 48 个分片头。显存读数按它的 `config.json` 建键，`sha256:8be45ce0…`。
- **trace** 是 cc-traces 的完整语料，1.8 GB，由 `client.sh --agentx` 回放；上下文更短的服务用 256k 版本（见 `client.sh` 的文件头）。
- **客户端的 Python** 是镜像自带的，加上 aiperf wheel 和树里的 compass-harness：这个镜像的 `/opt/venv` 里没有 aiperf（[README.md](README.md#the-cpu-gate-container)）。

每个做检查或运行的 shell 里，先设置两侧的参数和环境变量：

```bash
DATA=<data dir>
T=$DATA/ATOM
MODEL=$DATA/DeepSeek-V4.1-Flash
RUN=(--step-roofline --device mi355x --ptl disabled --network nic-400g
  --store $DATA/store --mooncake-store $DATA/mooncake_store.json)
ARGS=(--model $MODEL --trust-remote-code --kv-cache-dtype fp8 --block-size 16
  --gpu-memory-utilization 0.9 --max-num-seqs 128 --method dspark --num-speculative-tokens 5
  --spec-decode-acceptance-length 3.51 --dspark-config '{"confidence_schedule":false}'
  --state-checkpoint-interval-tokens 8192 --index-cache-dtype fp4 --attn-prefill-chunk-size 16384
  --cudagraph-mode FULL --level 3 --tool-call-parser dsml_v41 --disable-uvicorn-access-log
  --enable-dp-attention --enable-expert-parallel --moe-backend mega --all2all-backend high-throughput)
PREFILL=("${ARGS[@]}" --tensor-parallel-size 4 --max-num-batched-tokens 16384
  --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64,96,128]"
  --dp-load-balance share_cache --long-prefill-token-threshold 8192)
DECODE=("${ARGS[@]}" --tensor-parallel-size 8 --max-num-batched-tokens 1024
  --cudagraph-capture-sizes "[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64,96,128]"
  --dp-load-balance least_requests)
ROUTER=(--backend atom --disable-health-check --disable-circuit-breaker --disable-retries)
export HSA_ENABLE_IPC_MODE_LEGACY=1 ATOM_DISABLE_MMAP=true ATOM_MONO_ENABLE=1 ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 \
  MORI_SHMEM_HEAP_SIZE=17179869184 PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN ATOM_ENABLE_PREFILL_DELAYER=0 \
  ATOM_PROMPT_IDS_B64=1 AITER_LOG_LEVEL=WARNING
STORE_CFG='{"mooncake_store.local_hostname":"127.0.0.1","mooncake_store.protocol":"rdma","mooncake_store.master":"127.0.0.1:30470","mooncake_store.metadata":"http://127.0.0.1:30471/metadata","mooncake_store.owner_rdma_devices":"rdma7"}'
export PREFILL_ENV="OFFLOAD_LOAD_WORKERS=1 ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 ATOM_DP_IDLE_WHEN_BLOCKED=1 ATOM_KV_OFFLOAD=mooncake_store ATOM_KV_OFFLOAD_EXTRA_CONFIG=$STORE_CFG"
export MODEL TRACES=$DATA/cc-traces/traces.jsonl HARNESS_PYTHON=$DATA/venv/bin/python ATOMESH=$DATA/atomesh
compass() { $T/scripts/compass/compass "$@"; }
cd /
```

- **`RUN`** 是 `compass run` 的参数：有 `--step-roofline`、没有 `--step-linear` 和 `--host-laws`，即每一步只用 roofline 计价。`--network nic-400g` 给跨节点的 KV 链路计价，它是假设的链路（50 GB/s，5 us）。
- **每一侧的参数**取自 recipe，去掉 `deploy.sh` 自己管的：host、端口、数据并行地址和 `--kv-transfer-config`。
- **shell 里的环境变量**两侧都用；`PREFILL_ENV` 放 prefill 独有的，包括 Store 的设置，必须写在一行里：`deploy.sh` 只读它的第一行。

### 1. 显存读数

roofline 运行按每一侧的显存读数确定该侧 KV 池的大小，读数要在目标卡上真实启动一次该配置才能取得：`compass measure memory`，即第 2 步的检查打印的命令，其中 `--gpu G --out D` 由你填写。P DEP4 用 4 张卡，D DEP8 用 8 张。2026-12-03 在两台节点上同时取这两种形状的读数（recipe 的 c512 设置），分别约 7 和 8 分钟（`/share_nfs/xingjche/c512opt/runsL/recL1_c512_c/readings/`）。在 pit2 上，先用 `gpool` 申请这些卡，读数发布后立即释放。

store 里没有平台读数时，运行读 `--device` 对应的已提交副本，并在该副本的软件栈上查找每个条目。在别的软件栈上取的读数，需要先把目标卡的平台读数放进同一个 store，见 ADVICE.md 的 [Before the first search](ADVICE.md#before-the-first-search)。

**本案例的读数是占位值。** 写本页时功能测试节点上没有空闲的卡，所以 `$DATA/store` 里放的是 #4547 的两个条目：取整的数字，每个都标注 `assumed`，`a CPU smoke's placeholder (#4547): no start of this configuration was measured`。下面的 KV 池按它们确定大小，不是按真实启动。

prefill 的 Store 条目 `$DATA/mooncake_store.json` 也是 #4368 的占位值：Store 查找和拷贝的假设 law、按部署匹配的字段，以及 recipe 在 c256 挂载的 256 GiB：

```json
{"lookup_s": [0.0002, 1e-06], "store_s": [0.0005, 0.0002], "load_s": [0.0005, 0.0002],
 "protocol": "rdma", "chunk_tokens": 256, "chunk_bytes": 381440, "world": 1,
 "save_slots": 697, "load_slots": 2788, "save_workers": 1, "load_workers": 1,
 "master": ["--rpc_port=30470", "--enable_http_metadata_server=true",
  "--http_metadata_server_host=127.0.0.1", "--http_metadata_server_port=30471",
  "--metrics_port=30472", "--rpc_thread_num=16"],
 "capacity_bytes": 274877906944}
```

### 2. 检查每一侧

每次检查在 meta 设备上构建该侧的模型并解析每项输入，约 25 s：

```bash
compass run "${RUN[@]}" --check prefill -- "${PREFILL[@]}"
compass run "${RUN[@]}" --check decode -- "${DECODE[@]}"
```

store 为空时，在 ATOM 自己的日志之后，每一侧打印它缺的读数和取读数的命令，并以 1 退出（这里截掉了键和参数）：

```
lacking memory readings: missing
  refused: resolution names its answer: no entry for memory_readings(model='sha256:8be45ce0…', dp=4, …, software_stack='rocm 7.2.4 / aiter 41d4d8d7e / rccl 2.27.7', …). nothing is published at …
  made by: OFFLOAD_LOAD_WORKERS=1 … ATOM_KV_OFFLOAD=mooncake_store ATOM_KV_OFFLOAD_EXTRA_CONFIG='{…}' compass measure memory --gpu G --out D --store <data dir>/store -- --model … --tensor-parallel-size 4 … --kv-transfer-config '{"kv_role": "kv_producer", "kv_connector": "mooncake"}'
```

decode 侧打印的内容相同，只是 `dp=8`，`compass` 前没有环境变量，且为 `"kv_role": "kv_consumer"`。读数放进 store 后，每一侧打印

```
nothing lacking: every input the run reads resolves and holds
```

并以 0 退出。没有任何一行列出未归类的模块：roofline 能给两侧模型的每个模块计价。

### 3. 一个案例：1P1D

`deploy.sh run` 把每一侧作为一个 `compass run` 启动在同一个仿真时钟上，路由在两者之间；`client.sh` 以 64 个并发回放 agentx 场景 600 仿真秒，然后停掉部署。在一台被其他任务占满的主机上用了 50 分钟，2720 墙钟秒跑完 1009 仿真秒（含 warmup）：

```bash
OUT=$DATA/1p1d-c64
$T/scripts/compass/deploy.sh $OUT run --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" \
  --decode -- "${DECODE[@]}" \
  --router -- "${ROUTER[@]}" > $OUT.log 2>&1 &
DEPLOY=$!
until [ -s $OUT/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $OUT --agentx --concurrency 64 --duration 600 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

- **`--kv-over-network`** 按 `--network` 的链路给 KV 计价，因为真实的这一对跨两台节点，而这里两侧跑在同一台机器上。
- **路由的参数**关掉它的墙钟检测器，仿真路由需要这样（见 `deploy.sh` 的文件头）。
- **Store**：prefill 的 `ATOM_KV_OFFLOAD=mooncake_store` 和 `--mooncake-store` 会启动 LP `mooncake_store`，一个不存字节的 Store，按条目里的 law 计价。

部署写完报告后，它以 `deploy.sh exit 0` 结束。

单个服务用一个 `compass run --step-roofline <flags> --out OUT -- <ATOM args>`，放到后台启动，客户端同上用 `client.sh OUT ...`。

### 4. xPyD：2P1D

每个 `--prefill` 或 `--decode` 就是该侧多一个实例，参数相同。一侧多于一个实例时，路由要在实例之间选择，作为 LP `router` 运行，用 `ATOMESH` 指定的二进制，它要从树里的 `atom/mesh` 构建，做法见 ADVICE.md 的 [xPyD 一节](ADVICE.md#xpyd-x-prefill-and-y-decode-instances)。它和第 3 步同时运行，用了 55 分钟，2986 墙钟秒跑完 972 仿真秒：

```bash
OUT=$DATA/2p1d-c64
$T/scripts/compass/deploy.sh $OUT run --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" --prefill -- "${PREFILL[@]}" \
  --decode -- "${DECODE[@]}" \
  --router -- "${ROUTER[@]}" > $OUT.log 2>&1 &
DEPLOY=$!
until [ -s $OUT/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $OUT --agentx --concurrency 64 --duration 600 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

没有 host law 时，路由这一跳取下限，其中一半是进入 LP `router` 的那一段（[#4540](https://github.com/jgong5/ATOM/issues/4540)）。实例写在 `prefill0/` 和 `prefill1/` 里，代替 `prefill/`；两个 prefill 共用的 Store 从 `prefill0` 的前端启动。

### 5. 读报告

用浏览器打开 `$OUT/report.html`：运行本身，含每一侧的参数和机器规格；负载；主要指标；可信度；以及每个请求拆成排队、prefill、KV 传输和 decode 的耗时。对只用 roofline、带 Store 的运行，页面上有两行读错了：运行的后端显示为 `no backend stated`，请求拆分里 LMCache 存储的 token 数为负（[#4588](https://github.com/jgong5/ATOM/issues/4588)）。页面上的数字都来自 `$OUT` 里的文件，下面两条命令打印做比较需要的那些。主要指标是 InferenceX 的定义，`compass advice` 也按它们排序（[19_adoption.md，D111](../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up)）：

```bash
PYTHONPATH=$T python3 -c 'import sys; from atom.compass.validate import curves; print(curves.metrics(sys.argv[1], simulated=True))' $OUT
python3 - $OUT/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
schedule = s["schedule"]
print("coverage report:", s["coverage_report"], "| refused steps:", schedule["refusals"]["count"], "of", schedule["refusals"]["steps"])
print("seconds by method:", {k: round(v["fraction_of_predicted_seconds"], 3) for k, v in schedule["seconds_by_method"].items() if v["steps"]})
print("treatments:", schedule["treatments"])
print("uncharged host terms:", s["uncharged_host_terms"])
print("unmeasured hops:", s["unmeasured_hops"])
PY
```

`$DATA/1p1d-c64` 的输出：

```
{'concurrency': 64, 'throughput per GPU': 37959.42854581411, 'p90 interactivity': 530.0559388263274, 'p90 E2E-normalized interactivity': 308.4904797152064, 'p90 TTFT': 0.42323985319999985, 'median TPOT': 0.0015867639874155453, 'GPU hit rate': 0.7257837302513365, 'CPU hit rate': 0.05939560455917106}
coverage report: False | refused steps: 0 of 1255304
seconds by method: {'analytical': 0.594, 'declared': 0.406}
treatments: {'idle DP group dummy': 150836}
uncharged host terms: ['http_intake', 'relay', 'tokenizer']
unmeasured hops: ['admission_s', 'decode_hops.ipc_out_s', 'decode_hops.ipc_s', 'decode_hops.stream_s', 'ipc_out_s', 'ipc_s', 'kv_write_req_s', 'router_s']
```

`$DATA/2p1d-c64` 的输出：

```
{'concurrency': 64, 'throughput per GPU': 28797.738286074364, 'p90 interactivity': 537.0258544155568, 'p90 E2E-normalized interactivity': 363.9088321850252, 'p90 TTFT': 0.285670139, 'median TPOT': 0.0015923026067415729, 'GPU hit rate': 0.7460925170874391, 'CPU hit rate': 0.04175623117561323}
coverage report: False | refused steps: 0 of 1299008
seconds by method: {'analytical': 0.598, 'declared': 0.402}
treatments: {'idle DP group dummy': 192560}
uncharged host terms: ['http_intake', 'relay', 'tokenizer']
unmeasured hops: ['admission_s', 'decode_hops.ipc_out_s', 'decode_hops.ipc_s', 'decode_hops.stream_s', 'ipc_out_s', 'ipc_s', 'kv_write_req_s', 'router_s']
```

- **主要指标**：每卡吞吐统计输入和输出 token，含缓存命中，分母是整个部署的 GPU，1P1D 为 12 张，2P1D 为 16 张。第二个 prefill 把 P90 TTFT 从 0.423 s 降到 0.286 s，代价是每卡吞吐少四分之一；P90 交互性由同一个 decode 决定，只变了 1.3%。
- **两个点都偏高。** roofline 给每一步的 device 时间计的是下界，且不计 host 时间（[10_analytical_laws.md，D67.1](../../atom/compass/design/10_analytical_laws.md#d671-the-accuracy-goal-for-the-analytical-method)），所以吞吐和交互性都高于这两种形状实际能达到的值。两个点之间互相比较，不要和真实运行比较。
- **`seconds by method`**：`analytical` 来自 datasheet 和探测到的峰值；`declared` 是 MoE 和 LM head 的项，它们的集合通信要读 datasheet 里假设的节点内拓扑（`compass/cost/devices/mi355x.json`）。没有任何一步被拒绝，所以两次运行都不是覆盖报告。
- **`treatments`**：空闲的 prefill 组跑 dummy 前向的那些步（[#4501](https://github.com/jgong5/ATOM/issues/4501)）。
- **显存。** 每个引擎的 `$OUT/lp-engine-<P 或 D>.dp<rank>.json` 里有它的显存项。在 `memory.readings` 下，权重和 buffer 是 `analytical`，来自模型构建；读数给出的每一项都是 `declared`，带着它们的 `assumed` 说明，见第 1 步。

### 6. 一次寻优

space 文件用 `"backend": "step_roofline"` 指定 step roofline，`compass advice` 就只凭读数检查、仿真并给候选排序。其余都按 ADVICE.md：字段和把 recipe 抄进 block 的规则（[第 1 步](ADVICE.md#1-fill-the-space-file)）、roofline 下有哪些不同（[A search on the step roofline alone](ADVICE.md#a-search-on-the-step-roofline-alone)），以及结果（[第 4 步](ADVICE.md#4-read-the-results)）。本案例的 space 文件 `$DATA/space.json` 放第 0 到 2 步的输入，两种形状作为一个维度。它的 `common` block 以 recipe 行 `ROCm/ATOM recipes/DeepSeek-V4.1-Flash-PD.md, c256: P DEP4, D DEP8, MegaMoE (#778's sides)` 为 `basis`，并按第 0 步设置两侧：`args` 为去掉 `--model` 的 `ARGS`，`env` 为 shell 里的环境变量，`mooncake_store` 为 Store 的条目，每一侧自己的参数和 `PREFILL_ENV` 放在它的 `prefill` 和 `decode` block 里。其余字段原样如下（路径写作 `<data dir>`）：

```json
{
 "model": "<data dir>/DeepSeek-V4.1-Flash",
 "machine": {"device": "mi355x", "ptl": "disabled", "network": "nic-400g"},
 "store": "<data dir>/store",
 "backend": "step_roofline",
 "workload": {"traces": "<data dir>/cc-traces/traces.jsonl", "select": "agentx",
  "concurrency": [64], "duration_s": 600},
 "slo": {},
 "dimensions": {"shape": {"1p1d": {"deployment": "1p1d"}, "2p1d": {"deployment": "2p1d"}}}
}
```

```bash
compass advice $DATA/space.json $DATA/search
```

两个点同时跑，用了 36 分钟。在 ATOM 自己的日志之后是检查，这里只列一个候选（`2p1d` 打印的结论相同，另有 `ranks: 2p1d-c64 16`）：

```
the reuse check at 9a1d55e0105a8b8f296aca1e4140228360a288a1 (origin/feature/atomcompass_new), ATOM digest 691724f6a2d2a2d97f9443c4870917e3b129cbf70c2c7a4202852d03db2c320d: verdicts in <data dir>/search/reuse.json
1p1d: 1p1d, ROCm/ATOM recipes/DeepSeek-V4.1-Flash-PD.md, c256: P DEP4, D DEP8, MegaMoE (#778's sides)
  looked up in <data dir>/store
  roofline prefill: classified: the step roofline classifies every module of the model it builds
  roofline decode: classified: the step roofline classifies every module of the model it builds
  readings prefill: reuse: at their key in <data dir>/store
  readings decode: reuse: at their key in <data dir>/store
  state: searchable, 1 of 1 points searchable
  ranks: 1p1d-c64 12
```

然后是结果，表的各列见 ADVICE.md 的[第 4 步](ADVICE.md#4-read-the-results)：

```
1p1d | 64 | 37959.4 | 1555.5 | 530.06 | 308.49 | 0.423 | 3.274 | yes | yes | ungraded | analytical 59.4%, declared 40.6% | 0.0% | - | 1p1d | --backend atom --disable-health-check --disable-circuit-breaker --disable-retries | prefill 64, covered unknown; decode 64, covered unknown | -
2p1d | 64 | 28797.7 | 1175.5 | 537.03 | 363.91 | 0.286 | 3.227 | yes | yes | ungraded | analytical 59.8%, declared 40.2% | 0.0% | - | 2p1d | --backend atom --disable-health-check --disable-circuit-breaker --disable-retries | prefill 32, covered unknown; decode 64, covered unknown | -
Recommended: 1p1d at concurrency 64: 37959.4 tok/s/GPU, 1555.5 computed; p90 interactivity 530.06 tok/s/user, 308.49 E2E-normalized; p90 TTFT 0.423 s; p90 E2E latency 3.274 s.
Shape: 1p1d; router arguments: --backend atom --disable-health-check --disable-circuit-breaker --disable-retries.
Runner-up: 2p1d at concurrency 64: 28797.7 tok/s/GPU, 1175.5 computed; p90 interactivity 537.03 tok/s/user, 363.91 E2E-normalized; p90 TTFT 0.286 s; p90 E2E latency 3.227 s; the recommendation's 37959.4 tok/s/GPU against its 28797.7.
Confidence: ungraded; priced analytical 59.4%, declared 40.6%; 0.0% of steps extrapolated.
Laws: none; the step roofline alone priced every step.
```

每个点的指标和第 3、4 步的相同：寻优用同样的参数启动同样的部署。没有 SLO 时它推荐每卡吞吐最高的 1P1D；如果给 P90 TTFT 设一个介于 0.286 s 和 0.423 s 之间的上限，推荐就会变成 2P1D。`covered unknown` 表示没有校准给出覆盖的负载，而只用 roofline 时本来就没有校准。

## 与 2026-12-04 实验对照

2026-12-04 团队手工用只有 step roofline 的方式给同样两种形状计价，作为一次 56 个点的寻优里的第 3 和第 7 个案例，当时还没有 space 文件能指定这个后端（`/share_nfs/xingjche/dsv41roof`，点在 `summary/g08.jsonl` 里，标签 `k3_c64` 和 `k7_c64`）。它的指标按 InferenceX 的定义，由那里的 `bin/summ.py` 计算，吞吐的时间窗用 aiperf 的 benchmark 窗口：

| 形状 | 运行 | 时间窗 | 每卡吞吐 (tok/s) | P90 交互性 | P90 E2E 归一化交互性 | P90 TTFT (s) | P90 E2E (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1P1D | 本页 | 600 s | 37,959 | 530.1 | 308.5 | 0.423 | 3.274 |
| 1P1D | 2026-12-04，案例 3 | 3600 s | 45,480 | 558.7 | 234.5 | 0.346 | 3.669 |
| 2P1D | 本页 | 600 s | 28,798 | 537.0 | 363.9 | 0.286 | 3.227 |
| 2P1D | 2026-12-04，案例 7 | 3600 s | 34,077 | 558.5 | 280.9 | 0.259 | 3.634 |

两边对形状的排序一致：第二个 prefill 让每卡吞吐少四分之一（这里 24%，那里 25%），P90 TTFT 降低，decode 的交互性不变。具体数字的差别来自两次运行的不同：

- **时间窗**：这里 600 s，那里 3600 s。
- **树**：实验用的是 recipe 的 ATOM 合入本分支，带它自己的 MegaMoE 计价，激活按 A4W4；本树按 [#4547](https://github.com/jgong5/ATOM/issues/4547) 给 MegaMoE 计价，激活取 `MegaMxfp4MoEMethod.mega_quant` 指定的格式。
- **输入**：实验的读数是在 recipe 的 aiter 构建上实测的，KV 链路和 Store 条目拟合自一次真实的 c512 录制（`/share_nfs/xingjche/c512opt/fitsL/recL1_c512_c/`）；本页用的是第 1 步的占位值和 `nic-400g`。

## FAQ

| 现象 | 原因 | 怎么办 |
|---|---|---|
| 检查打印 `the step roofline refuses each step it is asked for, leaving these modules unclassified: <class> at <module> (<why>)` | roofline 没有该模块的计价公式（`compass/engines/atom/run/modules.py`），运行会拒绝每一步，成为一份覆盖报告 | 按类名查它的 issue：`gh issue list --repo jgong5/ATOM --state all --search '<class> unclassified'`，或查标题范围为 `compass(run.modules)` 的 issue：已关闭的会写明给它计价的提交，换用包含该提交的树；未关闭的是正在做的工作；查不到就新开一个，附上这一行、模型和参数 |
| 检查打印 `lacking memory readings: stale (ATOM src)`，`recorded '<digest>', this run reads '<digest>'` | store 里的读数是另一棵 ATOM 树启动时取的，显存预留可能不同 | 在这棵树上重新取，放进它的 `made by:` 行给出的新 store，即当前目录下的 `cal@<digest>/store`，并在 `RUN` 里指定这个 store |
| 2P1D 或 1P2D 启动时拒绝：`router_in_s is 6.103515625e-05 and router_s 6.103515625e-05; each hop through the router LP needs a positive lookahead, so 0 < router_in_s < router_s` | 树早于 [#4540](https://github.com/jgong5/ATOM/issues/4540)：没有 host law 时，进入 LP `router` 的一跳占满了路由的整个下限 | 换用包含 #4540 的树 |
| `deploy: the prefill instance exited before it answered`，其 `server.log` 以 `this deployment offloads no KV to a Mooncake Store and the run file has a mooncake_store entry` 结尾 | `PREFILL_ENV` 写成了多行，`deploy.sh` 只读第一行（[#4587](https://github.com/jgong5/ATOM/issues/4587)），`ATOM_KV_OFFLOAD` 没传到 prefill | 把 `PREFILL_ENV` 写在一行里，如第 0 步 |
| 2P1D 启动时拒绝 `deploy: router binary ... router source at .../atom/mesh: it differs from the tree's` | `ATOMESH` 指向用别的源码构建的路由，比如镜像里的 `/usr/local/bin/atomesh` | 从树里构建并导出它（[第 4 步](#4-xpyd2p1d)） |

寻优会遇到的拒绝见 ADVICE.md 的 [Traps](ADVICE.md#traps)。

## 限制

- **本案例的输入是占位值**：显存读数、Store 条目和 `nic-400g` 链路都是假设的（第 1 步）。它的数字只用来给两种形状排序，不代表任何真实部署的大小。
- **在空闲的数据并行 rank 旁边**，一步 MoE 路由到的不同 token 偏少，所以负载轻的 D DEP8 的 MoE 计价偏低（[#4568](https://github.com/jgong5/ATOM/issues/4568)）：64 个并发时，每步 0.690 ms，修正后为 1.054 ms，见 [#4547](https://github.com/jgong5/ATOM/issues/4547) 的测量。
- **不计 host 时间，每一跳都取下限**，这是设计如此：耗时主要在 host 上的形状，比如大量小的 decode 步，读出来会比实际快。
- **模型拒绝的形状**，比如本分支上 DeepSeek-V4.1 的 EPLB，在这里和用 law 时一样被拒绝（PD_CONFIG_SEARCH_zh.md 的 [FAQ](PD_CONFIG_SEARCH_zh.md#faq拒绝和卡住)）。
