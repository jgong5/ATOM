<!-- SPDX-License-Identifier: MIT -->
# Compass PD 配比 + 并行寻优指南

本指南从一份 P/D 分离部署的 recipe 出发，得到 Compass 为它仿真的各个配置，每个都带 SLO 标记，由你从中选择：起几个 prefill 实例、几个 decode 实例（P/D 配比，xPyD），以及每个实例的并行方式。Compass 不推荐任何配置。它把 `compass advice` 的参考文档 [ADVICE.md](ADVICE.md) 的步骤按 P/D 寻优的顺序排好，并走完一个完整案例：[最新栈上的 DeepSeek-V4.1-Flash](#完整案例最新栈上的-deepseek-v41-flash)。人和 agent 走同样的步骤；agent 另外先加载 [compass skill](../../.claude/skills/compass/SKILL_zh.md)，再加载 [compass-advice](../../.claude/skills/compass-advice/SKILL_zh.md)，并遵守 ADVICE.md 的 [With an agent](ADVICE.md#with-an-agent) 规则。[English](PD_CONFIG_SEARCH.md)。

## 寻优依据什么

- **只预测前向。** ATOM 的调度器、前缀缓存、API server 和路由作为真实代码跑在仿真时钟上，每一步的耗时由 step linear law 预测，law 拟合自真实服务在 GPU 上写下的录制（[设计文档](../../atom/compass/design/README.md)）。寻优只用 CPU，只有校准要用 GPU。不做校准时，寻优也可以只用 step roofline 给每一步计价，只需每一侧的显存读数：[ROOFLINE_zh.md](ROOFLINE_zh.md) 在 DeepSeek-V4.1-Flash 的 P DEP4 和 D DEP8 上走一遍，并说明它不计哪些时间。
- **law 按实例配置建键**：模型、平台、ATOM 源码，以及实例的引擎配置（`compass/engines/atom/run/step_grid.py::keyed`：TP 和 DP 宽度、专家并行、MoE 后端、capture 档位、投机解码方法、性能相关的环境变量）。键里没有实例个数，也没有并发，所以同一对 prefill、decode 配置上的所有 xPyD 共用这一对的 laws：实例个数只花 CPU，每种实例形状只校准一次。
- **一次寻优同时覆盖两件事。** 实例个数是一个维度的取值，某一侧的并行方式是另一个维度的取值（[第 1 步](#1-填写-space-文件)）；候选是它们的乘积，再减去 `exclude` 去掉的组合。
- **模型拒绝的形状也是结果。** DeepSeek-V4.1 拒绝流水线并行和上下文并行等（`atom/models/deepseek_v41/config.py::validate_runtime_config`）：检查会把这样的候选打印为 `refused`，附 ATOM 的原话，它不进入寻优。

## 0. 第一次寻优之前

按 ADVICE.md 的 [Before the first search](ADVICE.md#before-the-first-search) 准备：一个不挂 GPU 设备的容器、一个检出在集成分支头部的 clone、以及那些环境变量。一侧多于一个实例时，路由从这个 clone 构建：按 ADVICE.md 的 [xPyD 一节](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) 构建并导出 `ATOMESH`。用户部署的 ATOM 树的 digest 和头部的不同时，先读[在自己的 ATOM 版本上仿真](#在自己的-atom-版本上仿真)。

## 1. 填写 space 文件

ADVICE.md 的 [第 1 步](ADVICE.md#1-fill-the-space-file) 给出字段，以及把 recipe 的服务命令抄进 block 的规则；它的 xPyD 一节给出 P/D 的规则。对 P/D recipe：

- **两侧的命令**都写进 `common`：两侧命令共有的进它的 `args` 和 `env`，只属于一侧的进它的 `prefill` 或 `decode` block。
- **实例个数**是一个维度，每个取值是 `{"deployment": "<x>p<y>d"}`，即用户要比较的形状。寻优只覆盖列出的形状，不搜区间。
- **并行方式**，当用户要比较时，是第二个维度：每个取值是一侧的 block，放让这种形状与众不同的参数和变量，这些参数随之从 `common` 移出。每个取值是一种独立的一侧配置，因此要单独校准：

  ```json
  "dimensions": {
    "p": {
      "dep2": {"prefill": {"args": {"--tensor-parallel-size": 2}}},
      "dep4": {"prefill": {"args": {"--tensor-parallel-size": 4}}}
    },
    "shape": {"1p1d": {"deployment": "1p1d"}, "2p1d": {"deployment": "2p1d"}}
  }
  ```

  得到 `dep2-1p1d`、`dep2-2p1d`、`dep4-1p1d` 和 `dep4-2p1d`。recipe 为每种形状单独调的值，比如 EPLB 冗余专家数或 aiter 的调优变量（P DEP2 的 `AITER_MEGA_EP2_LARGE_TUNE`），放进同一个取值。block 里没有 aiter 构建这一项：一个 space 文件只读一个平台，即它的 `machine.stack`（`compass/tools/advice/space.py::_check`）。所以 recipe 用另一个 aiter 构建跑的形状，比如它的 P DEP4，要单独写一个 space 文件，`machine.stack` 设为那个构建的。
- **每个并发一个候选**，当 recipe 在不同并发下设不同的值时：一个 space 里的每个候选都跑 `workload` 列出的每个并发，而一侧多于一个实例时 `per_concurrency` 系数不能表达它，所以每个并发写一个 space 文件。
- **KV 链路和 Store。** `machine.network` 指定 KV 在节点间走的链路，`mooncake_store` 指定 Store 的计价条目，两者都拟合自这一对的 1P1D 录制（[第 3 步](#3-用-irsw4-校准每一对-pd-两侧)）。
- **实例从所在节点拿的值**作为 departure 写出，附原因，按 ADVICE.md 的 [What a space file leaves out](ADVICE.md#what-a-space-file-leaves-out)；多节点 recipe 还包括地址、端口、选卡、网卡和 Mooncake 传输变量，[模板](spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json) 逐条列出。
- **由用户决定的**要问，不能替用户选：recipe 没给的值。
- **集成分支头部不接受的设置**，不能提议作为 departure 去掉：它拒绝的，比如 DeepSeek-V4.1 的 decode TBO（`--enable-tbo all`，[FAQ](#faq拒绝和卡住)）；或者它不建模、检查却一声不吭放过的，比如 decode 侧大于 1 的 `--api-server-count`（[限制](#限制)）。用户的部署用到它时，按 compass skill 的[表](../../.claude/skills/compass/SKILL_zh.md#拒绝以及-compass-还不支持的特性)里对应的那一类处理：先对齐代码树，或者先让 Compass 支持它。只有用户自己明确说出来，才作为 departure 去掉，这时每个 decode 实例只开一个 API server。

## 2. 检查

```bash
compass advice SPACE OUT
```

什么都没校准时，没有点被仿真：每个候选停在 ADVICE.md [状态表](ADVICE.md#each-candidates-state) 中的某个状态，结果里每个点的行只有它的状态，没有指标，也没有 SLO 标记。同一对两侧上的所有形状得到同样的判定。P/D 候选某一侧缺 law 时，它的 `made by:` 是这一对 P/D 两侧的 IRSW4 校准：这一对的设计过的真实 1P1D 录制，用 IRSW4 的工具拟合（[LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799)、[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)）。它打印的是：

- 两侧的卡在一个节点内、space 给出 `calibration_config` 时，是一条 [`pair/calibrate.sh`](pair/README.md) 命令（ADVICE.md 第 3 步），它录制这一对并拟合两侧；
- 这一对超过一个节点时，是 `no calibrate.sh command:`，附它要的卡数和一个节点的卡数。

超过一个节点的一对，例如本页的这一对，由第 3 步手工校准。按打印原样汇报每个状态；refused 查 [FAQ](#faq拒绝和卡住)，并告诉用户。

## 3. 用 IRSW4 校准每一对 P/D 两侧

[#4483 的 Ruling](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129) 规定 P/D 两侧用 PerryZhang01 的 IRSW4（[#4479](https://github.com/jgong5/ATOM/issues/4479)）校准：这一对的设计过的真实 1P1D 录制，用 [pair/](pair/README.md) 拟合。两侧的卡在一个节点内时，`compass advice` 打印一条命令完成全部录制（第 2 步）；更宽的一对，例如本页的这一对，它打印为什么没有命令，下面的录制要手工做。每一项都占用目标机型的 GPU，按团队的分配规则（pit2 上是 `gpool` 租约，用完即释放）。把每一项连同卡数和完整案例里的耗时给用户看，用户同意后才启动。

| 录制 | 卡 | 完整案例中 |
|---|---|---|
| 目标栈的平台读数，按 QUICKSTART 的 [Environment](QUICKSTART.md#environment) | 两张空闲卡 | 2 卡，每个栈约 20 min |
| Cell B 录制：这一对的一个部署上跑设计好的各段 | P 的卡在一个节点，D 的在另一个 | 10 卡；两次录制，1.0 h 和 1.5 h |
| 负载录制：这一对在某个负载下，900 s | 同上 | 10 卡；两次，1.6 h 和 1.7 h |
| decode 侧的 step law：不另跑，从上面的录制拟合（第 4 项） | 不用卡 | 单独跑一个 D 单服务，按 wuhuikx/LLM-Booster#739 设计：8 卡，1 h |
| 每个并发：这一对在该并发下，900 s | 同上 | 10 卡，每次 1.5 到 2.5 h |
| 每一侧的显存读数 | 该侧的卡 | laws 齐了以后检查会打印命令 |

1. **Cell B 录制。** 各段由 IRSW4 的生成器产生（LLM-Booster#799 数据包的 `tools/recording/design/design_b.py`），按这一对的部署定尺寸。这一对的一个真实部署依次跑完各段，每段的客户端在录制旁边自己的目录里，放一份它的 `server.json`；设计上从空 Store 开始的段，开始前清空 Store：

   ```bash
   ATOMESH=$ATOMESH $T/scripts/compass/deploy.sh REC/real record --store $STORE \
     --prefill --gpu <P cards> --host <P node> --env <each P variable> -- <P args> \
     --decode --on "<ssh to D's node> docker exec <container>" --gpu <D cards> --host <D node> -- <D args> \
     --router -- <the recipe's router args>
   HARNESS_PYTHON=$REAL_PY MODEL=$MODEL TRACES=<segment>.jsonl $T/scripts/compass/client.sh \
     REC/<segment> --traces 0-<its last> --concurrency <its plan's> --duration 3600
   ```

   decode 侧只开一个 API server：`compass record` 拒绝更多（[#4411](https://github.com/jgong5/ATOM/pull/4411)）。
2. **负载录制**：同样的部署，一个 agentx 客户端在该负载下跑 recipe 的 traces，`client.sh REC/real --agentx --concurrency C --duration 900 --stop`。
3. **prefill 侧的 laws**，在 CPU 上：在 Cell B 和负载录制上跑 `compass fit host` 和 `compass fit steps`，用 [pair/](pair/README.md) 的 `fit.sh` 按 `dsv41.json` 的 prefill 拟合构造的参数，`router_s` 和 `kv_write_req_s` 作为声明的 hop；然后拟合它的 admit、start 和 wake 参数。前面有编码 ingress 时，比如 recipe 放在路由前面的分词 ingress，host law 改为每个并发拟合一次（第 5 项）。
4. **decode 侧的 step law**，在 CPU 上：在 Cell B 和负载录制的 `decode/` 上跑 `compass fit steps`，和 IRSW4 的 [recipe](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254) 拟合 DeepSeek-V4.1 的一样（`sD_A`，环境 `COMPASS_FIT_MOE_FOLDS=covered COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1`，约 54 min）。完整案例则用单服务设计校准得到它：在 decode 侧参数下的单个服务上做 [calib/README.md](calib/README.md) 的第 1 到 8 步。
5. **每个并发**，用该并发的录制：
   - 前面有编码 ingress 时，比如 recipe 的，拟合 ingress 项和 prefill 侧的 host law：在录制的 ingress 写下的 stamps 上跑 `compass fit ingress`，然后跑第 3 项的 `compass fit host` 加 `--ingress`，指向该项的文件。DSV41_MI355.md 的 [encoding ingress 一节](DSV41_MI355.md#the-encoding-ingress-in-front-of-the-router-the-c1228-recipe-3720) 给出 stamps、参数和这次拟合需要的东西：

     ```bash
     compass fit ingress REC/ingress.stamps --skip N --processes P --workers W \
       --metrics REC/atomesh_end.prom --out FIT/ingress.json
     compass fit host <item 3's records and flags> --ingress FIT/ingress.json --out FIT/prefill-host
     ```
   - decode 侧的 host laws（`compass fit host`）；打印的命令像 [`fit.sh`](pair/README.md#both-sides-laws-from-a-config-fitsh) 一样，用它的录制只拟合一次（[#4685](https://github.com/jgong5/ATOM/issues/4685)）；
   - KV 链路和 Store 条目：完整案例用自己的工具拟合，它们不在代码树里（`/share_nfs/xingjche/c512opt/fitL.sh`）；`scripts/compass/rdma_link.py` 可以用两个节点间的 benchmark 拟合链路。

law 的键包含录制所跑的 ATOM 源码，所以要在集成分支头部录制和拟合。寻优中的点开哪些 IRSW4 开关由 [#4693](https://github.com/jgong5/ATOM/issues/4693) 规定；完整案例每个点都开它的拟合写下的开关。

## 4. 寻优

现在或之后的会话里再跑一次 `compass advice SPACE OUT`：每个 searchable 的点被仿真（[ADVICE.md 第 2 步](ADVICE.md#2-run-the-search)）。用 step linear law 时，基准候选先单独跑，用自己的 space 和 OUT，和它的真实运行对照（第 5 步）之后，才仿真其他点。同时跑几个点，见 ADVICE.md [xPyD 一节](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) 的 **The ranks** 一条。

## 5. 相信排序之前

- **每一侧的外推占比。** 结果行的 `extrapolated share of steps` 统计所有 rank 上被 law 在支撑域之外定价的 step；`PYTHONPATH=$T python3 -m compass.tools.report.extrapolation OUT/runs/<point>` 按实例拆开，并给出每个组 step 的关键 rank。结果行的 `share per instance, beside its covered load` 和 `verdict on a side pair's laws, figures past 5%` 见 ADVICE.md [xPyD 一节](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) 的 **The results** 一条；其 law 没有任何 side pair 条目指名的一侧（如手工校准的一侧）显示 `covered unknown` 和 `-`。
- **基准候选对照它的真实运行。** recipe 自己的形状在它的并发下有真实运行。若真实运行由 `deploy.sh record` 产生，`scripts/compass/one_real.py` 打印该点的误差。若由 recipe 自己的启动脚本产生，没有引擎录制：按窗口比较它和该点的 aiperf 导出，做法同完整案例的 `bin/errtab.py`。真实运行遇到故障时，比如 Store 读失败（[#4505](https://github.com/jgong5/ATOM/issues/4505)），只比较故障之前的窗口。

## 6. 汇报

按 `compass advice` 的打印原样给出结果表，每个点带它的 SLO 标记，不挑任何一个（[ADVICE.md 第 4 步](ADVICE.md#4-read-the-results)），加上每一侧的外推占比、基准候选按窗口的误差，以及寻优遇到的每条 departure 和限制。

## 完整案例：最新栈上的 DeepSeek-V4.1-Flash

[spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json](spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json) 寻优 ROCm/ATOM [`recipes/DeepSeek-V4.1-Flash-PD.md`](https://github.com/ROCm/ATOM/blob/0d1da623a472abc3204f8aa98945573be0ebb5da/recipes/DeepSeek-V4.1-Flash-PD.md#latest-stack-setup-c512-c2048) 最新栈的这一对两侧，P DEP2 和 D DEP8，形状从 1P1D 到 6P2D，并发 512、768 和 1280。团队在一棵实验树上手工做过这次寻优，那棵树是 recipe 的 ATOM 树合入本分支；文件在团队 NFS 的 `/share_nfs/xingjche/c512opt/` 下，下面的路径都相对于它。脚本用来看参数，不是要运行的命令；它的 laws 按那棵树的 ATOM 源码建键，与集成分支头部的不同。

**space 文件。** 按第 1 步，从 recipe 的 DEP2 `start_p` 和 D 命令得到。D 命令给了两次 `--max-num-batched-tokens`；ATOM 的解析器取第二个，1024。`ATOM_KV_OFFLOAD_EXTRA_CONFIG` 是 prefill 实例 0 的，地址取案例 c512 1P1D 录制的：没有 block 能单独设定某个实例。Store 条目和链路是那次录制的（`fitsL/recP2D8b_c512/`），每个并发都用它，条目容量 256 GiB，即 recipe 在 c512 的 Store。案例给每个并发用了它自己录制的条目、链路和 host laws，并把每个条目的容量设为 recipe 在该并发的 Store（`irsw4/simIR.sh`，取 `gridq8.sh` 的 `STORE_GIB`）：c768 和 c1280 是 2 TiB，而它们的录制跑的是 384 GiB 和 640 GiB。一个 store 在一侧的键上只放一份 host law，所以按案例做 c768 和 c1280 的寻优，要每个并发一个 space 文件，各用自己的 store，以及该并发录制的条目，`capacity_bytes` 设为 2 TiB，并像 `simIR.sh` 写的那样不带 `capacity_by_client_run` 和 `clear_between_client_runs`：`capacity_by_client_run` 的第一个容量不等于 `capacity_bytes` 的条目，运行会拒绝（`compass/engines/atom/kv/mooncake_store_server.py::check_entry`）。

**检查**，在集成分支头部 `bb9941e4f`（2026-12-20），CPU 容器里，store 为空（下面的 `<store>`）。每个候选先打印它的 departures，然后：

```
  looked up in <store>
  law prefill: calibrate, requirement 1: no step linear law at its key, ... platform {'device': 'MI355X gfx950', 'software_stack': 'rocm 7.2.4 / aiter 41d4d8d7e / rccl 2.27.7', ...} at any aiter build, in <store>, ...
  law decode: calibrate, requirement 1: no step linear law at its key, ...
  readings prefill: measure, requirement 1: resolution names its answer: no entry for memory_readings(...)...
  readings decode: measure, requirement 1: resolution names its answer: no entry for memory_readings(...)...
  state: missing a law
    made by: no calibrate.sh command: it records both sides on one node, and they take 10 cards, where a node holds 8; a deployment across two nodes is not one command
```

最后一行是 `0 points searchable`。D 的 `--api-server-count 4` 一声不吭地通过了检查，但本分支不建模它：用到它的部署要等 Compass 支持（第 1 步）。

读到的平台是入库的那份，它的 aiter 不是最新栈的，所以第一次校准前要把目标机的平台读数放进 store。recipe 的 P 和 D 用两个不同的 aiter 构建：用 `--stack` 指定平台时，运行按每一侧自己的构建读它的 laws（[#4507](https://github.com/jgong5/ATOM/issues/4507)），案例的树在头部之前就带了这项改动。

**校准**，按第 3 步，在两个节点上，decode 侧的 step law 除外（第 3 项）：

1. **Cell B 录制**，P 在一个节点的两张卡上，D 在另一个节点的全部八张卡上（`gpool acquire -g 2,8`），D 一个 API server，Store 32 GiB。`perry/ours/goCB.sh` 申请租约并启动两侧和 Store；`perry/ours/recCB.sh` 跑录制和各段。`runsL/cbcal1` 有设计段 `sd`、`sp`、`b40`、`b48`、`ldp`、`ldl`、`ldl2` 和 `pb64`（`perry/ours/design_b8.py`）以及 `pbadd`（`design_pbadd8.py`）；`runsL/cbcal1c` 有 c64、c32、c16 和 c8 的 agentx 段，各 600 s，因为 cbcal1 在它们之前没能清空 Store 而重录。
2. **prefill 侧的 laws**：`perry/ours/fitCB.sh` 在 Cell B 录制和两次负载录制 `runsL/recP2D8b_c256`、`recP2D8b_c427` 上拟合：`compass fit host` 每个并发拟合一次，`--ingress fitsL/recP2D8b_c<C>/ingress.json` 指向 recipe 放在路由前面的分词 ingress 在该并发下的项，它由 `fitL.sh` 在该录制的 stamps 上用 `compass fit ingress` 拟合（stamps 由 `recL.sh` 用 `bin/ingress_stamps.py` 从 ingress 的计时行写出）；`compass fit steps` 加 `COMPASS_FIT_COPY_CONTENTION=load`，不加 `--keep-peer-tail`（加了它，`perry/ours/fitout/cbfit2/` 在这些录制上把 `prefill.peer_small` 拟合成 2.37 s）；然后是 admit 参数。输出到 `perry/ours/fitout/cbfit3/`：step law `0dbfda21825c`，c512、c768、c1280 的 host laws `1c27c06439b7`、`6aed8a79fbd7`、`e7b022bef62f`，以及 `switches.env`。
3. **decode 侧的 step law** `99ebcdbb7777`：一个 D DEP8 单服务上的单服务设计校准，第 3 步则从这一对的录制拟合它（`calD/calD_go.sh`；录制和拟合在 `calD/calD_f1_080215/`）。每个并发的 decode host law、链路和 Store 条目取自该并发的 1P1D 录制（`fitsL/recP2D8b_c<C>/`）。
4. **寻优前对照真实运行**，每个请求和它的真实请求配对（`perry/ours/val/`）：TTFT 均值在 c427 录制上 −9.2%，在 c512 录制上 −4.0%。

**结果。** `gridq8.sh` 把每个点作为 3600 s 的 `deploy.sh run`，经 `irsw4/simIR.sh`、在 `switches.env` 下运行，D 用 recipe 的四个 API server，跑在能建模它们的树上（`analysis/perryA_grid_metrics.jsonl`）：

| 并发 | 形状 | GPU | 每卡吞吐 (tok/s) | ITL p50 (ms) | TTFT p50 / p90 (ms) |
|---:|---|---:|---:|---:|---|
| 512 | 1P1D | 10 | 301,548 | 4.43 | 2,414 / 9,471 |
| 512 | 2P1D，recipe 的 | 12 | 279,598 | 4.48 | 411 / 894 |
| 512 | 3P1D | 14 | 240,984 | 4.49 | 308 / 618 |
| 512 | 3P2D | 22 | 158,011 | 3.83 | 296 / 619 |
| 512 | 4P2D | 24 | 145,079 | 3.83 | 253 / 511 |
| 512 | 5P2D | 26 | 134,103 | 3.83 | 235 / 464 |
| 768 | 1P1D | 10 | 323,194 | 4.50 | 16,512 / 22,449 |
| 768 | 2P1D，recipe 的 | 12 | 407,796 | 5.19 | 639 / 1,447 |
| 768 | 3P1D | 14 | 353,232 | 5.20 | 399 / 767 |
| 768 | 3P2D | 22 | 234,564 | 4.18 | 384 / 761 |
| 768 | 4P2D | 24 | 215,320 | 4.18 | 307 / 608 |
| 768 | 5P2D | 26 | 198,950 | 4.18 | 268 / 527 |
| 1280 | 2P1D | 12 | 551,010 | 6.29 | 5,015 / 12,529 |
| 1280 | 3P1D，recipe 的 | 14 | 536,606 | 7.01 | 773 / 1,621 |
| 1280 | 4P1D | 16 | 474,925 | 7.03 | 520 / 953 |
| 1280 | 4P2D | 24 | 346,653 | 4.70 | 507 / 1,012 |
| 1280 | 5P2D | 26 | 320,687 | 4.70 | 400 / 781 |
| 1280 | 6P2D | 28 | 298,624 | 4.71 | 344 / 674 |

每卡吞吐最高的是：512 并发下的 1P1D，768 并发下的 2P1D（即 recipe 在该并发的形状），以及 1280 并发下的 2P1D；它们的 TTFT p90 分别是 9.5 s、1.4 s 和 12.5 s。TTFT p90 上限设为 5 s 时，第一个和最后一个标记为未满足，在这两个并发下满足它的形状都有更多 prefill 实例。

对照 recipe 的真实运行（`analysis/errA*.txt`，仿真除以真实再减一）：c512 2P1D 全程，每卡吞吐 −1.1%，ITL p50 +5.5%，TTFT p50 +9.8%；c1280 3P1D 在 0 到 900 s 和 900 到 1800 s，分别为 −0.4% 和 −0.2%，+0.5% 和 +0.5%，+8.9% 和 +7.7%。真实的 c768 运行，以及 c1280 约 2,000 s 之后，遇到 Store 读失败（[#4505](https://github.com/jgong5/ATOM/issues/4505)），抬高了它们的 TTFT，任何仿真都不建模这一点。

## 在自己的 ATOM 版本上仿真

上面的步骤仿真的是集成分支头部所带的 ATOM。law 的键包含录制所跑的那棵树的 ATOM digest（`compass/engines/atom/run/__init__.py::atom_digest`），所以 law 只服务于和它的录制相同的 ATOM。完整案例就是这样仿真 recipe 自己的树的。它的记录是案例目录 `/share_nfs/xingjche/c512opt/` 下的 `ALIGNMENT.md`，下面案例的文件路径都相对于这个目录。

**什么时候需要**：用户的树打印出的 digest 和集成分支头部的不同。`scripts/compass/pair/digest.py` 不导入 ATOM 就能算出 digest。它读一个提交的 `atom/`，以及该提交里有的 LP 运行时和时钟 shim `compass/core/{runtime,time_shim,zmq_shim}.py`（按 `git archive` 导出到空目录 `$D`，和检查读头部的方式一样，`compass/engines/atom/run/__init__.py::committed_atom_digest`），以及一个 `run/__init__.py`，用其中的 `COMPASS_ONLY` 决定跳过什么：用这棵树自己的；树里没有 Compass 时用头部的：

```bash
mkdir -p $D && git -C $T archive <commit> atom \
  $(git -C $T ls-tree --name-only <commit> -- compass/core/runtime.py compass/core/time_shim.py compass/core/zmq_shim.py) | tar -x -C $D
python3 $T/scripts/compass/pair/digest.py $D/atom $T/compass/engines/atom/run/__init__.py
```

案例的结果，在 CPU 容器里：

| 树 | 提交 | digest |
|---|---|---|
| 集成分支头部 | `8aa293b5d` | `691724f6a2d2…` |
| recipe 实测的树 | `a118d04b8` | `7c7eaa116f95…`，用头部的 `COMPASS_ONLY` |
| 录制和仿真用的树 | `3ba91c202` | `8b5d3fa5abfa…`，即它的 laws 的 `source_root` |

**对齐树**是合入集成分支之后的用户树：用户的 ATOM 加上 Compass 和它的钩子，集成分支的其他东西都不要。`git merge-tree`（git 2.38 及以上）可以在动手之前看到它，不写任何分支：

```bash
git merge-tree --write-tree --name-only --no-messages <commit> origin/feature/atomcompass_new
git diff --name-only <commit> <the tree it prints first> -- . ':!*compass*'
git log --no-merges --format='%h %s' <commit>..origin/feature/atomcompass_new -- <file>
```

第一条打印合并后的树，然后是每个冲突文件；第二条列出合并改动的、Compass 路径以外的每个文件；第三条列出集成分支上、用户树里没有的、改过某个文件的提交。提交标题的 type 或 scope 带 compass（`compass…:`、`<x>(compass…)`，比如 `tests(compass)` 或路由的 `atomesh(compass)`）且不是合入 ROCm/ATOM 的，才算 Compass 的提交；合入 ROCm/ATOM 的提交带的是上游代码。然后 `git switch -c align-<name> <commit>`，再 `git merge origin/feature/atomcompass_new`，其中：

- **冲突**保留用户的行为和 Compass 的钩子，两边各加各的就都保留。案例里：`protocol.py` 改用 Compass 的 time shim，Mooncake 连接器两边的常量都保留，MoE 和 kernel 文件取用户的。
- **Compass 路径以外的文件**，按集成分支上改过它的提交分：只有 Compass 的提交，保留；只有其他提交，取用户的版本（`git checkout <commit> -- <file>`，用户树里没有的就删掉）；两类都有，保留 Compass 的部分，其余取用户的。后两类里，Compass 依赖的部分都保留。案例的依赖列在 ALIGNMENT.md 第 2 节：CAP-2（[#150](https://github.com/jgong5/ATOM/pull/150)）、路由的 fan-out 超时（[#478](https://github.com/jgong5/ATOM/pull/478)）、`--spec-decode-acceptance-rates`（[#1523](https://github.com/jgong5/ATOM/pull/1523)）、atomesh 构建戳（[#1153](https://github.com/jgong5/ATOM/pull/1153)）、offload 的 `lookup_would_defer` 时钟（[#3759](https://github.com/jgong5/ATOM/issues/3759)）、连接器工厂的延迟导入、V4.1 连接器拒绝的措辞、路由的 load guard 类型、agent-team 文档和测试。第三条命令什么都没列出的文件，是在某次合并的冲突解决里改的：案例的 `kv_store/scheduler.py` 只有 Compass 的时钟读取，保留。
- **然后要能跑起来。** 在对齐树上跑用户形状的 CPU 冒烟和 CPU 门禁。按设计会失败的测试只有两种：测集成分支上退回用户版本、又不是 Compass 依赖的功能的测试，以及测头部 digest 下入库 laws 的测试。测 Compass 依赖部分的测试失败，说明对齐丢了这部分：把它加回来。用户的 ATOM 在 Compass 底下变了的地方，在 Compass 自己的路径里、LP 运行时实跑代码之外修，digest 不变：案例的 `e24b6af82`、`33e0d1fdb` 和 `7c940caa2` 不在头部上，所以带同样功能的树需要类似的修改。用户引擎里按墙钟的等待（门禁的时钟 lint `tests/compass/test_clock_source_lint.py` 会指出）不占仿真时间：把它改到 `compass.core.runtime` 上会改变 digest，所以录制和仿真都用那个提交（`3ba91c202`）。

案例的每个判断都在 ALIGNMENT.md 第 2、4、5 节。对齐不用 GPU；案例的提交从 `a118d04b8` 到 `d235a70fb`，跨 3.5 小时。

**在它上面校准和寻优。** `compass advice` 只在头部运行：space 文件的 `commit` 必须是集成分支上的提交，digest 不同的树每个候选都被拒绝，`... has ATOM digest <its>, and the head, ..., has <the head's>: only the head is supported`（`compass/engines/atom/drive/reuse.py::refuse_another_tree`）。所以每一步用各自的命令跑，在对齐提交的 `snapshot.sh` 树上：

1. **校准**按[第 3 步](#3-用-irsw4-校准每一对-pd-两侧)，卡数和耗时见它的表。每个实例的 `run.json` 记下树的 digest（`host_key.atom`），拟合按它给 laws 建键（`compass/pricing/step/fit/samples.py`），运行按自己的 digest 查找（`compass/engines/atom/drive/runfile.py::law_readings`）。
2. **单独的 store**，每个 `--store` 都指向它，目标机的平台读数也放进去：案例的 `perry/ours/fitout/cbfit3/store`。用户树新增、而 `compass/engines/atom/run/step_grid.py::keyed_env` 不建键的变量，比如案例的 `ATOM_MEGA_MOE_QUANT`，不改变键：一个 store 的所有录制里它要取同一个值。
3. **每一侧的显存读数**：在该侧的卡上跑 `compass measure memory`，做法同案例的 `recL.sh`：这里没有检查会打印这条命令。
4. **每个点**：每一侧跑 `compass run --check`，然后 `deploy.sh run` 和 `client.sh`，做法同 USER_QUICKSTART 的 [Predict](USER_QUICKSTART.md#predict)，每个实例一个 `--prefill` 或 `--decode`，laws 用 store 里的 token 指定（`irsw4/simIR.sh`）。没有结果表：案例自己把网格的指标列成表。

**保持更新。** 合并只改了 `COMPASS_ONLY` 跳过的内容，或既没有改 `atom/` 下的 Python、也没有改 `compass/core/{runtime,time_shim,zmq_shim}.py` 里 LP 运行时和时钟 shim 的实跑代码时，digest 不变，它下面的 laws 都还能用：合并前后各跑一次 `digest.py`。案例的 `a925f8687` 合入 `647be38f0`，只改 Compass 路径，前后都是 `65213876eabd…`；`209a8fcc1`（decode law 的树，`calD/calD_go.sh`）和 `4eb110eb5`（网格的树，`gridq8.sh`）是 `3ba91c202` 之上的 Compass 工作，都打印 `8b5d3fa5abfa…`。合并带进其他 ATOM 文件时，按上面的分类处理；digest 仍然变了，就要重新校准。

**案例遇到的限制。**

- 没有 `compass advice`：没有候选状态、SLO 标记和 dashboard。
- Compass 的 op 级捕获没有跟上用户的模型代码：`compass measure ops` 和 step roofline 用不了；从录制拟合的 laws 不受影响（ALIGNMENT.md 第 4 节）。
- 路由是对齐树的 `atom/mesh`，从它构建，不是用户真跑用的二进制（ALIGNMENT.md 第 1 节）。

## FAQ：拒绝和卡住

| 现象 | 原因 | 怎么做 |
|---|---|---|
| `refused: ATOM's config: ValueError: DeepSeek-V4.1 runtime does not support decode TBO` | 模型拒绝这个设置（`atom/models/deepseek_v41/config.py::validate_runtime_config`） | 用户的 ATOM 能跑它时，仿真那棵树（[在自己的 ATOM 版本上仿真](#在自己的-atom-版本上仿真)）；用户的 ATOM 也拒绝它时，它的服务根本起不来：问用户实际服务用的是哪条命令 |
| `refused: ... does not support pipeline parallel` 或 `context parallel` | 模型拒绝这种形状 | 是结果：这个形状不进入寻优 |
| `--api-server-count 4 is among ATOM's arguments; its front-end workers record no response ids, ...` | `compass record` 拒绝多于一个 API server（[#4411](https://github.com/jgong5/ATOM/pull/4411)） | decode 侧用一个录制；本分支不建模多个 API server，案例的树建模了，所以用多个的部署要等 Compass 支持（[第 1 步](#1-填写-space-文件)），之后再校准 |
| `made by: no calibrate.sh command: ... take 10 cards, where a node holds 8` | 打印的校准在一个节点上录制这一对 | [第 3 步](#3-用-irsw4-校准每一对-pd-两侧)，在两个节点上手工做 |
| 并发 768 及以上的仿真点没有进展；aiperf 因连接被重置结束预热，路由日志有 `router LP: released ... has not reached the router` | 路由的 HTTP 监听用 std 默认的 backlog 128（`atom/mesh/src/server.rs`），开头的请求把它打满 | 本分支没有修复；案例的树把它设为 65535 |
| 运行拒绝，报 `... state 2 stacks, and one run reads one platform` | 两侧的 laws 跑在两个 aiter 构建上，而没有用 `--stack` 指定平台（`compass/engines/atom/drive/runfile.py::spec`） | 指定 `--stack`：每一侧就按自己的构建读它的 laws（[#4507](https://github.com/jgong5/ATOM/issues/4507)） |
| 真实运行的 prefill 日志在 Store 读取上出现 `error: -800` | Mooncake Store 读失败（[#4505](https://github.com/jgong5/ATOM/issues/4505)） | 只比较故障之前的窗口（[第 5 步](#5-相信排序之前)） |

ADVICE.md 的 [Traps](ADVICE.md#traps) 列出每次寻优都会遇到的拒绝。

## 限制

- 每侧只建模一个 API server：`compass/` 下没有代码建模一侧的多个 API server，`compass record` 拒绝大于 1 的 `--api-server-count`（[#4411](https://github.com/jgong5/ATOM/pull/4411)），检查却一声不吭地放过它。完整案例的树建模了 recipe 的四个。
- 打印的校准只用一个节点；超过一个节点的一对会打印为什么没有命令（[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)）。
- 不支持 early handoff 下的点（[#4426](https://github.com/jgong5/ATOM/issues/4426)、[#4430](https://github.com/jgong5/ATOM/issues/4430)）；除非 `ATOM_PD_EARLY_HANDOFF` 设为 0、prefill 开了 `enable_chunked_transfer`，或者 decode 的 TP 不是 prefill 的 TP 的倍数，ATOM 就在用它，用到它的部署要等 Compass 支持。手工跑时，有 router LP（带 `--dp-aware`，或一侧多于一个实例）的 `deploy.sh run` 能仿真它，但缓存命中 token 数不对；不带 `--dp-aware` 的 1P1D 会卡住，带 PP 的 prefill 会被拒绝。
- 不能单独设定一侧中的某个实例，Store 容量不随并发缩放，点运行之前不估计墙钟时间（ADVICE.md 的 [xPyD 一节](ADVICE.md#xpyd-x-prefill-and-y-decode-instances)）。
- [FAQ](#faq拒绝和卡住) 里的拒绝和卡住，有 issue 的附 issue。
