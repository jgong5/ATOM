> 本文件是同目录 `SKILL.md`（英文，agent 加载的版本）的中文翻译，内容一致。

# compass-whatif：用 Compass 做 what-if

本 skill 把"如果把 X 改了会怎样"变成一个站得住的仿真答案，X 是某个 ATOM 设置，或者 Compass 自己的某个假设。它负责其他 Compass skill 不管的这些事：
- 哪些 ATOM 配置影响性能、怎么影响（`reference/` 下的参数目录）；
- 每种改动在 Compass 里要花什么代价、Compass 到底会不会给它计价（`reference/coverage.md`）；
- 怎么读一个 what-if 的差值。

命令仍以指南为准：
- 单个 server：[USER_QUICKSTART.md](../../../scripts/compass/USER_QUICKSTART.md)；
- 手工 P/D：[PD_CONFIG_SEARCH.md](../../../scripts/compass/PD_CONFIG_SEARCH.md)；
- 搜索：[ADVICE.md](../../../scripts/compass/ADVICE.md) 加 [`compass-advice`](../compass-advice/SKILL.md) skill。

what-if 由入口 skill [`compass`](../compass/SKILL_zh.md) 转到这里。不是从它过来的，先加载它：它负责问用户选哪个后端，读以前的任务留下的经验，并记下这次学到的。本 skill、指南和代码不一致时，以代码为准，并告诉用户。

## what-if 的前提

- **Compass 只替换前向计算。** 调度器、KV 块管理、前缀缓存、API server 和 router 都是真实的 ATOM 代码，跑在仿真时钟上。所以改它们时，结果由代码本身仿真出来。
- **改动前向成本的设置，只能通过有计价的输入影响结果。** 这些输入包括：按配置键控的 step law、host law、显存读数（memory readings）、KV 链路文件、Store entry、接受率。
- **what-if 是两次仿真之差**，两次的 law、代码树、负载和 seed 都相同。它永远不是仿真减实测。基线（baseline）要先和它自己的那次实测对上。
- **每种改动都有一个档位**（tier）。代码依据见 `reference/coverage.md`：

| 档位 | 第一次仿真前要做的 GPU 工作 | 例子 |
|---|---|---|
| **free**（免费） | 无 | 负载、并发、P/D 实例数、router 策略和阈值、`--dp-aware`、调度开关（`--long-prefill-token-threshold`、prefill delayer、`--dp-load-balance`）、`--gpu-memory-utilization`、前缀缓存、强制接受长度、early handoff、`pd_admission`、chunked transfer、Store 容量、KV 链路 |
| **unpriced**（不计价） | 无，但也得不到答案 | `--cudagraph-mode`（模型支持 TR_HYBRID 时）、`--attn-prefill-chunk-size`、confidence schedule 以外的 `--dspark-config` 选项、`--spec-decode-kv-cache-dtype`、MoRI high-throughput 与 low-latency 之别、`--eplb-config` 的内容、`ATOM_MEGA_*`、不在键控列表里的 kernel 环境变量，它们改动 DeepSeek-V4.1 的 mono 条目时除外（见下）；Mooncake 传输层设置、多于一个 API server、Store owner 争用、EPLB 重平衡 |
| **readings**（读数） | 每侧起一次引擎：几分钟 | `--max-num-seqs`、`--max-model-len`、`--max-num-batched-tokens`（不改变录制时的 prefill token-graph 桶时）、截成前缀的 capture 列表（batch 上限仍在新列表之内时）、开关某个 offload connector，改动 DeepSeek-V4.1 的 mono 条目时除外（见下） |
| **calibration**（校准） | 录制加拟合：几个小时 | TP、DP、EP、DP attention、PP、DCP、PCP、TBO、KV dtype、block size、量化、投机方法或 K、扩大的 capture 列表、`--enforce-eager`、`--level`、MoE 后端、EPLB、键控环境变量（含 `AITER_LOG_LEVEL`、`OMP_NUM_THREADS`）、会改动 DeepSeek-V4.1 mono 条目的设置（见下）、换 ATOM 树、换平台或 host CPU |
| **refused**（拒绝） | 当前 head 上做不了 | mixed prefill-decode、dynamic chunking、SP > 1、decode 侧 PP、MoRI-IO 或 UMBP 传输、`power_of_two` 路由、router 限流器、前向中途发起 Store 加载、异步 Store 续租、保存模型逐请求状态的 Store（Kimi-K3；开了 `draft_window_state` 的 MiniMax-M3）、DSpark 的 confidence schedule（与强制接受长度互斥）；ATOM 自身还按模型拒绝某些设置（DeepSeek-V4.1：PP、PCP、DCP、decode TBO、不开 DP attention 的 DP、level 3 下的 TR_HYBRID 图模式、K 不等于 5 的 DSpark、relaxed MTP、`--spec-decode-kv-cache-dtype`；见 `reference/parallel.md` 的 "Model support"） |

  **DeepSeek-V4.1 的 mono 条目跨越各档。** 只有 ATOM 自己的 mono decode 生效时（单独生效，或与 hi monokernels 并存），它的键里才有这个条目；所以一个设置只要启用或停掉其中任何一条 decode 路径，或者改动条目里的某个字段，就会改变键，不管它在别处是哪一档：EPLB 下冗余专家大于 0 或 `ATOM_EPLB_DECODE_STATS=1`、`ATOM_DSV41_SIDE_STREAMS`、`ATOM_DSV41_MONO_HI`、KV connector（例如单个 server 上的 offload 层）、`ATOM_MONO_POLL_SLEEP_UNITS`、`ATOM_USE_CUSTOM_ALL_GATHER`、`--dspark-config` 的 `draft_kv_dtype`。改动了条目，就是 calibration；在哪些情况下会改动条目，见 `reference/coverage.md` 第 1 节。

  在 step roofline 后端下：凡是 calibration 档的改动都降为 readings 档；host 侧的改动完全不计价。

- **结果能说什么**：
  - 均值、中位数和吞吐可以直接说；
  - p90/p99 只能用多 seed 的均值说，而且要落在实测自身的区间里；
  - 饱和区可以说吞吐，不能说调度细节；
  - roofline 只能给排序，不能给绝对值。

## Compass 自己的假设

what-if 也可以改 Compass 计价时用的某个假设，而不是 ATOM 的某个设置。每个假设都是一个 `compass run` 参数，`deploy.sh run <run flags>` 会原样传下去；space 文件和环境变量都设不了它：

| 开关 | 改的是什么 |
|---|---|
| `--host-skip SEG[,SEG...]` | 点名的 host 段在每个实例上都算 0 s，P/D 两侧一样 |
| `--host-additive` | 每次前向计 host 段加上 device 时间 |
| `--kv-blocks-factor F`，或 `prefill=F,decode=G` | 每个引擎的 KV 池（或 P/D 每一侧的）乘以它的系数 |
| `--device-time-factor prefill=F,decode=G`，也可以只给一个键 | 每次前向的 device 秒数乘以它这一类（或它所在 P/D 侧）的系数 |

- 开关没有档位：除了基线的输入，它什么都不需要。它用不上的运行会拒绝它，并说明原因。
- 用了开关的运行就是 **what-if 运行**：run.json 和运行汇总写明它的 `what_if` 键，报告标题以 `what-if: <keys>` 结尾，所有评分器都会拒绝它，并点名每个键。只有它和基线之差才算结果。
- 换一份声明的输入（KV 链路、Store entry、接受率、router 的 CPU 队列、卡的 datasheet）是一个配置，不是开关。

每个开关的代码、拒绝条件和能说什么，以及怎样读出 KV 池是否无界，见 `reference/coverage.md` 第 10 节。

## 规则

入口 skill 的规则照样适用：
- 问用户，不替用户选；
- 没有用户同意不做 GPU 工作（pit2 上要持 gpool 租约）；
- 开跑前说清仿真要多久；
- 被拒绝本身就是结果；
- 按打印原样报告。

另外：

1. **先给每个改动定档，再承诺任何事。** 用 `compass run --check` 证明档位：它会列出每个缺的输入和每个变了的键字段。开关没有档位：检查它的基线。
2. **"unpriced"要明说。** 跑起来不等于有答案。不计价设置上跑出"没变化"，不能报告成"这个设置不重要"。用户的真实部署能跑、而这里被拒绝或不计价的设置，按入口 skill 的[表](../compass/SKILL_zh.md#拒绝以及-compass-还不支持的特性)里它的类别先支持，不用别的设置代替。
3. **一次只改一处。** 对照基线时，law、代码树、负载和 seed 都相同，每次都用全新的 server。交互作用单独跑一次。
4. **开跑前先说预期方向**（来自参数目录）。结果和预期相反，就是要用逐请求拆分去解释的发现，不能丢掉。
5. **注意代码树。** 只有 ROCm/ATOM main 才有的设置，要先对齐代码树（入口 skill 的[第 1 步](../compass/SKILL_zh.md#第-1-步和用户实际运行的对齐)）才能在这里仿真。两棵树默认值不同的设置会改变 law 的键，例如 `ATOM_TOKEN_GRAPH_SIZES`。

## 第 0 步：阅读

在 `origin/feature/atomcompass_new` 的 head 上，给用户看任何东西之前：

1. 通读 `reference/coverage.md`。
2. 用户提到的每个设置，读它在目录里的条目，以及 `reference/evidence.md` 里对应的行：
   - `reference/engine.md`：调度、批处理、CUDA graph、KV cache、投机解码、DP 放置、host 侧设置；
   - `reference/parallel.md`：TP、DP、EP、PP、DCP、PCP、EPLB、TBO、MoE 后端、量化、kernel 开关，以及各模型支持什么；
   - `reference/pd_store.md`：P/D 配比、KV 传输、Mooncake Store 和其他 KV 层；
   - `reference/router.md`：router 策略、前端，以及怎样给路由改动做归因。
3. 读对应路线的指南：
   - 单个 server：USER_QUICKSTART.md；
   - 手工 P/D：PD_CONFIG_SEARCH.md；
   - 搜索：ADVICE.md 和 `compass-advice` skill。

这些参考文件是在 65eb826a54 上核对的。head 有变化时，先读下面这条 diff，再引用档位：
`git diff 65eb826a54 -- compass/engines/atom/run/step_grid.py compass/engines/atom/run/mono_plan.py atom/models/deepseek_v41/mono/config.py atom/models/deepseek_v41/mono/hi_gate.py atom/mono/runtime/deployment.py compass/engines/atom/run/memory.py compass/pricing/step/step_grid_plan.py atom/benchmarks/results/metadata.py scripts/compass/deploy.sh`

`reference/coverage.md` 第 10 节不写 commit：按它引用的符号，对照 head 核对。

## 第 1 步：写清 what-if

和用户一起写下以下各项，取值都用用户给的：
- **基线**：
  - 模型；
  - 部署形态（单 server、1P1D、xPyD）；
  - 每侧的 ATOM 参数和环境变量（来自 recipe 或某次实测）；
  - 后端，以及它用的 law 或 store；
  - 平台。
- **负载**：负载本身、并发、时长。
- **改动**：每个写成 `设置: 原值 → 新值`，开关就写它的参数。
- **指标**：回答问题要看的指标（每卡吞吐、TTFT p50/p90、TPOT 或 ITL p50/p90、interactivity、命中率），有 SLO 就写上。

要搜很多 P/D 配比或并行布局，是 `compass-advice` skill 的事。本 skill 处理少数几个点名的改动，以及任何 what-if 的解读。

## 第 2 步：查每个设置

按目录条目告诉用户：
- 它控制什么、机制是什么；
- 对每个指标的预期方向；
- 它和哪些设置有交互；
- 依据是什么：实测、仿真，还是只读了代码。

最常出问题的交互：
- `--max-num-seqs` 和 `--max-num-batched-tokens` 决定可调度的 capture 梯子上限 min(max_num_seqs, MNBT // (1+K))。改动可能去掉某些 graph 档位，也可能需要新档位。
- batch 上限按每个 DP rank 计。
- early handoff 和 chunked transfer 互斥。仿真里 early handoff 需要 router LP：不带 `--dp-aware` 的 1P1D 会卡住（jgong5/ATOM#4426）；它报出的缓存命中 token 数不对（#4430）；PP prefill 会拒绝它。
- `--dp-aware` 会绕过引擎的 `--dp-load-balance`；P 池和 D 池共用一组 cache_aware 阈值。
- DeepSeek-V4 和 V4.1 会强制自己的 block size，不管 `--block-size` 怎么设。

## 第 3 步：定档和代价

按 `reference/coverage.md` 给每个改动定档，再在应用改动后对每一侧跑 `compass run <run flags> --check -- <ATOM args>` 证明它（P/D 的一侧用 `--check prefill` 或 `--check decode`，写法见 USER_QUICKSTART.md）。在同一次回复里给出这条命令，还没定的值留作占位符，并写明它要打印出什么才对应这个档位。告诉用户：
- **free**：不用跑任何 GPU 工作；
- **unpriced**：为什么不计价，以及怎样才能计价。通常要在新值下录一次校准并单独存放，因为没有任何键能把新旧两者区分开；或者明说做不到；
- **readings** 或 **calibration**：每条 GPU 命令按指南的写法给出，并写明占几张卡、要多久；
- **refused**：原样转述拒绝信息；
- **开关**：不用跑任何 GPU 工作；把它的参数加到基线的命令上。

## 第 4 步：设计运行

- **先跑基线。** 仿真录制时的配置和负载，再和它的实测比较：
  `PYTHONPATH=$T python3 scripts/compass/one_real.py REAL SIM`
  按入口 skill 的[基准检查](../compass/SKILL_zh.md#先检查基准)做。如果基线在要回答的指标上就对不上，先找到原因，再做任何 what-if；只有用户能决定带着误差继续，这时每个差值旁边都要写明。
- **除改动外一切相同**：law、代码树、负载、并发、时长、seed 都不变，每次都用全新的 server。
- **seed。** 看尾延迟，或者做任何路由 what-if，都要跑成对的 seed（4 到 5 个），比较均值。只有同时满足以下条件才算有变化：
  - 每一对的方向一致；
  - |Δ| > 约 2%；
  - 超过已验证的误差。
- **覆盖范围。** 并发、上下文长度或命中率离录制数据太远时，Compass 会外推而不会拒绝。要读出外推比例并说出来：
  `python -m compass.tools.report.extrapolation OUT/runs/<point>`
- **怎样表达改动**，详见 `reference/coverage.md` 第 5 节：
  - ATOM 参数放在 `--` 之后；
  - 一侧的环境变量放 `PREFILL_ENV` / `DECODE_ENV`，或某个实例的 `--env`；
  - `pd_admission` 和 chunked transfer 放 `PREFILL_KV_EXTRA` / `DECODE_KV_EXTRA`；
  - router 参数放在 `--router --` 之后；
  - KV 链路用 `--network`；
  - Store 容量改在 entry 的副本里；
  - 接受率用 `--spec-decode-acceptance-*` 或 `--acceptance-record`；
  - 开关是运行参数，放在 `--` 之前。
- **开跑前说墙钟时间**：用指南案例的时间，或者说"未知，一个点可能要几个小时"。

仿真跑在 CPU 上。在 pit2 上，纯 CPU 任务只能跑在 `gpool status` 的 `node groups` 行列出的功能测试节点上（gpu-pool 规则 15）。

## 第 5 步：读结果

1. 每个指标列出基线、变体和 Δ，标明后端和它能说什么。
2. 把每个 Δ 和第 2 步的预期方向对比。
3. 做归因：
   - 两次运行都跑 `python -m compass.engines.atom.report.split OUT`，得到每个请求的 queue、prefill、kv_transfer、decode；P/D 运行再跑
     `python -m compass.tools.report.bottleneck OUT`，它把这些合成一个会话的一轮；
   - 路由改动按 `reference/router.md` 的"How to attribute a routing change"：总命中、HBM 与 Store 的命中拆分、排队、各 rank 的均衡。
4. 读每次运行的信任表（`summary.json`、`report.html`）：
   - 覆盖报告；
   - 按方法分的秒数；
   - 拒绝项；
   - 未计入的 host 项；
   - 未测的跳；
   - 外推比例；
   - `memory_readings_assumed`。
5. 和预期方向相反的 Δ，或者依赖仿真没建模的东西的 Δ，本身就是发现，要按发现报告。

## 第 6 步：报告

按打印原样报告，每个数旁边标明后端和档位：
- 每个指标的基线、变体、Δ 和 seed；
- 拆分显示的机制，以及它是否符合预期方向；
- 用到的每个 unpriced 或未验证的设置、每个开关及它假设了什么，以及每处外推；
- 怎样能让结论更强：实测 A/B、在新值下校准，或者更多 seed。

## FAQ

| 情况 | 怎么做 |
|---|---|
| "我的部署里哪些设置重要？" | 按用户的模型和部署形态读目录的 Summary 表。先列有实测效果的设置，再列 free 的，最后列只能靠校准的，每个都标档位。先提议对 free 的做 what-if。P/D 部署已有仿真时，先看是什么限制了它：`python -m compass.tools.report.bottleneck OUT` 会给出每个部分，以及能检验它的开关（有的部分没有开关）。它没有判为 `ruled out` 的相邻 xPyD 只是候选：先仿真，再考虑真跑 |
| `--check` 对一个用户没打算改的变量报 `stale (env.X)` | 某个键控变量和 law 的录制值不同，常见的是 `AITER_LOG_LEVEL`。改成录制时的值，否则这个改动就算 calibration |
| 对 `--cudagraph-mode`（或其他 unpriced 设置）做 what-if，没有变化 | 正常：law 计的是录制时跑的 kernel。不在新值下校准，Compass 给不出答案 |
| 用户要的设置当前 head 没有：`git grep` 只在 ROCm/ATOM main、某个分支或未合入的 PR 里找到它（`--engine-decode-rank`，未合入的 ROCm/ATOM#4174） | 当前 head 仿真不了，要说清楚。和有它的那棵树对齐（路线 5），或者先开发支持（[入口 skill](../compass/SKILL_zh.md#拒绝以及-compass-还不支持的特性)）。相近的设置不能代替它的答案 |
| `reference/router.md` 标为未验证的 router 设置（`agentic`、`least_load`、`--dp-aware-pools`、session 相关参数、`--kv-events`、gRPC worker） | 开跑前说明：没有任何东西拒绝它，但当前 head 上还没有仿真用过它，或者它的路径仍走墙钟时间。结果按未验证报告 |
| 只有一个 seed 的尾延迟（p90/p99）变了 | 不算结果。跑成对 seed、比较均值，并引用实测自身的区间 |
| 变体更快，但拆分显示收益落在这个改动碰不到的阶段 | 检查两次运行是否只差这一个改动：全新 server、相同 seed、相同的负载片段。否则前缀缓存状态和预热会不同 |
| 一次要改好几处 | 先逐个改，再一起改；交互作用单独跑一次 |
| "如果 prefill 快 20%、host 时间为 0，或者 KV cache 无限大，会怎样？" | 用开关（Compass 自己的假设）：`--device-time-factor prefill=0.8`、带上要跳过的段的 `--host-skip`、调大 `--kv-blocks-factor F` 直到 KV 池从不被占满（`reference/coverage.md` 第 10 节） |
| `one_real.py` 或 `validate` 拒绝变体："it is a what-if run, which no real run can match" | 正常：变体用了开关。拿基线和它的实测比；变体只报告它和基线之差 |
| 问题是 P/D 配比 | x 和 y 都是 free。读 `reference/pd_store.md` 的"Choosing the P/D ratio"；要比较很多配比就用 `compass-advice` |

## 例子：把 LLM-Booster #945 的路由组当作 advice 点（S1）

- **基线**：DeepSeek-V4.1-Flash 2P1D（P 为 2× DEP2 带 EPLB，D 为 DEP8），Mooncake Store，AgentX c512，3600 s，走 HTTP router。A 组就是 #945 真跑的 A 组（brecAx2）：recipe 的 router，cache_aware 1.0/0/1.0，DP rank 由引擎选。law 来自 IRSW4 的 side pair，在 557e58f305 上录制，录制前得到了 owner 的同意。
- **问题**：#945 里能仿真的每个路由组，对吞吐、命中拆分、ITL 和 P 侧各有什么影响。
- **档位**：每个改动都是 router 参数，或者 P 侧的 `--dp-load-balance`、`--long-prefill-token-threshold`，所以都是 free，沿用同一套 law 和读数。所有组在一个 `compass advice` space 里跑完：每组是一个点，通过它的 `router` 和 `prefill` 块设置，`seeds` 为 0 到 3（topic 23，D171）。
- **偏离**（相对真跑的各组，写在 space 和 #945 的报告里）：
  - 用 HTTP router 和 frontend 代替 gRPC Session；
  - 用 AAC 代替 pit2；
  - 用 aiperf 1.0.9 代替 0.12.0；
  - P 侧关掉前向中途的 Store 加载，仿真的 Store 会拒绝它；
  - KV 池在 P 侧是真跑的 -5.5 %，D 侧是 -1.1 %。
- **基线核对**（`one_real.py`，A 组 seed 0 对 brecAx2，seed 1 到 3 相同）：
  - 吞吐（-3.0 %）和总前缀命中（96.6 % 对 96.7 %）站得住；
  - A 组在这几项上偏离实测：TPOT p90 -6.8 %（实测自身的区间 -1.8 到 +3.0 %），E2E p50 +37.9 %（实测 ±1 %），TTFT（p90 4.9 s 对 1.5 s：HTTP 传输，加上一段它解释不了的残差，见 [jgong5/ATOM#5622](https://github.com/jgong5/ATOM/issues/5622)），HBM 占比（53.7 % 对 56.6 %）；
  - 所以 A 组没有通过验证：ITL、E2E 和 TTFT 都未经验证，p90 都不能当结论，下面的差值都是相对仿真的 A 组。
- **预期**（来自 `reference/router.md`）：亲和路由会把命中从 Store 挪到 HBM，总命中不变；由 router 选 decode rank（`--dp-aware`）会因为 D rank 不均衡而推高 ITL。
- **仿真结果**（4 对 seed；四个 seed 同号、且均值超过 2 %（命中占比超过 1 个点）才算变化）：
  - 除 DS（B 加 prefill `dp_sticky`）为 -5.7 % 外，每组吞吐都在 A 的 1 % 以内，总命中不变；
  - 命中从 Store 挪到 HBM：DS +39.3 个点，B4096 +19.2，B +18.9，BRR +18.6，I88a +17.4，Aps +15.6，B1125 +9.5；C、Alr、Alt 不变；
  - ITL p50：BRR +3.5 %，B +3.0 %，B4096 +3.0 %，DS +2.5 %；不带 `--dp-aware` 的组都在 0.1 % 以内；
  - P 侧（排队加 prefill，均值）：I88a -14.3 %，Aps -11.2 %，B1125 -7.0 %，Alr -2.5 %；DS +215 %，B4096 +10.3 %，B +6.0 %，BRR +4.6 %，C +4.2 %。
- **解读**：能说的是相对仿真 A 组的差值：命中拆分、ITL p50 和 P 侧，而且都以上面的偏离为前提。A 组的 TPOT 偏离时，ITL 仍未经验证；P 侧是在没有前向中途 Store 加载的情况下跑的。只有 B 组有真跑：它的命中挪动 +18.9 个点，和真机 B 在 3600 s 时的 +16.2 到 +16.6 个点相差超过 #945 的 1.9 个点命中拆分误差；它的 ITL p50 是 +3.0 %，真机是 +3.4 %。其他组的差值只是模型给的。
- **运行**：AAC `/shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit/points/<arm>-s<seed>/`；结果表和配对差值在 [jgong5/ATOM#5421](https://github.com/jgong5/ATOM/pull/5421) 的 `spike/s1_routing/results/`；报告在 [LLM-Booster #945](https://github.com/wuhuikx/LLM-Booster/issues/945#issuecomment-8005679140)。
