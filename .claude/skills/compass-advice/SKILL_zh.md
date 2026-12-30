> 本文件是同目录 `SKILL.md`（英文，agent 加载的版本）的中文翻译，内容一致。

# compass-advice：用 compass advice 做配置寻优

寻优由入口 skill [`compass`](../compass/SKILL_zh.md) 转到这里。不是从它过来的，先加载它：它会读以前的寻优留下的经验，
并记下这次学到的。

[`scripts/compass/ADVICE.md`](../../../scripts/compass/ADVICE.md) 是指南：每一步的命令和它的输出。
本 skill 讲 agent 按什么顺序走指南、问用户什么、报告前检查什么。本 skill 和指南或代码不一致时，以指南和代码为准，
并告诉用户。

## 寻优依靠什么

- Compass 替换前向计算。每一步的耗时由空间文件的后端给出：step linear law（用真实服务在 GPU 上录的记录拟合），
  或者只用 step roofline。寻优本身在 CPU 上跑，不用 GPU 设备。
- law 按实例配置建 key：模型、平台、head 的 ATOM digest，以及 `keyed` 从单个实例的 ATOM 参数和环境变量读出的引擎配置，
  它读哪些见 [calib/README.md](../../../scripts/compass/calib/README.md#1-which-variables-re-key-the-laws-and-the-readings)；
  其他参数和变量不改变 law 的 key。x 和 y 也不改变 key，所以一对 P/D 两侧的一次校准，覆盖这一对上的所有 xPyD 形状
  （[D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)）。
  某一侧换了 TP、DP 或 EP，就是另一个 key，要另做校准。
- 用 step roofline 时（`"backend": "step_roofline"`），不查 law：每个点用每一侧的显存读数，不做校准，只和同一次
  寻优的其他点比较，不打分（[ROOFLINE_zh.md](../../../scripts/compass/ROOFLINE_zh.md)）。一次寻优两种后端都用，各做
  各的（见[两种后端](#两种后端)）。

## 规则

1. **先问场景；其余只问，不替用户选。** 场景、并发、SLO，以及每一处偏离 recipe 的地方，都由用户定；场景 1 里，形状和每一侧
   的并行方式也由用户定。用户没给的值就是要问的问题，模板里有值也一样。场景 2 和 3 里，布局和实例数由搜索决定：不要
   问，没有用户同意也不要缩小搜索范围。
2. **用户不点头，不动 GPU；寻优本身不用 GPU。** 搜索和它的候选都在 CPU 上跑。GPU 只用来做校准或读数；用户没有真跑时，做一次[基准](#先检查基准)的真跑；
   报告之后，用户想核对时，对选出的配置做一次真跑。不用真跑比较候选。每条命令都要给出它占的卡和时间：按打印的写，打印 `unknown` 就写 `unknown`，或者写完整
   案例的时间并注明是那个案例的。用户同意后在后台启动，不等它；在 pit2 上要持有 gpool 租约
   （`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`），跑完就释放。
3. **拒绝也是结果。** 原样报告，再按入口 skill 的[表](../compass/SKILL_zh.md#拒绝以及-compass-还不支持的特性)里它的类别处理：用户的部署在用、而 Compass 缺的特性，
   要先支持，不作为偏离去掉，也不把候选排除在外。没有用户同意，不改 key、law 或空间文件去绕过拒绝。
4. **按打印的报告**，不加自己的判断：每个点都带上它的 SLO 标记、评分状态和外推 step 占比。场景 1 不挑任何一个，由用户
   选择（[D111](../../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up)）。
   场景 2 和 3 的推荐就是用 step linear law 搜索时 cell 的最后一行，它写明找到的最佳配置
   （[A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget)）：给出它，说明其他部署是都被界排除了，
   还是有的仍 open。除了[从瓶颈提出候选](#从瓶颈提出候选)里仿真过的点（要注明来源），不另外加自己的选择。没有仿真点满足
   SLO 时，这一行写的是 TTFT p90 最低的点：这时没有推荐，要说明没有点满足。
5. **推荐以 step linear 的结果为准。** law 由真实录制拟合，它的点和真跑的误差比 step roofline 的小；step roofline 是不含
   host 时间的理想情况。roofline 的结果不能作为推荐，只作为理想值参考，和 step linear 的结果并列给出
   （见[两种后端](#两种后端)）。
6. **只在同一个并发下比较，并发指整个部署的总并发。** 每个形状，不管 1P1D 还是 xPyD，都在用户问的并发下仿真，不乘 prefill 或 decode 的实例数，
   也只和这个并发下的点排名。表里有几个并发时，一个一个看；它的 frontier 跨所有并发。

## 首先：选场景

读文档、写空间文件、运行命令之前，先用一个问题让用户从下面三种场景里选一种。用户的话已经说明是哪一种时，不用再问，
但要告诉用户你按哪一种做、为什么。

| | 用户给什么 | `compass advice` 做什么 | 空间文件 |
|---|---|---|---|
| **1. 指定配置** | 每个配置都写全：几个 P、几个 D 实例，每一侧的并行方式（TP、attention 用 TP 还是 DP、MoE 用 TP 还是 EP、PP、P 侧的 PCP、DCP） | 只仿真这些配置 | `dimensions`，每个值是一个完整配置，带 `deployment` `<x>p<y>d` |
| **2. 指定 GPU 数** | 最多几张 GPU；要限制机器数时再给机器数 | 自动生成布局和实例数，给出这么多 GPU 以内找到的最佳配置 | `budget`：`gpus` 按用户给的写；`nodes` 按用户给的写，没给就写放得下的最少机器数 |
| **3. 不做限制** | 布局、实例数、GPU 数都不给 | 自由搜索布局、实例数和 GPU 数，给出找到的最佳配置 | `budget`，大到再加大也不可能更好（见下） |

“最佳”指同一个并发（规则 6）下，满足 SLO、没有拒绝的点里，每 GPU 吞吐最高的那个。

然后只问该场景还缺、用户又没说的：

- **每种场景都要**：并发、负载、recipe 和 SLO，以及入口 skill 的[第 1 步](../compass/SKILL_zh.md#第-1-步和用户实际运行的对齐)查出缺的每一项：
  先有用户的代码版本和设置，再写空间文件。后端不用问，两种后端各做什么见[两种后端](#两种后端)。问 SLO 之前，
  先读 [ADVICE.md 第 1 步](../../../scripts/compass/ADVICE.md#1-fill-the-space-file) 里 `slo` 那一行，再按它说明在这个
  场景下不写 SLO 意味着什么。
- **场景 1**：列出的配置里没写清的部分。不要自己补实例数或并行方式。用户给了布局、没给实例数，且负载是 AgentX 时，
  建议用 [定规模搜索](../../../scripts/compass/ADVICE.md#a-sized-search-pd)（`"deployment": "pd"`）：它先估出 N\*，即
  该并发下能稳定运行的最少 GPU 数，再在附近搜实例数。
- **场景 2**：告诉用户，搜索只把 G 当上限：它给出 G 张 GPU 以内的最佳配置，可能用得更少。其中正好用 G 张的点并不是 G 张
  时的最佳：搜索会跳过界不超过更少 GPU 上已找到的最佳值的部署，而且一旦某个 level 满足了 SLO，就只往下走。用户必须
  用满 G 张时，就列出用 G 张的配置（场景 1）。
- **场景 2 和 3**：不要问布局和实例数，它们由搜索决定。

**不做限制的搜索**会逐步放大 `budget`，直到再加大也不可能更好：怎么做、什么时候无法证明，见
[A budget search 的 No GPU limit](../../../scripts/compass/ADVICE.md#a-budget-search-budget)。无法证明时，请用户给出要搜的
最大预算，并说明在它里面找到的最佳配置没有得到证明。报告时写明试过的最大 GPU 数。

### 两种后端

| | step roofline | step linear law |
|---|---|---|
| 给出什么 | 理想情况：不含 host 时间，每一步按 roofline 计价 | 预测值：用真实录制拟合的 law 计价 |
| 需要什么 | 显存读数 | 显存读数，以及每种布局的校准 |
| 在场景 2 和 3 里的作用 | 先跑：哪些布局被界排除，哪些值得校准 | 后跑：排名和推荐 |

场景 2 和 3 在[基准](#先检查基准)达标之后，按这个顺序做：

1. 用 `"backend": "step_roofline"` 搜这个空间，写到 ROOF_OUT。
2. 用 step linear law 搜同一个空间，加 `--roofline ROOF_OUT`。有 law 的布局直接仿真；缺 law 的布局会标为
   `bounded out`、`past 1 + s`、`no bound` 或 `open`。
3. 用户同意后，按界从高到低校准 `open` 的布局（第 3 步），再搜一次。
4. 看最佳点被什么限制，仿真没有被排除的相邻配置（见[从瓶颈提出候选](#从瓶颈提出候选)）。
5. 把 step linear 那次搜索的最后一行和这些点里最好的那个作为推荐。

排除一个布局只能依据它的界，不能依据它在 roofline 里的名次：roofline 可能把布局的先后排错。还有布局 `open` 时，推荐只是
已有 law 的布局里最好的，要同时列出仍 `open` 的布局。一个 law 都没有时，不给推荐：只把 roofline 的排序作为参考报告，并
说明校准需要什么。场景 1 也默认用 step linear；用户明确只要 roofline 时照做，并注明是理想情况。

**开始前先说明范围**，用几行写清：哪种场景、哪些并发、SLO、后端，以及每个限制是谁定的（用户、recipe 还是 Compass）。
不要自己加限制。Compass 自身的限制有：场景 2 和 3 和定规模搜索一样，只能用 AgentX 负载（`"select": "agentx"`），
所以别的负载只能搜指定配置；场景 2 和 3 里，布局的宽度和每个 cell 仿真的点数，按
[A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) 的 *The layouts* 和 *The ceiling* 所写，
没有显存读数的布局，或用 step linear law 时没有 law 的布局，在用户同意测量之前不仿真。PP 从 1 到 8 的每个宽度都会列出，
但多数模型只有其中几个宽度的读数：要说明哪些宽度缺读数。decode 侧只能是一段：超过一段 ATOM 会拒绝。

## 第 0 步：先读

在 `origin/feature/atomcompass_new` 的 head 上读：

- `scripts/compass/ADVICE.md` 全文：空间文件、各个状态、校准命令、结果、xPyD、常见坑。
- 寻优 P/D 配比或一侧的并行方式时，[`scripts/compass/PD_CONFIG_SEARCH.md`](../../../scripts/compass/PD_CONFIG_SEARCH.md) 全文（中文版 [`PD_CONFIG_SEARCH_zh.md`](../../../scripts/compass/PD_CONFIG_SEARCH_zh.md)）：
  按 P/D 寻优的顺序排好的 ADVICE.md 步骤、用 IRSW4（这一对的设计过的真实 1P1D 录制，用 IRSW4 的工具拟合）手工校准一对 P/D 两侧，以及最新栈上 DeepSeek-V4.1-Flash 的完整案例。
- 用户部署的 ATOM 树的 digest 和 head 的不同时，读 PD_CONFIG_SEARCH.md 的
  [在自己的 ATOM 版本上仿真](../../../scripts/compass/PD_CONFIG_SEARCH_zh.md#在自己的-atom-版本上仿真)：
  `compass advice` 拒绝这样的树，对齐和校准都手工做。给用户看对齐的预览和每一项校准（卡和时间）；用户同意前两样都不启动。
- 用 step roofline 时，[`scripts/compass/ROOFLINE_zh.md`](../../../scripts/compass/ROOFLINE_zh.md) 全文：它不计哪些
  时间、读数，以及作为一次寻优的案例。
- `scripts/compass/USER_QUICKSTART.md`（CPU 容器）和 `scripts/compass/QUICKSTART.md`（GPU 容器、变量、平台读数）。
- `atom/compass/design/19_adoption.md` 的 D109 到 D123：命令、空间文件、结果、复用检查和 xPyD。
- [`scripts/compass/pair/README.md`](../../../scripts/compass/pair/README.md)：
  IRSW4 的拟合工具。
- [`scripts/compass/calib/README.md`](../../../scripts/compass/calib/README.md)：完整案例的 D 侧用的单机设计校准。
- 模型自己的指南，比如 DeepSeek-V4.1-Flash 在 MI355X 上的
  [`scripts/compass/DSV41_MI355.md`](../../../scripts/compass/DSV41_MI355.md)，或 MiniMax-M3.1-Flash
  在 pit2 上用 `scripts/compass/pit2/` 的脚本做 1P1D 寻优的 [PIT2.md](PIT2.md)。

## 第 1 步：从 recipe 写空间文件

从 `scripts/compass/spaces/` 下最接近需求的模板开始；cell X 的模板（`deepseek-v4.1-cell-x-mi355x-pit2.json`）
是 DeepSeek-V4.1-Flash 的 xPyD。每个字段按
[ADVICE.md 第 1 步](../../../scripts/compass/ADVICE.md#1-fill-the-space-file) 填：

- 每个值取自 recipe 或用户真跑的命令，取不到的就问（规则 1）；
- 每一处偏离都写上原因，按
  [What a space file leaves out](../../../scripts/compass/ADVICE.md#what-a-space-file-leaves-out)
  和 [What the user decides](../../../scripts/compass/ADVICE.md#what-the-user-decides) 写；不能用偏离去绕过 Compass 缺的特性（规则 3）；
- PD 配比写成一个形状维度，每个值是 `{"deployment": "<x>p<y>d"}`，两侧只在 `common` 里写一次；并行策略写成
  设置某一侧 TP、DP 或 EP 参数的取值；
- recipe 里某个值随并发变化时，每个并发一个候选：一侧多于一个实例时，`per_concurrency` 会被拒绝；
- 场景 2 和 3，给 GPU 和节点预算、不列形状和实例数：用 `*-budget-*.json` 模板，按
  [A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) 填写，`mooncake_store` 每个 prefill
  world 一个 entry，chunk 与其 world 的 entry 不符的 prefill layout 按名字另给一个 entry，
  `margins` 只在用户要放宽某个 margin 时写；
- `backend` 不写，即用 step linear law，推荐以它为准；场景 2 和 3 里先跑的那次搜索，或用户明确只要 roofline 时，写
  `step_roofline`。

## 第 2 步：检查

按 [Before the first search](../../../scripts/compass/ADVICE.md#before-the-first-search) 准备：head 上的
clone、不带 GPU 设备的容器、空间文件里的每个路径都挂进容器，xPyD 还要用这个 clone 编译的 `ATOMESH`。然后运行
`compass advice SPACE OUT`，按打印的报告每个候选的状态：
[Each candidate's state](../../../scripts/compass/ADVICE.md#each-candidates-state) 列出了所有状态。同一条命令会在
CPU 上仿真每个可搜索的点，一个点可能要几个小时：有可搜索的点时，运行前先告诉用户。所以用 step linear law 时，先让基准的空间文件单独走完
第 2 到第 4 步（[先检查基准](#先检查基准)），基准达标后再跑寻优的空间文件。

## 第 3 步：用 IRSW4 校准

`"backend": "step_roofline"` 时跳过：没有候选缺 law。缺读数的点会打印它的 `compass measure memory` 命令：给出卡和
时间（[ROOFLINE_zh.md 第 1 步](../../../scripts/compass/ROOFLINE_zh.md#1-显存读数)），用户同意后才启动，然后到
第 4 步。

[#4483 的裁决](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129) 规定用 IRSW4 校准一对
P/D 两侧。IRSW4 是 PerryZhang01 的校准方法（[LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799)、
[D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)）：这一对的 Cell B 设计 1P1D 录制，用 IRSW4 工具拟合。两侧的卡在
一个节点内、space 给出 `calibration_config` 时，`compass advice` 打印这一对的一条 `pair/calibrate.sh` 命令：
按打印的原样展示它、它要求设置的节点变量（`STORE_RESET`、`RAILS`、`HARNESS_PYTHON`）和它的 GPU 时间（IRSW4
的案例约占一个节点 4.5 小时）。更宽的一对，它打印为什么没有命令，录制手工跑。

cell X 这一对和 IRSW4 录的参数逐项相同，它等 [#4691](https://github.com/jgong5/ATOM/issues/4691)，即
[#4492 的裁决](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711) 规定的复现：把 IRSW4 的 law
重新建 key 到 head，并用一次真跑检查。其中的重新建 key 不是本 skill 的步骤。
它进分支之前，cell X 和其他对一样走下面的手工路线；也告诉用户可以选择等那个任务。

向用户展示手工路线，每一步都给出卡和它在完整案例里的时间：

1. **这一对的录制**：IRSW4 的设计段，按这一对的部署生成，用这一对的 `deploy.sh record` 跑，另加两个并发下的高负载
   1P1D 录制。这一对放得进一台机器就用一台，放不下就用两台。完整案例：P DEP2 用 2 卡，D DEP8 用 8 卡，两台机器，
   Cell B 录制约 2.5 小时。
2. **拟合**，在 CPU 上：IRSW4 工具按它的 README 给的顺序和参数跑，P 侧的 host law 带上 stated hop；D 侧的 step law
   用 `compass fit steps` 在这些录制的 `decode/` 上拟合，和 IRSW4 的
   [recipe](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254) 拟合 DeepSeek-V4.1 的一样
   （`sD_A`，约 54 分钟）；D 侧的 host law 用 `compass fit host` 在这一对的一次录制上拟合。完整案例的 D 侧 step law
   则来自单服务设计校准，
   [calib/README.md 第 3 节](../../../scripts/compass/calib/README.md#3-the-steps-with-their-commands)：一台 D DEP8
   服务，8 卡，连同冒烟录制约 1 小时。
3. **每一侧的内存读数**：用检查打印的 `compass measure memory` 命令。

每个 GPU 步骤都要在它的机器上单独跑。之后再运行 `compass advice SPACE OUT`，可以过一阵再跑，也可以在新会话里跑，
SPACE 和 OUT 不变。

预算空间用 step linear law 时，只校准界没有排除的 layout：按
[A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) 加 `--roofline` 运行，把每个 `open`
layout 的命令按最高界从高到低给用户看；`bounded out` 或 `past 1 + s` 的 layout 不用校准。每次校准之后，先用不变的
SPACE 重跑，再放宽 margin。

## 第 4 步：寻优

一对的两侧都在各自的 key 上之后，这一对上的所有形状都可搜索：重新运行 `compass advice SPACE OUT`，让它仿真。重跑会
跳过已完成的点；只改 SLO 的话，几秒钟就重新给每行标记。

### 先检查基准

用 step linear law 时，在其他任何点之前，做入口 skill 的[基准检查](../compass/SKILL_zh.md#先检查基准)：把 recipe 的原配置单独列在 `dimensions` 里，用单独的空间文件和 OUT，
并发取用户那次真跑的并发；校准这一对（第 3 步），仿真它，再用
`PYTHONPATH=$T python3 $T/scripts/compass/one_real.py REAL SIM` 比较。按用户的误差界报告每项误差。超出界就不开始寻优，先找原因。
完整案例在开网格之前，用这种方法逐请求配对检查了两次 900 s 真跑。

### 从瓶颈提出候选

搜索会在两种情况下漏掉最佳布局：这个布局缺显存读数或 law，或者估算把本来稳定的布局判成不稳定。
后一种可能出现在 Store 装不下所有会话的上下文时，那时估算完全不计 Store。所以搜索的最后一轮结束后，再看是什么限制了
两个仿真点：recipe 的原配置，和目前找到的最佳点。两者都用 step linear law、在所问的并发下仿真：

```bash
PYTHONPATH=$T python3 -m compass.tools.report.bottleneck OUT/runs/<point> \
    --slo max_ttft_p90_s=<上限> min_interactivity_p90=<下限>
```

`--slo` 照抄空间文件的 `slo`，文件里写了哪几条就给哪几条。每一行的含义见它的帮助。它读的是仿真点，**这里任何一步都不启动真跑**。场景 1 里只把结果建议给用户，用户同意后才加进列表。

1. **按打印的报告**：一轮的各个部分、每张卡的忙碌占比、每个相邻配置的上限和结论。上限是这个配置最多能提升多少，不是会提升多少。
   如果等 prefill 的主要是要加载已存 KV 的请求，等的可能是加载，而不是卡：先用 `--device-time-factor prefill=0.8` 仿真这个点，
   再考虑为此增加 prefill 的卡。
2. **列出候选**：没有被判为 `ruled out` 的每个相邻配置。相邻配置只改一个实例或一个 pipeline stage；如果它缓解的是某一侧的
   卡，再加上这一侧同样卡数的其他布局（TP、DP 或 EP）。PP 取机器放得下的 1 到 8 的每个宽度，包括 3、5、6、7。场景 2 里不要
   超过 G 张 GPU。
3. **检查每个候选的 KV 显存**，这个命令不读它。引擎的容量是 `blocks` × `block_size` × `dcp`，取各 rank 里最小的，从该点启动时
   写的 `OUT/starts/<point>/now-engine-*.size.json` 读；最长的 prompt 是该点 `artifacts/profile_export_aiperf.json` 里
   `input_sequence_length` 的 `max`。有过一个点，容量只比最长的 prompt 大一点，热身一直没有跑完，所以要给同时服务的其他请求
   留出空间。显存占比用 recipe 的值，用户同意才改。
4. **安排仿真。** 告诉用户打算仿真哪些候选、为什么、每个还缺什么。把它们完整地写进一个单独空间文件的 `dimensions`，用新的
   OUT，其余都和搜索一致。然后按[两种后端](#两种后端)的顺序做。每个 PP 宽度、每种分层都是另一个 key，它的显存读数和校准要用
   GPU，用户同意后才启动（第 3 步）。只改实例数的候选不用，所以先仿真它们。
5. **对比，再从新的最佳点重复**，都在搜索的那个并发下（规则 6）：看实际用到的每 GPU 吞吐，旁边列出按整机算的吞吐，因为空出一张卡的布局按整机算可能没有提升。
   某个 stage 明显比其他的忙时，用 `VLLM_PP_LAYER_PARTITION` 把层挪走。每个相邻配置都被排除或仿真过后，停止。
   如果这个点不满足 SLO，而且每个相邻配置都被排除，说明只走一步不够：在用卡更多的相邻配置里，先挑 `at best` 仍不满足的
   条数最少的，条数相同再挑最接近要求的那个，仿真它，再从它继续，不超过用户给的 GPU 数。

这时的推荐，是搜索的最后一行和这些点里最好的那个：都用 step linear law，满足 SLO，没有拒绝。写明每个配置的来源：由搜索
生成，还是根据瓶颈列出的。报告之后，用户可以要求对最终选定的配置做一次真跑来核对。

## 第 5 步：相信排序之前

- **外推占比**：看每个点由 law 外推的 step 占比，以及每个实例的负载份额和它的已覆盖负载。超出校准覆盖范围的点，指标
  依据的是没有测量过的 step：在它旁边注明。
- **基准的误差**（[先检查基准](#先检查基准)）和排序并列给出。检查之后基准又变了，比如合并了代码、换了 law 或改了设置，就重新检查。
- **用 step roofline 时**，每个点都是 `ungraded`、外推 0%，也不和真跑对比：roofline 给的是不含 host 时间的下界，
  所以报告点之间的顺序，不报告它们的绝对水平，作为理想值参考（规则 5）。

## 第 6 步：报告

按打印的结果表（一个并发一个并发地看，每个点带它的 SLO 标记）、`OUT/dashboard.html`、每个点的评分状态和外推占比、对齐表、基准的误差、
寻优等过的或用户决定不要的每个特性，以及寻优遇到的每条下面列的限制。预算空间还要报告每个 cell 的输出行：每个跳过及其界、注明 `unproven` 的地方、在点数上限处仍 open 的每个
部署及其界、该处每个 level 已仿真、达标和仍 open 的个数，以及最后一行。从瓶颈提出的候选要报告：依据的那份瓶颈报告、
仿真过的每一个，以及没有仿真的每一个和它的上限或 KV 显存。

## 限制

- 提前交接（early handoff）：在它的仿真进分支之前，xPyD 不包含用它的点
  （[#4426](https://github.com/jgong5/ATOM/issues/4426)、[#4430](https://github.com/jgong5/ATOM/issues/4430)）。用到它的部署要等这项支持（规则 3）：除非
  `ATOM_PD_EARLY_HANDOFF` 设为 0、prefill 开了 `enable_chunked_transfer`，或者 decode 的 TP 不是 prefill 的 TP 的倍数，ATOM 就在用它。
- 一对两侧超过一台机器：不打印命令；录制手工在两台机器上跑。
- 预算寻优：见指南[该节](../../../scripts/compass/ADVICE.md#a-budget-search-budget)链接的未决问题。

## 常见问题

先看指南的 [Traps](../../../scripts/compass/ADVICE.md#traps)。指南之外遇到过的：

| 现象 | 原因 | 处理 |
|---|---|---|
| `refused: ATOM's config: ValueError: Unrecognized model in <dir>` | 模型目录里的文件是链接，指向容器没挂载的路径 | 把链接的目标也只读挂进容器 |
| `readings ...: measure, requirement 1: ... ATOM src` | store 里的读数是在另一棵树上测的 | 用户同意后，跑打印的 `compass measure memory` 命令 |
| `refused: ... DeepSeek-V4.1 runtime does not support decode TBO` | 分支上的 DeepSeek-V4.1 拒绝 decode TBO（`--enable-tbo all`） | 这是 ATOM 的话，被它拒绝的服务根本起不来：用户的 ATOM 接受这个参数时，对齐代码树（入口 skill 的第 1 步）；也拒绝时，问用户实际服务用的是哪条命令 |
| `compass record` 拒绝大于 1 的 `--api-server-count` | 它的前端 worker 不记录 response id、tokenizer 行和 intake 时间戳（[#4411](https://github.com/jgong5/ATOM/issues/4411)） | 用一个 API server 录制；用多个的部署要等 Compass 支持（规则 3），之后再校准 |
| 提前交接下的仿真 1P1D 卡住 | 没有 `--dp-aware` 时不启动 router LP（[#4426](https://github.com/jgong5/ATOM/issues/4426)） | Compass 缺的特性：先支持它（见限制和规则 3） |
| 运行拒绝，报 `0 < router_in_s < router_s` | P 侧 host law 没有 stated router hop | 带上 stated hop 重新拟合（第 3 步） |
| 拟合出的 `prefill.peer_small` 达到秒级（完整案例里 2.37 s） | `pair/dsv41.json` 的 prefill step 拟合的 `--keep-peer-tail` 保留了几个慢 step | 去掉它重新拟合，如完整案例的 `cbfit3` |
| c768 和 c1280 下真跑 TTFT 是仿真的 2 到 4 倍 | 真跑 Store 的前缀读取失败（[#4505](https://github.com/jgong5/ATOM/issues/4505)） | 只比较失败出现之前的时段 |

## 完整案例

用 step roofline 时，ROOFLINE_zh.md 的
[案例](../../../scripts/compass/ROOFLINE_zh.md#案例deepseek-v41-flash-的-p-dep4-和-d-dep8) 在第 6 步把 P DEP4 和
D DEP8 的 1P1D 和 2P1D 作为一次寻优。用 law 时：

DeepSeek-V4.1-Flash 用 IRSW4 做的 PD 配比研究（D 侧 step law 改用单服务校准），在团队 NFS 的 `/share_nfs/xingjche/c512opt/` 下：P DEP2 和
D DEP8，c = 512、768 和 1280，共 18 个点的 xPyD 网格。读它的脚本取参数，不要运行。这些脚本绑定了它的机器和实验
树，它的 law 在分支的 ATOM digest 下加载不了。

| 内容 | 位置 |
|---|---|
| Cell B 录制 | `runsL/cbcal1`（设计段）、`runsL/cbcal1c`（c64 到 c8 的点）；由 `perry/ours/goCB.sh` 和 `recCB.sh` 录制 |
| 设计 | `perry/ours/design_b8.py`、`design_pbadd8.py`：IRSW4 的设计，改成适配这一对 |
| 拟合 | `perry/ours/fitCB.sh` 输出到 `perry/ours/fitout/cbfit3`：每个并发的 token 在 `laws_c<C>.env`，运行开关在 `switches.env` |
| D 侧 step law：单服务校准，代替 IRSW4 的拟合 | `calD/`：`calD_go.sh`、`calD_rec.sh` |
| 开网格前的检查 | `perry/ours/val/` |
| 网格 | `gridq8.sh` 加 `irsw4/simIR.sh` |
| 结果 | `analysis/perryA_grid_metrics.jsonl`、`analysis/errA*.txt` |
| 案例所用的 IRSW4 | `perry/README.md`、`perry/RECIPE_zh.md`、`perry/CAL_DESIGN_zh.md` |
