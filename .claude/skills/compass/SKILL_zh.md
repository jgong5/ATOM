> 本文件是同目录 `SKILL.md`（英文，agent 加载的版本）的中文翻译，内容一致。

# compass：Compass 的入口

所有仿真任务都从本 skill 进入 Compass，也在这里收尾。它先读以前的任务留下的经验，让仿真和用户实际运行的代码、recipe 对齐，把用户的需求带到一条路线上，问清由
哪个后端给每一步计价（寻优除外），再交给这条路线的指南或 skill，命令都由它们给出；路线走完后，把这次学到的记下来。本 skill 和指南或代码不一致时，以指南和代码为准，并告诉用户。

## Compass 是什么

- **Compass 只替换 ATOM 的前向计算。** ATOM 的调度器、KV block 管理、前缀缓存、API server 和路由都作为真实代码
  跑在仿真时钟上，所以一次仿真做出和真跑一样的调度决策
  （[设计文档](../../../atom/compass/design/README.md#the-one-idea-that-explains-all-the-others)）。
- **仿真跑在 CPU 上**，容器里不带 GPU 设备。只有测量后端计价所依据的东西时才用 GPU：law 要录制，每种后端都要显存
  读数。
- **显存来自真实启动。** 每一侧的 KV 池按该侧配置在目标卡上真实启动一次取得的显存读数确定大小。

## 后端：只问，不替用户选

除寻优外（见下），用下表问用户由哪个后端给每一步计价，得到回答之前什么都不启动；用户已经说了的，向用户确认。
在同一次回复里给出每个后端为这个需求要做的 GPU 工作：每条命令按它的指南的写法，还没定的值留作占位符，并注明占的卡和时间（规则 2）。

| 后端 | 每一步依据什么计价 | 第一次仿真之前要用的 GPU | 结果能说明什么 |
|---|---|---|---|
| **step linear law** | 用真实服务在目标 GPU 上录的记录拟合的 law，加上 host law；按实例配置建 key：模型、平台、head 的 ATOM digest、单个实例的 ATOM 参数和进 key 的环境变量 | key 上已有 law 时不用，比如 USER_QUICKSTART 里提交在树里的 DeepSeek-V4-Pro law；否则每种一侧配置都要校准，要几个小时：一对 P/D 两侧的录制占 P 的卡加 D 的卡，两侧的 laws 都在 CPU 上从这些录制拟合（[PD_CONFIG_SEARCH_zh.md 第 3 步](../../../scripts/compass/PD_CONFIG_SEARCH_zh.md#3-用-irsw4-校准每一对-pd-两侧) 给出每次运行的卡数和它在完整案例里的时间；完整案例是 P DEP2 和 D DEP8，占 10 张卡） | 预测：寻优复用一条 law 之前要先拿它和真跑对照（[D112](../../../atom/compass/design/19_adoption.md#d112-calibrated-data-is-reused-only-when-every-requirement-holds)），一个点可以和它的真跑对比打分（路线 4），每个点都给出外推 step 占比 |
| **step roofline** | 卡的 datasheet 和探测到的峰值，以及 ATOM 构建的模型的各个模块；不计 host 时间，每一跳取下限 | 每种一侧配置的显存读数，几分钟：[ROOFLINE_zh.md 第 1 步](../../../scripts/compass/ROOFLINE_zh.md#1-显存读数) 给出卡数和时间 | 不打分：是设备时间的下界，不含 host 时间，所以吞吐和交互性偏高；只用来在形状之间排序，不和真跑比，也不用来确定部署规模（[ROOFLINE_zh.md](../../../scripts/compass/ROOFLINE_zh.md#依据什么不计哪些时间)） |

某一侧换了 TP、DP 或 EP 就是另一个 key：用 law 要另做校准，用 roofline 要另取读数。路线 3 和 5 只能用 law：直接
告诉用户，不必问。路线 2 也不问：寻优按 step linear 的结果给推荐，step roofline 只在它之前用来剪枝，并给出理想值参考；
用户明确只要 roofline 时除外。

## 规则

1. **只问，不替用户选。** 后端（路线 2 除外）、模型和 recipe 或真跑参数、每一侧的并行方式、形状、并发、负载和时长、SLO，以及每一
   处偏离 recipe 的地方，都由用户定；寻优时，场景里交给搜索决定的不用问。用户没给的值就是要问的问题，模板或指南的
   案例里有值也一样；可以把那个值作为案例的值提出来，不能当作答案。
2. **GPU 只有三种用途，每次都要用户同意。** 校准（law 的录制、显存和平台读数）；检查仿真的真跑，对象是用户自己的配置
   （[基准](#先检查基准)），或者用户要求检查的配置（路线 4）；寻优报告之后，对选出的配置做一次真跑来核对。寻优或 what-if
   进行中，不用真跑比较候选、试设置，只用仿真。开发 Compass 缺的特性（[见下](#拒绝以及-compass-还不支持的特性)）可能要自己的录制或
   GPU 门禁，同样先问用户。每条 GPU 命令都要给出它占的卡和时间：按打印的写，打印 `unknown` 就写 `unknown`，
   或者写指南案例的时间并注明是那个案例的。用户同意后在后台启动，不等它；在 pit2 上要持有 gpool 租约
   （`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`），跑完就释放。
3. **开始仿真之前先说要跑多久。** 指南的案例给出了它的墙钟时间；寻优的一个点在 CPU 上可能要几个小时。
4. **拒绝也是结果。** 原样报告，再按它的类别处理（[见下](#拒绝以及-compass-还不支持的特性)）。没有用户同意，不改 key、law、空间文件或代码树去绕过拒绝，
   也不去掉它点名的设置，除非那张表这样写。
5. **按打印的报告**，不加自己的判断；每个数字旁边都注明它的后端，以及这个后端的结果能说明什么（见上表）。
6. **并发指整个部署的总并发**：`client.sh --concurrency` 同时保持的客户端数，和 x、y 是多少无关。用户问 128 并发，1P1D 和每种
   xPyD 都在 128 下仿真。不乘 prefill 或 decode 的实例数，也不拿一个形状在某个并发下的结果去和另一个形状在别的并发下的结果排名。
   结果表的 frontier 跨所有并发：要看某个并发下谁最好，只比较这个并发的行。

## 第 0 步：先读

在 `origin/feature/atomcompass_new` 的 head 上，给用户看任何东西之前，先把经验（[见下](#经验走路线之前读走完之后写)）和路线那一行 **先读** 列出的文档读完，
再按它的指南或 skill 走。

## 第 1 步：和用户实际运行的对齐

除路线 7（它读已经跑完的运行）外，每条路线都要做，而且在任何校准和仿真之前。仿真只能说明它所跑的代码和 recipe，所以两者都必须是用户的。
缺的各项一次问完，和后端的问题放在一起，等到回答再继续：

| 项目 | 向用户要什么 | 怎样算对齐 |
|---|---|---|
| ATOM | 他们服务用的仓库和提交，或者装着它的镜像；没提交的补丁；它加载的每个树外包（`ATOM_EXTENSIONS`）和提交 | `scripts/compass/pair/digest.py` 算出的 digest 和 head 的相同，否则走路线 5。digest 不包含树外包：仿真要加载同一个包 |
| 路由、KV 层 | 路由的提交和命令；LMCache 或 Mooncake Store 的版本、启动命令和设置 | 仿真的路由由同一份源码编译，它的 `atom/mesh` 和 head 的差别不只是 Compass 自己的改动时走路线 5；这些设置都写进运行命令、空间文件或 Store 条目 |
| 平台 | GPU，以及镜像，或其中的 aiter、ROCm 和 torch | 校准和读数都取自这个 stack，还没做的也将在它上面做 |
| recipe | 每一侧完整的命令和环境变量，以启动脚本实际传入的为准；各有几个实例 | 每个值都在运行命令或空间文件里，或者是用户自己决定的或指南列出的偏离 |
| 实际生效的值 | 有真跑时，要一次真跑的服务日志 | 第一次仿真启动日志里的 KV block 数、每步 token 上限、层切分和它相同：先比这些，再用这次仿真的数字 |
| 客户端 | 压测工具和版本、traces、并发、时长和热身 | `client.sh` 跑的相同；它跑不了的版本要写明 |

然后把这张表填好给用户看：每一项是已对齐、没对齐（原因），还是缺失（谁能提供）。

- **有一项缺失或没对齐，就不校准，也不仿真**；只有“实际生效的值”除外，它要到第一次仿真启动时才看得到。向用户要对应的代码或配置。不拿 head、模板里的值来填，也不根据 recipe 的文字描述自己重写一条规则。
  只有用户能免去某一项，而且要他们自己说出来；之后每个结果旁边都要写明这一项。
- 用户没有自己的部署时，由他们指定一份 recipe，或者用仓库里某份 recipe 在某个提交上的版本：表就按它来对。
- recipe 里的每个设置，以及用户的 ATOM 默认开着的功能（比如 early handoff），都到 `compass-whatif` 的[档位表](../compass-whatif/reference/coverage.md#3-tier-table)里查一遍。
  这样 Compass [拒绝的、或者接受了却不计价的](#拒绝以及-compass-还不支持的特性)，在第一次校准之前就能看到：校准之后再改 ATOM，law 会作废。
- recipe 会改：每开始新一轮运行之前，重新读一遍。

### 先检查基准

基准就是用户自己的配置，按上面对齐过。用 step linear law 时，在寻优、what-if 或比较形状之前：

1. 在它的一次真跑的负载和并发下仿真基准。没有真跑时，提议做一次，给出卡和时间（规则 2）。
2. 取相同的时间段比较两者（路线 4），用户给误差界。用户没给就问，可以提议用设计文档里吞吐、TPOT 和 TTFT 的[目标](../../../atom/compass/design/README.md#acceptance-targets)。
3. 在界内就继续。超出就停下来，找到原因、修好、再比一次：这期间不仿真任何候选。

用户可以在没有真跑、或误差超界时继续，但要他们自己说出来；之后每个结果都写明基准没检查过，或者差了多少。step roofline 是理想情况，
没有真跑能和它对上，所以它自己的数字不做这项检查。

## 路线

| 用户问的 | 路线 | 先读 |
|---|---|---|
| 一个配置在一个负载下的表现：单个服务、1P1D 或 xPyD，在某个并发下 | 1. 单个 case | law：[USER_QUICKSTART.md](../../../scripts/compass/USER_QUICKSTART.md)；roofline：[ROOFLINE_zh.md](../../../scripts/compass/ROOFLINE_zh.md) 第 0 到 5 步 |
| 某个并发下的最佳配置，限定 GPU 数或不做限制；起几个 prefill、几个 decode 实例（P/D 配比，xPyD），或某一侧的 TP、DP 或 EP，比如 decode 侧用 DEP8 还是 TP8 | 2. 寻优 | [`compass-advice`](../compass-advice/SKILL_zh.md) skill，哪种后端都可以 |
| 给一个配置拟合 law，或者部署变了要调整校准 | 3. 校准，只用 law | [`compass-calibration`](../compass-calibration/SKILL.md) skill；一对 P/D 两侧看 [PD_CONFIG_SEARCH_zh.md 第 3 步](../../../scripts/compass/PD_CONFIG_SEARCH_zh.md#3-用-irsw4-校准每一对-pd-两侧) |
| 仿真和真跑差多少 | 4. 仿真对实测 | 一次真跑：`scripts/compass/one_real.py` 的 docstring 和 [DSV41_MI355.md](../../../scripts/compass/DSV41_MI355.md)；两次以上：[README.md 的 `python -m compass.tools.validate`](../../../scripts/compass/README.md#a-cell-graded-from-every-source--python--m-compasstoolsvalidate) 和 [QUICKSTART.md](../../../scripts/compass/QUICKSTART.md) 第 6 步 |
| 用户自己的 ATOM 树，它的 ATOM digest 和 head 的不同 | 5. 自己的树，只用 law | [PD_CONFIG_SEARCH_zh.md 的在自己的 ATOM 版本上仿真](../../../scripts/compass/PD_CONFIG_SEARCH_zh.md#在自己的-atom-版本上仿真) |
| 改一个或几个设置（ATOM 参数或环境变量、router 阈值、负载，或者 Compass 自己的某个假设）会对部署有什么影响，哪些设置对它重要，或者某个改动在 Compass 里要花什么代价 | 6. what-if | [`compass-whatif`](../compass-whatif/SKILL_zh.md) skill，哪种后端都可以 |
| 是什么限制了一个 P/D 部署、一个请求的时间花在哪里，或者下一步该试哪个配置 | 7. 找瓶颈 | `python -m compass.tools.report.bottleneck` 的帮助 |

一个需求对上两行时，比如先仿真一个 case、再想寻优，就依次走；问用户先走哪个。路线 5 不和别的路线依次走：用户用自己的树时，
它就是另一条路线各步的跑法。

### 1. 单个 case

- 用 law 时，每一侧跑 `compass run --check`，列出缺什么。没有 law 能服务的配置要先走路线 3：给出它的每次运行，
  带卡和时间。
- 用 roofline 时，ROOFLINE_zh.md 的案例是 DeepSeek-V4.1-Flash 的 P DEP4 和 D DEP8，1P1D 和 2P1D，64 个并发，
  用的是占位的显存读数和占位的 Store 条目。用户的 case 要取自己两侧的读数；prefill 卸载到 Mooncake Store 时还要
  一个 Store 条目，指南里写了怎么生成。

### 2. 寻优

[基准](#先检查基准)达标后，`compass-advice` 从用户选的场景一直带到报告。空间文件的 `backend` 字段写这次跑的是 roofline 还是 step linear
（[ADVICE.md 第 1 步](../../../scripts/compass/ADVICE.md#1-fill-the-space-file)）。用 law 时，寻优里每种一侧配置都是
store 缺的一次校准；用 roofline 时，是一次读数。

### 3. 校准

要用几个小时 GPU，每次运行都要先给用户看，再启动。一对 P/D 两侧用 IRSW4 校准：这一对的设计过的真实 1P1D 录制，
用 IRSW4 的工具拟合（[LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799)、[D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)）。
两侧的卡在一个节点内时，`compass advice` 打印这一对的一条 `pair/calibrate.sh` 命令；更宽的一对手工做，
`compass-advice` 的第 3 步给出这些运行。roofline 不需要校准：在 roofline 下要校准，其实
是要取读数。

### 4. 仿真对实测

- 两条命令都需要被仿真配置的一次真跑，客户端参数相同。没有真跑时，真跑就是 GPU 工作：给出它的卡和时间。
- `one_real.py` 打印和一次真跑相比的每项误差，不打分；`python -m compass.tools.validate` 给有两次以上真跑的 cell
  打分。
- 用 roofline 时，结果是下界，不是预测：不打分。`python -m compass.engines.atom.validate.bound` 检查它给真实录制里每一步
  的计价不超过实测设备时间（[README.md](../../../scripts/compass/README.md#the-analytical-bound--python--m-compassenginesatomvalidatebound)）。

### 5. 自己的树

`compass advice` 拒绝不在 head 上的树，所以指南先对齐这棵树，再用各自的命令跑每一步：给用户看对齐的预览和每一项
校准（卡和时间）；用户同意前两样都不启动。指南走的案例发现 step roofline 服务不了它的树（见它的“案例遇到的限制”）。

### 6. what-if

`compass-whatif` 给每个改动定档：在基线的 law 上直接可算（free）、不计价（unpriced）、要新读数（readings）、
要校准（calibration）或被拒绝（refused），并在每一侧用 `compass run --check` 证明。Compass 自己的假设（`--host-skip`、`--host-additive`、
`--kv-blocks-factor`、`--device-time-factor`）没有档位：它用基线的输入跑成一次 what-if 运行，所有评分器都会拒绝它。比较很多 P/D 配比或布局是路线 2 的寻优。

### 7. 找瓶颈

`python -m compass.tools.report.bottleneck OUT` 读一次已经跑完的 P/D 仿真，不启动任何东西。没有这样的仿真时，先走路线 1。
问用户要 TTFT 和 interactivity 的限制，用 `--slo` 传入；有同一配置的真跑时，加上 `--against REAL`，它会指出两者在一轮的哪个部分有差别。

- 按打印的报告。各项限制按损失的吞吐排序：如果这次运行没有满足 TTFT 的限制，先讲首 token 之前的各个部分，以及可能满足它的
  相邻配置。限制这次运行的部分如果给出了开关，就用路线 6 验证。
- 如果等 prefill 的主要是要加载已存 KV 的请求，等的可能是加载，而不是卡。用 `--device-time-factor prefill=0.8` 把两者分开：
  等的是卡，等待应当明显缩短；等的是加载，应当几乎不变。
- 没有被排除的相邻配置只是候选，不是推荐：先按路线 2 的
  [从瓶颈提出候选](../compass-advice/SKILL_zh.md#从瓶颈提出候选)安排仿真，再谈真跑。
  有两个候选时，先做这次运行的校准就能用的那个，也就是多一个或少一个实例；换 stage 数可能要用 GPU 重新校准。

## 拒绝，以及 Compass 还不支持的特性

原样报告它的话，再按类别处理：

| 类别 | 表现 | 怎么做 |
|---|---|---|
| 缺输入 | law 或读数是 `missing` 或 `stale` | 走路线 3，或者跑它打印的读数命令 |
| 另一棵树 | `only the head is supported` | 走路线 5 |
| 没有 key 能区分的设置 | [coverage.md 第 4 节](../compass-whatif/reference/coverage.md#4-accepted-but-not-priced-say-these-out-loud)的第一类 | 在用户自己的值下录制就能计价：在这个值下校准，单独放一个 store |
| 只属于真实机器的设置 | 指南点了名：ADVICE.md 的 [What a space file leaves out](../../../scripts/compass/ADVICE.md#what-a-space-file-leaves-out)，以及节点的地址、端口、选卡、网卡和 Mooncake 传输变量 | 作为偏离写出，附指南给的原因，但只限运行自己会设的那部分。这个设置里的其他内容按指南说的地方写：`--kv-transfer-config` 里的 `enable_chunked_transfer` 和 `pd_admission`，以及路由的 policy |
| 这个部署跑不了 | 是 ATOM 自己拒绝的，用户的 ATOM 也拒绝 | 是结果：它不参加；如果它是用户的基准，问用户实际服务用的是哪条命令。用户的 ATOM 能跑时，说明两棵树不同：回到[第 1 步](#第-1-步和用户实际运行的对齐) |
| **Compass 缺一个特性** | 用户的部署在用它，而 Compass 拒绝它、在它上面失败或卡住，或者接受了却不起作用，比如大于 1 的 `--api-server-count` | 先支持它，见下 |

Compass 不建模的机制（同一节的第二类）里，多个 API server 算 Compass 缺的特性。其他的，比如传输内部细节和 Store 读取失败，由[基准](#先检查基准)来判断：
误差在界内，就作为限制报告；误差超界而且原因是它，就算 Compass 缺的特性。只有候选才会遇到的，比如多个 prefill 同时写一个 decode，写在那个候选旁边。

**先支持**，再继续：

1. **停下每个用到这个特性的仿真。** 不去掉这个设置，不用相近的设置代替，不把这个配置排除在外，也不报告没有它时得到的数字。
2. **告诉用户**是哪个特性、怎么发现的、哪些结果在等它。
3. **按 agent-team 流程开发支持**（[agent-team.md](../../agent-team.md)）。先搜未关闭的 issue 和 PR，有人在做就加入。没有就写 brief，发布前先给用户看；
   然后是 PR、评审、门禁和合入。它的指定结果（named result）是原来失败的那次仿真，在开着这个特性时跑通；特性本身要花时间的，还要拿含有它的真实录制核对计价。
   不公开任何私有内容。
4. **合入后再继续**：更新 clone，重做第 1 步，因为这个改动可能改变 ATOM 的 digest，再重跑停下的那些。用户用自己的树时，把改动合进那棵树（路线 5）。

没用到这个特性的配置可以同时仿真，但用到它的配置还在等的时候，不说谁最好。只有用户能决定不要某个特性，而且要他们自己说出来，不能由你提议；
之后每个结果旁边都要写明它。

## 经验：走路线之前读，走完之后写

以前的任务学到、而指南里没有的东西，记在两个文件里。[LESSONS.md](LESSONS.md) 是本仓库的，公开（只有英文版）。**私有笔记**
`~/.claude/compass/LESSONS.md` 是用户自己在这台机器上的：公开仓库不能写的可以写在这里；它可能还不存在。

1. **走路线之前**，把两个文件读完。告诉用户这次的需求碰到了哪几条经验、每条会改变什么，一条一行；留着这份清单，写报告时要用。经验只改变你的提议：
   它不替用户回答规则 1 的问题，也不代替规则 2 的同意。
2. **过程中**，遇到下面的事就当场记下：一次运行作废了，以及原因；一个结果被你、用户或审查者纠正了；找到了比寻优结果更好的
   配置，以及是怎么找到的；遇到指南没解释的设置或拒绝；时间或规模达到你告诉用户的两倍以上，或者不到一半。
3. **写最终报告之前**，把每一件写进私有笔记，用 LESSONS.md 的四个字段，带证据和日期，不用问用户。私有笔记里已有条目讲的是同一件事，
   就改那一条，或者把新案例加进它的 **Why**；LESSONS.md 里已有的，就在私有笔记里记下新案例，并写明是哪一条。然后在报告里说明这次用了哪几条经验、新加了哪几条；没有就说没有。
4. **从私有笔记到 LESSONS.md**：一条经验不只对一个部署成立、证据是本仓库读者能看到的、又不涉及任何私有内容时，才提议放进去。
   先把正文给用户看，用户同意后用 PR 提交，不能只改在 clone 里。指南、skill 或命令能写明或检查这条规则时，就改它们，
   不加经验。

## 不在范围内

按 owner 的决定：`compass project`（把真实录制换到另一种设备上计价）、op-level 后端和 step grid。告诉用户这里没有
路线覆盖它们。

## 常见问题：每条路线遇到的第一个拒绝

| 路线 | 现象 | 原因 | 处理 |
|---|---|---|---|
| 任意 | `lacking model shard headers: missing` | 模型目录里没有分片头 | 按 [ROOFLINE_zh.md 第 0 步](../../../scripts/compass/ROOFLINE_zh.md#0-准备) 跑 `shard_headers`（CPU） |
| 1，roofline | `lacking memory readings: missing` | 这一侧的配置没有测过启动 | 用户同意后，跑打印的 `compass measure memory` 命令，带卡和时间 |
| 1、2，roofline | `the step roofline refuses each step it is asked for, leaving these modules unclassified: ...` | roofline 对模型的某个模块没有计价公式 | ROOFLINE_zh.md 的 [FAQ](../../../scripts/compass/ROOFLINE_zh.md#faq) |
| 1、2，roofline | `the step roofline refuses steps it is asked for: ... which the machine spec does not state` | 平台没有给出模型用到的某个格式的矩阵速率 | 给平台补上速率，见同一个 [FAQ](../../../scripts/compass/ROOFLINE_zh.md#faq) |
| 1，law | `lacking step linear law <token>: missing` 或 `stale (<what moved>)` | 这个配置的 key 上没有 law | 走路线 3，逐次给出每次运行 |
| 2 | 每个候选都 `refused`，`... only the head is supported` | clone 不在 head 上 | ADVICE.md 的 [Traps](../../../scripts/compass/ADVICE.md#traps)，用户自己的树走路线 5 |
| 3 | `--api-server-count <n> is among ATOM's arguments; its front-end workers record no response ids, ...` | `compass record` 拒绝多于一个 API server（[#4411](https://github.com/jgong5/ATOM/issues/4411)） | 用一个 API server 录制；recipe 用多个的，属于 [Compass 缺的特性](#拒绝以及-compass-还不支持的特性) |
| 4 | `<cell> holds 1 of real*/; a cell holds two or more real runs` | 只有一次真跑 | `one_real.py` |

第一个之后遇到的拒绝，见各指南的 FAQ 或 Traps。

## 完整案例

- law：`compass-advice` 的 [完整案例](../compass-advice/SKILL_zh.md#完整案例)：DeepSeek-V4.1-Flash 用 IRSW4 做的
  PD 配比研究（D 侧 step law 改用单服务校准），P DEP2 和 D DEP8。它的脚本绑定了它的机器和代码树：读它们取参数，一个都不要运行。
- roofline：[ROOFLINE_zh.md 的案例](../../../scripts/compass/ROOFLINE_zh.md#案例deepseek-v41-flash-的-p-dep4-和-d-dep8)：
  1P1D 和 2P1D 各一个 case，再把同样的形状作为一次寻优，用的是占位读数。
