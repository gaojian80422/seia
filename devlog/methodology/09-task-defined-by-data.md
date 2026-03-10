# 九、任务由数据流定义，不由架构定义

**实验证据**: Step 3 整体结论（核心模块零修改处理连续值）、Step 3 发现 #2（PI 压缩效率自动适应数据结构）、Step 3 发现 #5（横向分裂在连续值上同样触发）

**提炼**: Step 3 是对 spec §14 核心假设的完整验证——"任务类型由数据流和掩码定义，不由架构定义"。具体证据：

1. **SEIANode 对值域无假设**: 同一 encoder-PI-decoder 架构，在 one-hot 二值（Step 0-2）和 [0,1] 连续值（Step 3）上都能学习，且连续值上的 MSE 更低
2. **分裂机制与数据类型无关**: PI 方差在连续值上同样触发横向分裂（Step 3 第 107 步）
3. **冻结/挑战与数据类型无关**: 连续值上的冻结（189 步）和挑战（21 步胜出）与二进制上的行为模式一致
4. **FM 与数据类型无关**: 连续值上 FM 为正且比例极高（95.8%）

**核心洞察**: SEIA 的所有核心机制（预测编码、分裂、冻结、挑战、FM）都是**数据无关的抽象**。改变的只是数据生成器——这恰好对应 spec §14 的设计目标。系统不需要知道自己在处理什么"任务"。

**Step 4 扩展验证**: 纵向分裂（VerticalConnection + VerticalChain）作为全新机制独立实现（`src/vertical.py`），核心模块 `node.py`、`fm.py`、`freezing.py`、`bifurcation.py`、`lateral.py` **零修改**。子代就是普通 SEIANode（obs_width=pi_width=8），不需要知道自己是"子代"。这不仅验证了数据无关性，还验证了**机制可组合性**——新机制可以像积木一样叠加，不干扰已有机制。

**Step 5 第三次验证**: 变异原语（mutation.py）通过"外科手术模式"——外部操作 node 的 encoder/decoder 结构——实现四种结构变异，核心 6 个模块再次零修改。关键验证点：decoder 从 `nn.Linear` 变为 `nn.Sequential` 后 `node.decode()` 仍然工作（callable 接口兼容），证明了 node.py 的接口设计足够通用。**连续三个 Step（3/4/5）核心零修改，确立为稳定模式。**

**Step 6 第四次验证**: 算子库（operator_library.py）作为独立新模块实现，freezing.py 仅增加可选参数（完全向后兼容）。node.py, fm.py, bifurcation.py, lateral.py, vertical.py, mutation.py, data.py, topology.py 共 8 个核心模块全部零修改。345 测试零回归。**连续四个 Step（3/4/5/6）核心零修改。**

**Step 7 第五次验证——从确定性到统计模式的跨越**: MNIST 是 SEIA 首次面对统计模式数据（手写数字），从确定性规则（位移/CA/PDE）到统计分类的跨越是最大的域变化。核心模块 node.py, fm.py, bifurcation.py, lateral.py, vertical.py, mutation.py, operator_library.py, topology.py 全部零修改。变更仅限于：data.py 追加 MNISTGenerator（不修改已有类）、config.py +1 字段 freeze_permanent（向后兼容）、freezing.py +2 行判断。**连续五个 Step（3/4/5/6/7）核心零修改，确认为架构设计的稳定特性。**

**Step 8 第六次验证——节点热身 + 持续生长**: warmup.py 作为独立新模块实现（InputSnapshotBuffer + apply_random_mask + node_warmup），config.py +6 个 warmup 字段（向后兼容，默认 disabled）。核心 8 个模块全部零修改。**连续六个 Step（3/4/5/6/7/8）核心零修改。**

**Step 9 第七次验证——预测误差路由**: routing.py 作为独立新模块实现（PredictionErrorRouter + ConfidenceRouter + RandomRouter），只使用 node.forward/param_count/activation_count 公开接口。核心模块全部零修改。**连续七个 Step（3/4/5/6/7/8/9）核心零修改。**

**Step 10 第八次验证——自主生长 + WTA 竞争**: WTA 训练循环完全在实验脚本层实现，复用 BifurcationTrigger/FreezingTracker/PredictionErrorRouter 公开接口。**连续八个 Step（3-10）核心零修改。**

**Step 11 第九次验证——多 Tile 空间协作**: MNIST 28×28 空间分区为 2×2 网格，每 Tile 独立 SEIANode + LateralConnection。patch 提取、多 Tile 训练循环、语义聚合全部在实验脚本层实现。node.py/lateral.py/config.py/data.py 等全部零修改。**连续九个 Step（3-11）核心零修改。**

**Step 12 第十次验证——多 Tile WTA 竞争**: 每 Tile 内多节点 WTA 竞争（clone_mutate 分裂 + 冻结检测 + 感知误差路由选 winner）+ 跨 Tile 语义聚合。完全在实验脚本层实现，复用 BifurcationTrigger/FreezingTracker/FMTracker/PredictionErrorRouter。**连续十个 Step（3-12）核心零修改。**

**Step 13 第十一次验证——GoL 多 Tile Lateral**: GoL 16×16 → 2×2 网格 + 4 lateral，detach 梯度隔离 + 边界/内部分析。核心模块全部零修改。**连续十一个 Step（3-13）核心零修改。**

**Step 14 第十二次验证——3×3 GoL + WTA + Lateral 组合**: GoL 24×24 → 3×3 网格（9 Tile + 12 lateral），2×2 Factorial（Single/WTA × Isolated/Connected），三种拓扑（角/边/中心）。核心模块全部零修改。

**Step 15 第十三次验证——MNIST Multi-Tile + WTA + Lateral 组合**: MNIST 28×28 → 2×2 网格（4 Tile + 4 lateral），2×2 Factorial，WTA 活跃（28 分裂），lateral 不干扰。核心模块全部零修改。**连续十三个 Step（3-15）核心零修改。**

**哲学对应**: principles.md 第二章"输出即预测——任务类型由数据流定义，不由架构定义。" — **完整验证**（从离散分类到连续回归到非线性 PDE 的跨越，且新机制不破坏旧机制）。

**指导意义**:
- Phase 2 引入新数据域时，优先假设核心模块无需修改
- 如果必须修改，说明架构设计存在隐含的数据假设——这是架构缺陷的信号
- 数据生成器是唯一应该改变的组件，它定义了"环境"而非"能力"
- **新机制（如纵向分裂、变异原语、算子库、路由）应实现为独立模块**，通过组合而非修改接入系统
- **接口设计要基于 callable 协议**——允许内部实现在 nn.Linear / nn.Sequential 之间自由切换
- **向后兼容是零修改的延伸**——新增可选参数，默认行为不变
- **空间分区也是数据流定义**——patch 提取 + 分 Tile 训练完全在实验脚本层，核心模块无需知道输入来自完整图像还是局部 patch

**Step 20-21 分形重设计后再次验证**: 14→6 文件重构后，MNIST 82.9%（+0.7%）、ShiftSequence 全通过。新 Cell API（predict→compute_error→learn→record→growth_signal/should_freeze）统一了旧 Node+5 个 Tracker 的功能，实验脚本代码同步减少 -46%。分形重设计本身也遵循了"任务由数据流定义"——改变的是代码组织，不是功能。

**状态**: `稳定模式`（Step 0-21 跨六个数据域 + 分形重设计验证，连续十八次核心零功能损失验证）
