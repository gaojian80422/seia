"""
变异原语——结构变异 + FM 引导选择。

四种原语（详见 spec §7.1）：
1. Deepen（加深）：插入隐藏层
2. Reduce（减层）：移除隐藏层，合并权重
3. Widen（加宽）：扩展隐藏层宽度
4. Narrow（缩窄）：移除低活跃度神经元

外科手术模式：mutation.py 外部操作 node 的 encoder/decoder，不修改 node.py。
依据：methodology/09（核心模块零修改）+ freezing.py 访问 node.encoder 的先例。
"""
import copy
from collections import deque
from enum import Enum, auto

import torch
import torch.nn as nn

from src.config import SEIAConfig
from src.fm import FMTracker
from src.node import SEIANode


class MutationType(Enum):
    """变异类型（详见 spec §7.1）。"""
    WIDEN = auto()
    NARROW = auto()
    DEEPEN = auto()
    REDUCE = auto()


# --- 辅助函数 ---

def _get_linear_layers(module: nn.Module) -> list[tuple[int, nn.Linear]]:
    """提取 nn.Sequential 中所有 Linear 层及其索引。

    Args:
        module: encoder 或 decoder（nn.Sequential 或 nn.Linear）

    Returns:
        列表 [(索引, Linear 层), ...]
    """
    if isinstance(module, nn.Linear):
        return [(0, module)]
    if isinstance(module, nn.Sequential):
        return [(i, m) for i, m in enumerate(module) if isinstance(m, nn.Linear)]
    return []


def _rebuild_optimizer(node: SEIANode) -> None:
    """重建节点的 Adam optimizer（变异后参数结构可能改变）。

    先例：freezing.py:143-146 挑战者重建 optimizer。
    """
    all_params = list(node.encoder.parameters()) + list(node.decoder.parameters())
    node.optimizer = torch.optim.Adam(all_params, lr=node.config.learning_rate)


def _get_encoder_depth(node: SEIANode) -> int:
    """返回 encoder 中 Linear 层数量。"""
    return len(_get_linear_layers(node.encoder))


def _get_decoder_depth(node: SEIANode) -> int:
    """返回 decoder 中 Linear 层数量。"""
    return len(_get_linear_layers(node.decoder))


# --- 四种变异原语 ---

def mutate_deepen(node: SEIANode, side: str = "encoder",
                  hidden_width: int | None = None) -> bool:
    """加深：在 encoder 或 decoder 中插入一个隐藏层（详见 spec §7.1）。

    encoder 当前：[Linear(in,out), Tanh]
    变异后：[Linear(in,H), Tanh, Linear(H,out), Tanh]
    近恒等初始化：新层 W≈I, b=0，初始不改变行为。

    Args:
        node: 目标节点
        side: "encoder" 或 "decoder"
        hidden_width: 隐藏层宽度，None 则自动使用 pi_width

    Returns:
        True 表示成功
    """
    if hidden_width is None:
        hidden_width = node.config.prediction_interface_width

    module = getattr(node, side)

    if isinstance(module, nn.Linear):
        # 单层 Linear → Sequential [Linear, Tanh, Linear]
        old_linear = module
        in_features = old_linear.in_features
        out_features = old_linear.out_features

        new_first = nn.Linear(in_features, hidden_width)
        new_second = nn.Linear(hidden_width, out_features)

        # 近恒等初始化
        if hidden_width == in_features:
            # 可以直接复制旧权重到第一层
            new_first.weight.data.copy_(old_linear.weight.data[:hidden_width, :])
            new_first.bias.data.copy_(old_linear.bias.data[:hidden_width]
                                       if hidden_width <= out_features
                                       else old_linear.bias.data[:hidden_width])
        else:
            nn.init.xavier_uniform_(new_first.weight)
        new_first.bias.data.zero_()

        # 第二层：近恒等（零偏置，权重尽量小扰动）
        _init_identity_like(new_second, hidden_width, out_features)
        # 复制旧偏置到第二层
        new_second.bias.data.copy_(old_linear.bias.data)

        new_module = nn.Sequential(new_first, nn.Tanh(), new_second)
        if side == "decoder":
            # decoder 不加末尾 Tanh（输出层）
            pass
        setattr(node, side, new_module)

    elif isinstance(module, nn.Sequential):
        # 已有 Sequential：在最后一个 Linear 前插入新隐藏层
        layers = list(module)
        linear_indices = [i for i, m in enumerate(layers) if isinstance(m, nn.Linear)]
        if not linear_indices:
            return False

        # 在最后一个 Linear 之前插入 [Linear(H,H), Tanh]
        last_linear_idx = linear_indices[-1]
        last_linear = layers[last_linear_idx]
        in_to_last = last_linear.in_features

        new_hidden = nn.Linear(in_to_last, hidden_width)
        new_connect = nn.Linear(hidden_width, last_linear.in_features)

        # 近恒等初始化
        _init_identity_like(new_hidden, in_to_last, hidden_width)
        new_hidden.bias.data.zero_()
        _init_identity_like(new_connect, hidden_width, in_to_last)
        new_connect.bias.data.zero_()

        # 插入新层
        new_layers = (layers[:last_linear_idx]
                      + [new_hidden, nn.Tanh(), new_connect, nn.Tanh()]
                      + layers[last_linear_idx:])
        setattr(node, side, nn.Sequential(*new_layers))

    _rebuild_optimizer(node)
    return True


def _init_identity_like(linear: nn.Linear, in_f: int, out_f: int) -> None:
    """近恒等初始化：对角线为 1，其余为小随机值。"""
    linear.weight.data.zero_()
    min_dim = min(in_f, out_f)
    for i in range(min_dim):
        linear.weight.data[i, i] = 1.0
    linear.bias.data.zero_()


def mutate_reduce(node: SEIANode, side: str = "encoder") -> bool:
    """减层：移除最后插入的隐藏层，合并权重矩阵（详见 spec §7.1）。

    前提：层数 > 1（至少经过一次 Deepen）。

    Args:
        node: 目标节点
        side: "encoder" 或 "decoder"

    Returns:
        True 表示成功，False 表示已是单层无法减
    """
    module = getattr(node, side)

    if isinstance(module, nn.Linear):
        return False  # 单层，无法减

    if not isinstance(module, nn.Sequential):
        return False

    linear_layers = _get_linear_layers(module)
    if len(linear_layers) < 2:
        return False  # 只有一个 Linear，无法减

    # 合并最后两个 Linear 层：W_merged = W2 @ W1, b_merged = W2 @ b1 + b2
    layers = list(module)
    last_two_linear_indices = [idx for idx, _ in linear_layers[-2:]]
    idx1 = last_two_linear_indices[0]
    idx2 = last_two_linear_indices[1]
    l1 = linear_layers[-2][1]
    l2 = linear_layers[-1][1]

    merged = nn.Linear(l1.in_features, l2.out_features)
    merged.weight.data = l2.weight.data @ l1.weight.data
    merged.bias.data = l2.weight.data @ l1.bias.data + l2.bias.data

    # 重建 Sequential：移除 idx1 到 idx2 之间的所有层，替换为 merged
    new_layers = layers[:idx1] + [merged] + layers[idx2 + 1:]

    if len(new_layers) == 1:
        # 只剩一层，解包为单独 module
        setattr(node, side, new_layers[0])
    else:
        setattr(node, side, nn.Sequential(*new_layers))

    _rebuild_optimizer(node)
    return True


def mutate_widen(node: SEIANode, side: str = "encoder",
                 layer_index: int = 0, extra_neurons: int = 4) -> bool:
    """加宽：扩展隐藏层的神经元数（详见 spec §7.1）。

    前提：有隐藏层（层数 > 1），否则无效。
    PI 宽度不变约束：最后 Linear 的输出 = pi_width（encoder）或 obs_width（decoder），不触碰。

    Args:
        node: 目标节点
        side: "encoder" 或 "decoder"
        layer_index: 要加宽的 Linear 层索引（在 Linear 层列表中）
        extra_neurons: 每次增加的神经元数

    Returns:
        True 表示成功
    """
    module = getattr(node, side)
    if isinstance(module, nn.Linear):
        return False  # 单层无隐藏层

    linear_layers = _get_linear_layers(module)
    if len(linear_layers) < 2:
        return False

    # 只允许加宽非最后一层的输出（避免改变 PI/obs 宽度）
    if layer_index >= len(linear_layers) - 1:
        return False

    seq_idx, target_linear = linear_layers[layer_index]
    _, next_linear = linear_layers[layer_index + 1]

    old_out = target_linear.out_features
    new_out = old_out + extra_neurons

    # 扩展当前层的输出
    new_current = nn.Linear(target_linear.in_features, new_out)
    new_current.weight.data[:old_out] = target_linear.weight.data
    new_current.bias.data[:old_out] = target_linear.bias.data
    # 新神经元零初始化（初始无贡献）
    new_current.weight.data[old_out:] = 0.0
    new_current.bias.data[old_out:] = 0.0

    # 扩展下一层的输入
    old_in = next_linear.in_features
    new_next = nn.Linear(new_out, next_linear.out_features)
    new_next.weight.data[:, :old_in] = next_linear.weight.data
    new_next.bias.data = next_linear.bias.data.clone()
    # 新输入对应的权重零初始化
    new_next.weight.data[:, old_in:] = 0.0

    # 替换 Sequential 中的层
    layers = list(module)
    layers[seq_idx] = new_current
    next_seq_idx = linear_layers[layer_index + 1][0]
    layers[next_seq_idx] = new_next

    setattr(node, side, nn.Sequential(*layers))
    _rebuild_optimizer(node)
    return True


def mutate_narrow(node: SEIANode, side: str = "encoder",
                  layer_index: int = 0,
                  remove_indices: list[int] | None = None,
                  min_width: int = 4) -> bool:
    """缩窄：移除低活跃度神经元（详见 spec §7.1）。

    前提：有隐藏层 + 有待移除的索引。

    Args:
        node: 目标节点
        side: "encoder" 或 "decoder"
        layer_index: 要缩窄的 Linear 层索引
        remove_indices: 待移除的神经元索引列表
        min_width: 最小宽度，防止坍缩

    Returns:
        True 表示成功
    """
    if not remove_indices:
        return False

    module = getattr(node, side)
    if isinstance(module, nn.Linear):
        return False

    linear_layers = _get_linear_layers(module)
    if len(linear_layers) < 2:
        return False

    if layer_index >= len(linear_layers) - 1:
        return False

    seq_idx, target_linear = linear_layers[layer_index]
    _, next_linear = linear_layers[layer_index + 1]

    old_out = target_linear.out_features
    # 计算保留的索引
    keep = sorted(set(range(old_out)) - set(remove_indices))
    if len(keep) < min_width:
        return False  # 会低于最小宽度

    new_out = len(keep)
    keep_t = torch.tensor(keep, dtype=torch.long)

    # 缩窄当前层的输出
    new_current = nn.Linear(target_linear.in_features, new_out)
    new_current.weight.data = target_linear.weight.data[keep_t]
    new_current.bias.data = target_linear.bias.data[keep_t]

    # 缩窄下一层的输入
    new_next = nn.Linear(new_out, next_linear.out_features)
    new_next.weight.data = next_linear.weight.data[:, keep_t]
    new_next.bias.data = next_linear.bias.data.clone()

    # 替换
    layers = list(module)
    layers[seq_idx] = new_current
    next_seq_idx = linear_layers[layer_index + 1][0]
    layers[next_seq_idx] = new_next

    setattr(node, side, nn.Sequential(*layers))
    _rebuild_optimizer(node)
    return True


# --- ActivationTracker ---

class ActivationTracker:
    """跟踪隐藏层各神经元的运行平均绝对激活值。

    用于 Narrow 决策：低活跃度神经元是剪除候选。
    """

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        # key: (side, layer_index), value: deque of tensors
        self._records: dict[tuple[str, int], deque[torch.Tensor]] = {}

    def record(self, side: str, layer_index: int,
               activations: torch.Tensor) -> None:
        """记录一步的隐藏层激活值。

        Args:
            side: "encoder" 或 "decoder"
            layer_index: Linear 层索引
            activations: 该层的输出激活，形状 (width,)
        """
        key = (side, layer_index)
        if key not in self._records:
            self._records[key] = deque(maxlen=self.window_size)
        self._records[key].append(activations.detach().abs())

    def get_low_activity_indices(self, side: str, layer_index: int,
                                  percentile: float = 25.0) -> list[int]:
        """返回低活跃度神经元的索引。

        Args:
            side: "encoder" 或 "decoder"
            layer_index: Linear 层索引
            percentile: 低于此百分位的神经元被标记

        Returns:
            低活跃度神经元的索引列表
        """
        key = (side, layer_index)
        if key not in self._records or len(self._records[key]) < 2:
            return []

        # 计算每个神经元的平均绝对激活
        stacked = torch.stack(list(self._records[key]))  # (T, width)
        mean_act = stacked.mean(dim=0)  # (width,)

        # 百分位阈值
        threshold = torch.quantile(mean_act, percentile / 100.0).item()
        return [i for i, v in enumerate(mean_act.tolist()) if v <= threshold]

    def clear(self, side: str | None = None,
              layer_index: int | None = None) -> None:
        """清除记录。"""
        if side is None:
            self._records.clear()
        elif layer_index is None:
            keys = [k for k in self._records if k[0] == side]
            for k in keys:
                del self._records[k]
        else:
            self._records.pop((side, layer_index), None)


def collect_activations(node: SEIANode, side: str,
                        observation_frame: torch.Tensor,
                        tracker: ActivationTracker) -> None:
    """采集一步中指定侧所有隐藏层的激活值并记录到 tracker。

    通过 forward hook 临时挂载采集。

    Args:
        node: 目标节点
        side: "encoder" 或 "decoder"
        observation_frame: 输入数据
        tracker: 激活追踪器
    """
    module = getattr(node, side)
    if isinstance(module, nn.Linear):
        return  # 单层无隐藏层可追踪

    linear_layers = _get_linear_layers(module)
    if len(linear_layers) < 2:
        return

    hooks = []
    # 追踪非最后一个 Linear 的输出（隐藏层）
    for li, (seq_idx, linear) in enumerate(linear_layers[:-1]):
        def make_hook(side_name, layer_idx):
            def hook_fn(mod, inp, out):
                tracker.record(side_name, layer_idx, out.detach())
            return hook_fn
        h = linear.register_forward_hook(make_hook(side, li))
        hooks.append(h)

    # 触发前向传播
    with torch.no_grad():
        if side == "encoder":
            module(observation_frame)
        else:
            pi_input = torch.zeros(node.config.prediction_interface_width)
            module(pi_input)

    # 清除 hooks
    for h in hooks:
        h.remove()


# --- MutationEngine ---

class MutationEngine:
    """变异引擎：触发判断 + 类型选择 + FM 验证循环。

    触发条件：FM 近零持续 N 步（spec §7.5）。
    验证：比较变异前后 FM，改善→保留，恶化→回退。
    """

    def __init__(self, config: SEIAConfig):
        self.config = config
        self._stagnation_count: int = 0

    def should_mutate(self, fm_tracker: FMTracker) -> bool:
        """判断是否应触发变异（详见 spec §7.5）。

        条件：FM 近零持续 mutation_stagnation_patience 步。
        """
        if abs(fm_tracker.latest_fm) < self.config.mutation_fm_threshold:
            self._stagnation_count += 1
        else:
            self._stagnation_count = 0

        return self._stagnation_count >= self.config.mutation_stagnation_patience

    def reset_stagnation(self) -> None:
        """变异后重置停滞计数器。"""
        self._stagnation_count = 0

    def select_mutation(self, node: SEIANode,
                        tracker: ActivationTracker | None = None,
                        side: str = "encoder") -> MutationType:
        """选择变异类型。

        策略（详见 spec §7.5 触发与验证）：
        - 单层 → Deepen（需要先创建隐藏层）
        - 多层 + 有低活跃神经元 → Narrow
        - 多层 + 无低活跃 → Widen

        Args:
            node: 目标节点
            tracker: 激活追踪器（可选，用于 Narrow 判断）
            side: 变异侧

        Returns:
            推荐的变异类型
        """
        depth = (_get_encoder_depth(node) if side == "encoder"
                 else _get_decoder_depth(node))

        if depth < 2:
            return MutationType.DEEPEN

        # 有追踪数据时检查是否有低活跃神经元
        if tracker is not None:
            low_indices = tracker.get_low_activity_indices(
                side, 0, self.config.mutation_narrow_percentile)
            if low_indices:
                return MutationType.NARROW

        return MutationType.WIDEN

    def snapshot_node(self, node: SEIANode) -> dict:
        """保存节点完整状态用于回退。

        用 deepcopy 保存整个模块结构 + optimizer。
        """
        return {
            "encoder": copy.deepcopy(node.encoder),
            "decoder": copy.deepcopy(node.decoder),
            "optimizer_state": copy.deepcopy(node.optimizer.state_dict()),
        }

    def rollback_node(self, node: SEIANode, snapshot: dict) -> None:
        """从快照恢复节点状态（变异回退）。

        Args:
            node: 目标节点
            snapshot: snapshot_node 返回的快照
        """
        node.encoder = snapshot["encoder"]
        node.decoder = snapshot["decoder"]
        _rebuild_optimizer(node)
        # 注意：optimizer 动量状态不恢复（结构可能已变），从头重建

    def try_mutation(self, node: SEIANode, mutation_type: MutationType,
                     data_gen, side: str = "encoder",
                     tracker: ActivationTracker | None = None) -> bool:
        """执行变异 + FM 验证循环（详见 spec §7.5）。

        1. deepcopy snapshot
        2. 施加变异 + rebuild optimizer
        3. 训练 validation_steps 步，计算 FM
        4. FM 改善 → 保留；FM 恶化 → rollback

        Args:
            node: 目标节点
            mutation_type: 变异类型
            data_gen: 数据生成器（需要有 step() 和 get_view_2d/get_frame 方法）
            side: 变异侧
            tracker: 激活追踪器（Narrow 需要）

        Returns:
            True = 变异保留，False = 回退
        """
        snapshot = self.snapshot_node(node)

        # 施加变异
        success = self._apply_mutation(node, mutation_type, side, tracker)
        if not success:
            self.rollback_node(node, snapshot)
            return False

        # 验证：训练 validation_steps 步，收集 FM
        fm_tracker = FMTracker(window_size=self.config.mutation_validation_steps)

        for _ in range(self.config.mutation_validation_steps):
            frame, target = self._get_data_pair(data_gen)
            pred = node.forward(frame)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            fm_tracker.record_step(
                err.item(), node.param_count, node.activation_count)

        # FM 判断：正值 = 改善
        total_fm = sum(fm_tracker.fm_history)
        if total_fm > 0:
            self.reset_stagnation()
            return True
        else:
            self.rollback_node(node, snapshot)
            return False

    def _apply_mutation(self, node: SEIANode, mutation_type: MutationType,
                        side: str,
                        tracker: ActivationTracker | None) -> bool:
        """施加指定变异。"""
        if mutation_type == MutationType.DEEPEN:
            h = (self.config.mutation_deepen_hidden_width
                 or node.config.prediction_interface_width)
            return mutate_deepen(node, side, hidden_width=h)
        elif mutation_type == MutationType.REDUCE:
            return mutate_reduce(node, side)
        elif mutation_type == MutationType.WIDEN:
            return mutate_widen(node, side, layer_index=0,
                                extra_neurons=self.config.mutation_widen_extra)
        elif mutation_type == MutationType.NARROW:
            if tracker is None:
                return False
            indices = tracker.get_low_activity_indices(
                side, 0, self.config.mutation_narrow_percentile)
            if not indices:
                return False
            return mutate_narrow(node, side, layer_index=0,
                                 remove_indices=indices,
                                 min_width=self.config.mutation_narrow_min_width)
        return False

    def _get_data_pair(self, data_gen) -> tuple[torch.Tensor, torch.Tensor]:
        """从数据生成器获取 (当前帧, 下一帧) 对。

        兼容不同数据生成器接口。
        """
        # ReactionDiffusionGenerator / GameOfLifeGenerator (2D)
        if hasattr(data_gen, 'get_view_2d'):
            frame = data_gen.get_view_2d(0, 0, 8, 8)
            data_gen.step()
            target = data_gen.get_view_2d(0, 0, 8, 8)
            return frame, target

        # ShiftSequenceGenerator (1D)
        if hasattr(data_gen, 'get_frame'):
            if not hasattr(data_gen, '_mutation_t'):
                data_gen._mutation_t = 0
            frame = data_gen.get_frame(data_gen._mutation_t)
            data_gen._mutation_t += 1
            target = data_gen.get_frame(data_gen._mutation_t)
            return frame, target

        raise ValueError(f"不支持的数据生成器类型: {type(data_gen)}")
