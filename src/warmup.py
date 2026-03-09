"""
节点热身训练机制。

所有节点（种子 + 分裂子代）经历统一热身流程：
  收集输入数据到缓冲区 → 随机 mask 训练 → loss 收敛 → 冻结

热身使用输入快照缓冲区中的帧对，对输入施加随机掩码训练。
收敛后直接冻结节点参数（快速冻结，不走 FreezingTracker 流程）。

默认不使能（config.warmup_enabled=False）。
"""
import random
from collections import deque

import torch
from torch import Tensor

from src.config import SEIAConfig
from src.node import SEIANode


class InputSnapshotBuffer:
    """输入帧对快照缓冲区。

    持续记录 (current_frame, next_frame) 帧对。
    当节点需要热身时，提供最近 N 步的输入数据。
    初始种子和分裂子代均使用同一缓冲区。
    """

    def __init__(self, max_size: int = 100):
        self._buffer: deque[tuple[Tensor, Tensor]] = deque(maxlen=max_size)

    def record(self, current: Tensor, next_frame: Tensor) -> None:
        """记录一对帧（detach+clone 避免计算图泄漏）。"""
        self._buffer.append((current.detach().clone(), next_frame.detach().clone()))

    def get_snapshot(self) -> list[tuple[Tensor, Tensor]]:
        """返回缓冲区中所有帧对的副本。"""
        return list(self._buffer)

    @property
    def size(self) -> int:
        return len(self._buffer)


def apply_random_mask(
    frame: Tensor, mask_ratio: float
) -> tuple[Tensor, Tensor]:
    """对帧应用随机掩码。

    Args:
        frame: 输入帧张量
        mask_ratio: 被遮蔽的比例（0~1），0=不遮蔽，1=全遮蔽

    Returns:
        masked_frame: 部分元素被置零的帧
        random_mask: 1=保留，0=被遮蔽
    """
    random_mask = (torch.rand_like(frame) >= mask_ratio).float()
    masked_frame = frame * random_mask
    return masked_frame, random_mask


def node_warmup(
    node: SEIANode,
    snapshot: list[tuple[Tensor, Tensor]],
    config: SEIAConfig,
    mask: Tensor | None = None,
) -> tuple[list[float], bool]:
    """节点热身训练（所有节点统一使用）。

    对节点在输入快照上进行局部训练：
    1. 每步从快照中随机采样一对帧
    2. 对输入帧随机 mask 掉 warmup_mask_ratio 比例的元素（置零）
    3. 节点前向预测 → 计算误差 → 局部更新
    4. 监测 loss 收敛：窗口内 loss 变化率 < threshold → 停止
    5. 收敛后冻结节点（requires_grad=False）

    适用于：
    - 初始种子节点：在初始数据上热身
    - 分裂子代节点：在母体输入快照上热身

    Args:
        node: 要热身的节点
        snapshot: 输入帧对列表 [(current, next_frame), ...]
        config: 配置
        mask: 可选的误差计算掩码（如 semantic_weight 掩码）

    Returns:
        losses: 热身过程的 loss 列表
        frozen: 是否已冻结（收敛=True，达到最大步数仍未收敛=False）
    """
    if not snapshot:
        return [], False

    losses: list[float] = []
    window = config.warmup_convergence_window

    for step in range(config.warmup_max_steps):
        # 随机采样一对帧
        current, next_frame = random.choice(snapshot)

        # 对输入施加随机 mask
        masked_input, _ = apply_random_mask(current, config.warmup_mask_ratio)

        # 前向预测 → 计算误差 → 局部更新
        pred = node.forward(masked_input)
        err = node.compute_prediction_error(pred, next_frame, mask=mask)
        loss = node.local_update(err)
        losses.append(loss)

        # 收敛检测：窗口内 loss 变化率
        if len(losses) >= window:
            recent = losses[-window:]
            half = window // 2
            first_half_mean = sum(recent[:half]) / half
            second_half_mean = sum(recent[half:]) / (window - half)
            eps = 1e-10
            change_rate = abs(second_half_mean - first_half_mean) / (first_half_mean + eps)
            if change_rate < config.warmup_convergence_threshold:
                # 收敛 → 冻结节点
                _freeze_node(node)
                return losses, True

    # 未收敛，不冻结
    return losses, False


def _freeze_node(node: SEIANode) -> None:
    """热身专用快速冻结：所有参数 requires_grad=False。"""
    for module in [node.encoder, node.decoder]:
        for param in module.parameters():
            param.requires_grad = False
