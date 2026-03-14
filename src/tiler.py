"""
AutoTiler — 自动视野扩展。

给定输入维度和每节点视野宽度，自动计算 tile 数量。
支持 full（一次铺满）和 grow（误差平台期驱动扩展）两种模式。

Spec §14.6 输入维度的扩展、§14.6.1 固定视野与不重叠切分。
"""
from __future__ import annotations

import math
from collections import deque

import torch


class AutoTiler:
    """自动视野铺展器。

    将任意长度的 1D 输入分割为固定宽度的 tile，每个 tile 对应一个独立的
    感知视野。不重叠，不足部分零填充。

    mode="full": 初始即激活全部 tile（ceil(input_dim / node_width)）。
    mode="grow": 初始 1 个 tile，误差平台期触发逐步扩展。
    """

    def __init__(
        self,
        input_dim: int,
        node_width: int,
        mode: str = "full",
        grow_patience: int = 200,
        grow_threshold: float = 0.01,
    ):
        assert input_dim > 0, f"input_dim 必须 > 0, got {input_dim}"
        assert node_width > 0, f"node_width 必须 > 0, got {node_width}"
        assert mode in ("full", "grow"), f"mode 必须是 'full' 或 'grow', got {mode!r}"

        self.input_dim = input_dim
        self.node_width = node_width
        self.mode = mode
        self.max_tiles = math.ceil(input_dim / node_width)

        if mode == "full":
            self.active_tiles = self.max_tiles
        else:
            self.active_tiles = 1

        self._grow_patience = grow_patience
        self._grow_threshold = grow_threshold
        self._error_history: deque[float] = deque(maxlen=grow_patience)
        self._growth_events: list[dict] = []

    def extract(self, data: torch.Tensor) -> list[torch.Tensor]:
        """将 1D 输入切为 active_tiles 个 node_width 宽的 tile。

        最后一个 tile 若不足 node_width 则零填充。
        仅返回已激活的 tile。
        """
        assert data.dim() == 1, f"输入必须是一维, got {data.dim()}D"
        tiles: list[torch.Tensor] = []
        for i in range(self.active_tiles):
            start = i * self.node_width
            end = min(start + self.node_width, self.input_dim)
            chunk = data[start:end]
            if chunk.shape[0] < self.node_width:
                padded = torch.zeros(self.node_width, device=data.device)
                padded[: chunk.shape[0]] = chunk
                tiles.append(padded)
            else:
                tiles.append(chunk.clone())
        return tiles

    def record_error(self, avg_error: float, step: int = -1) -> bool:
        """记录当前步平均误差，判断是否触发 tile 扩展。

        返回 True 表示刚激活了一个新 tile。
        """
        if self.mode != "grow" or self.active_tiles >= self.max_tiles:
            return False

        self._error_history.append(avg_error)

        if len(self._error_history) < self._grow_patience:
            return False

        first_half = list(self._error_history)[: self._grow_patience // 2]
        second_half = list(self._error_history)[self._grow_patience // 2 :]
        mean_first = sum(first_half) / len(first_half)
        mean_second = sum(second_half) / len(second_half)
        denominator = abs(mean_first) + 1e-8
        relative_change = abs(mean_second - mean_first) / denominator

        if relative_change < self._grow_threshold:
            self.active_tiles += 1
            self._error_history.clear()
            self._growth_events.append({
                "step": step,
                "new_active": self.active_tiles,
                "error_at_grow": avg_error,
            })
            return True

        return False

    @property
    def fully_covered(self) -> bool:
        """是否已覆盖全部输入。"""
        return self.active_tiles >= self.max_tiles

    @property
    def coverage_ratio(self) -> float:
        """当前覆盖的输入比例。"""
        covered = min(self.active_tiles * self.node_width, self.input_dim)
        return covered / self.input_dim
