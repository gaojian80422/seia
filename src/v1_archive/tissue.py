"""
Tissue — 分形空间组合。

Cell 在空间上的组合，遵循相同的治理模式：predict → compare → adapt。
治理自相似性：Tissue 对 Cell 的管理模式与 Cell 对 children 的管理模式相同。

吸收：topology.py + routing.py
详见 spec §6（家族）、§10（路由）、§14.6.1（固定视野与不重叠切分）。
"""
from dataclasses import replace

import torch

from src.config import SEIAConfig
from src.cell import Cell, CellState
from src.link import Link


class Tissue:
    """分形空间组合 —— Cell 的集体。

    2D 网格管理器，每个 Cell 负责输入空间的一个不重叠区域。
    1D 场景使用 rows=1。
    """

    def __init__(
        self,
        config: SEIAConfig,
        rows: int,
        cols: int,
        patch_h: int,
        patch_w: int,
    ):
        """
        Args:
            config: 全局配置
            rows: 网格行数（最大可容纳的行）
            cols: 网格列数
            patch_h: 每个 Cell 的视野高度
            patch_w: 每个 Cell 的视野宽度
        """
        self.config = config
        self.rows = rows
        self.cols = cols
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.max_rows = rows
        self.max_cols = cols

        self.cells: dict[tuple[int, int], Cell] = {}
        self.links: dict[
            tuple[tuple[int, int], tuple[int, int]], Link
        ] = {}

    # ===== 组合接口 =====

    def add_cell(self, r: int, c: int) -> Cell:
        """在指定 2D 位置创建 Cell。input_width = patch_h × patch_w。"""
        pos = (r, c)
        assert 0 <= r < self.max_rows and 0 <= c < self.max_cols, (
            f"位置 {pos} 超出范围 ({self.max_rows}, {self.max_cols})"
        )
        assert pos not in self.cells, f"位置 {pos} 已有 Cell"

        frame_width = self.patch_h * self.patch_w
        cell_config = replace(self.config, input_width=frame_width)
        cell = Cell(cell_config)
        self.cells[pos] = cell
        return cell

    def add_cell_from_parent(
        self, r: int, c: int, parent: Cell
    ) -> Cell:
        """从母体克隆+变异创建子代 Cell。"""
        pos = (r, c)
        assert 0 <= r < self.max_rows and 0 <= c < self.max_cols, (
            f"位置 {pos} 超出范围 ({self.max_rows}, {self.max_cols})"
        )
        assert pos not in self.cells, f"位置 {pos} 已有 Cell"

        frame_width = self.patch_h * self.patch_w
        cell_config = replace(self.config, input_width=frame_width)
        child = parent.clone_mutate(cell_config)
        self.cells[pos] = child
        return child

    def _link_key(
        self, a: tuple[int, int], b: tuple[int, int]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """标准化连接键（字典序较小的在前）。"""
        return (a, b) if a < b else (b, a)

    def connect(
        self, pos_a: tuple[int, int], pos_b: tuple[int, int]
    ) -> Link:
        """建立两个位置间的 Link。已存在则返回现有连接。"""
        assert pos_a in self.cells, f"位置 {pos_a} 无 Cell"
        assert pos_b in self.cells, f"位置 {pos_b} 无 Cell"
        key = self._link_key(pos_a, pos_b)
        if key in self.links:
            return self.links[key]
        link = Link(self.config)
        self.links[key] = link
        return link

    def get_link(
        self, pos_a: tuple[int, int], pos_b: tuple[int, int]
    ) -> Link | None:
        """获取两个位置间的 Link（如有）。"""
        key = self._link_key(pos_a, pos_b)
        return self.links.get(key)

    # ===== 空间管理 =====

    def get_neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        """获取已有邻居（4 方向）。"""
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in self.cells:
                neighbors.append((nr, nc))
        return neighbors

    def get_empty_neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        """获取空邻居位置（可用于横向分裂）。"""
        candidates = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < self.max_rows
                and 0 <= nc < self.max_cols
                and (nr, nc) not in self.cells
            ):
                candidates.append((nr, nc))
        return candidates

    # ===== 推理路由（spec §10.1）=====

    def route(
        self,
        observation_frame: torch.Tensor,
        perception_width: int,
    ) -> tuple[int, torch.Tensor | None]:
        """推理路由：选择感知误差最低的 Cell。

        Args:
            observation_frame: 完整输入帧（推理模式）
            perception_width: 感知区域宽度

        Returns:
            selected_index: 选中 Cell 的位置索引
            semantic_prediction: 语义区域预测（如有）
        """
        positions = sorted(self.cells.keys())
        if not positions:
            return -1, None

        best_idx = -1
        best_error = float("inf")
        best_pred = None

        with torch.no_grad():
            for i, pos in enumerate(positions):
                cell = self.cells[pos]
                pred = cell.predict(observation_frame)
                err = (
                    (pred[:perception_width]
                     - observation_frame[:perception_width]) ** 2
                ).mean().item()
                if err < best_error:
                    best_error = err
                    best_idx = i
                    best_pred = pred

        semantic_pred = None
        if best_pred is not None and len(observation_frame) > perception_width:
            semantic_pred = best_pred[perception_width:].clone()

        return best_idx, semantic_pred

    # ===== 属性 =====

    @property
    def node_count(self) -> int:
        """总节点数（含各 Cell 的纵向子代）。"""
        count = len(self.cells)
        for cell in self.cells.values():
            count += len(cell.children)
        return count

    @property
    def positions(self) -> list[tuple[int, int]]:
        """所有已占用位置（排序）。"""
        return sorted(self.cells.keys())
