"""系统运行循环 + 结构决策 — spec §10, §5"""
from __future__ import annotations
import copy
from typing import Optional

import torch

from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, mutate_numeric
from src.receptor import Receptor, ObservationFrame
from src.evaluation import compute_fm
from src.link import Link, LinkGenome


class System:
    """SEIA 系统 — 管理 Cell 集合的运行循环

    单步五阶段: 感受→推理→学习→元学习→结构决策 — spec §10.1
    """

    def __init__(self, obs_dim: int, config: SystemConfig | None = None,
                 seed_genome=None):
        self.config = config or SystemConfig()
        self.obs_dim = obs_dim
        self.step_count = 0

        # 种子 Cell — spec §5.2
        genome = copy.deepcopy(seed_genome or SEED_GENOME)
        receptor = Receptor(offset=0, length=obs_dim, stride=1)
        seed = Cell(genome=genome, receptor=receptor)
        self.cells: list[Cell] = [seed]
        self.links: list[Link] = []

    def step(self, obs: ObservationFrame):
        """单步五阶段 — spec §10.1"""
        # Phase 1: 感受
        for cell in self.cells:
            if cell.receptor is not None:
                cell.infer(obs)

        # Phase 2+3 合并: 推理已在 infer 中完成，学习
        for cell in self.cells:
            if cell.state == CellState.ACTIVE:
                cell.learn()
            cell.record_error()

        # Phase 4: 元学习（TODO: Task 12 MetaLearner 集成）

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1

    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5"""
        if len(self.cells) >= self.config.max_cells:
            return

        new_cells = []
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            if len(cell.error_history) < 50:
                continue  # warmup

            # 检查 EXPAND 条件: 收敛后 ε 方差高 — spec §5.1
            recent = list(cell.error_history)[-20:]
            if len(recent) >= 20:
                variance = torch.tensor(recent).var().item()
                mean_err = torch.tensor(recent).mean().item()
                if variance > mean_err * 0.5 and cell.receptor is not None:
                    if cell.receptor.length > 1:
                        child = self._expand(cell)
                        if child:
                            new_cells.append(child)

        self.cells.extend(new_cells)

    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6"""
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        mother_receptor, child_receptor = cell.receptor.split()
        cell.receptor = mother_receptor
        # 重建母体 W
        cell.W = cell._rebuild_W()

        child_genome = mutate_numeric(cell.genome)
        child = Cell(genome=child_genome, receptor=child_receptor)

        # 建立 peer Link
        bw = min(cell.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw))
        cell.peers.append(link)
        child.peers.append(link)
        self.links.append(link)

        return child

    def predict(self) -> torch.Tensor:
        """获取 root Cell 的当前预测重建（单 Cell 场景）"""
        root = self.cells[0]
        return root.W(root.mu)
