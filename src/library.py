"""
Library — 集体记忆。

冻结 Cell 快照存入库，通过 PI 输出模式（特征身份码）进行余弦相似度检索，
支持从库恢复可训练 Cell。

吸收：operator_library.py
详见 spec §12（算子库）、§8.2（冻结快照）。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum, auto

import torch
import torch.nn as nn

from src.config import SEIAConfig


class OperatorStatus(Enum):
    """算子状态（spec §12.3）。"""
    ACTIVE = auto()
    SUPERSEDED = auto()


@dataclass
class OperatorEntry:
    """算子库条目。"""
    operator_id: str
    identity_code: torch.Tensor
    encoder: nn.Module
    decoder: nn.Module
    fm_value: float = 0.0
    frozen_error: float = 0.0
    environment_tag: str = ""
    status: OperatorStatus = OperatorStatus.ACTIVE


class Library:
    """集体记忆 —— 冻结模式的永久存储。"""

    def __init__(self):
        self._entries: dict[str, OperatorEntry] = {}
        self._next_id: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def active_count(self) -> int:
        return sum(
            1 for e in self._entries.values()
            if e.status == OperatorStatus.ACTIVE
        )

    def register(
        self,
        cell,
        identity_code: torch.Tensor,
        fm_value: float = 0.0,
        frozen_error: float = 0.0,
        environment_tag: str = "",
    ) -> str:
        """冻结 Cell 入库（spec §8.2 + §12.1）。deepcopy 存储。"""
        op_id = f"op_{self._next_id:04d}"
        self._next_id += 1
        entry = OperatorEntry(
            operator_id=op_id,
            identity_code=identity_code.detach().clone(),
            encoder=copy.deepcopy(cell.encoder),
            decoder=copy.deepcopy(cell.decoder),
            fm_value=fm_value,
            frozen_error=frozen_error,
            environment_tag=environment_tag,
        )
        self._entries[op_id] = entry
        return op_id

    def retrieve(
        self,
        query: torch.Tensor,
        top_k: int = 1,
        threshold: float = 0.0,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]:
        """余弦相似度检索（spec §12.2）。"""
        q = query.detach().float()
        if q.norm() < 1e-10:
            return []

        results: list[tuple[str, float]] = []
        for entry in self._entries.values():
            if entry.status == OperatorStatus.SUPERSEDED and not include_superseded:
                continue
            stored = entry.identity_code.float()
            if stored.norm() < 1e-10:
                continue
            sim = torch.nn.functional.cosine_similarity(
                q.unsqueeze(0), stored.unsqueeze(0)
            ).item()
            if entry.status == OperatorStatus.SUPERSEDED:
                sim *= 0.8
            if sim >= threshold:
                results.append((entry.operator_id, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def instantiate(self, op_id: str, config: SEIAConfig):
        """从库恢复为可训练 Cell（spec §12.3）。"""
        from src.cell import Cell

        entry = self._entries.get(op_id)
        if entry is None:
            return None

        cell = Cell(config)
        cell.encoder = copy.deepcopy(entry.encoder)
        cell.decoder = copy.deepcopy(entry.decoder)
        for p in cell._all_params():
            p.requires_grad = True
        cell.optimizer = torch.optim.Adam(cell._pos_params(), lr=config.lr)
        if config.unit_type == "adversarial":
            cell._neg_optimizer = torch.optim.Adam(
                cell._neg_params(), lr=config.lr * config.lr_neg_ratio
            )
        return cell

    def get_entry(self, op_id: str) -> OperatorEntry | None:
        return self._entries.get(op_id)

    def mark_superseded(self, op_id: str) -> bool:
        """标记算子为 SUPERSEDED（spec §12.3）。"""
        entry = self._entries.get(op_id)
        if entry is None:
            return False
        entry.status = OperatorStatus.SUPERSEDED
        return True

    def get_all_entries(self) -> list[OperatorEntry]:
        return list(self._entries.values())
