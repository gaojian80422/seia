"""算子库与知识传承 — spec §11"""
from __future__ import annotations
import copy
import random
from dataclasses import dataclass
from typing import Optional, Any

from src.genome import Genome


@dataclass
class ArchivedOperator:
    """归档算子 — spec §11.1"""
    genome: Genome
    weights: Any  # state_dict 或 None
    fm_score: float


class OperatorLibrary:
    """算子库: 预设 + 归档 — spec §11"""

    def __init__(self, max_size: int = 500):
        self.max_size = max_size
        self._archive: list[ArchivedOperator] = []

    @property
    def size(self) -> int:
        return len(self._archive)

    def archive(self, genome: Genome, weights: Any,
                fm_score: float):
        """归档冻结 Cell 的基因组 — spec §11.4"""
        entry = ArchivedOperator(
            genome=copy.deepcopy(genome),
            weights=copy.deepcopy(weights),
            fm_score=fm_score,
        )
        self._archive.append(entry)
        # 淘汰低价值归档
        if len(self._archive) > self.max_size:
            self._archive.sort(key=lambda x: x.fm_score)
            self._archive = self._archive[len(self._archive) - self.max_size:]

    def retrieve_best(self) -> Optional[ArchivedOperator]:
        """获取最高 FM 的归档"""
        if not self._archive:
            return None
        return max(self._archive, key=lambda x: x.fm_score)

    def retrieve_random(self) -> Optional[ArchivedOperator]:
        """随机获取一个归档"""
        if not self._archive:
            return None
        return random.choice(self._archive)
