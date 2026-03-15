"""感受器与观察帧 — spec §8"""
from __future__ import annotations
from dataclasses import dataclass

import torch


@dataclass
class ObservationFrame:
    """统一输入格式 — spec §8.1"""
    raw: torch.Tensor  # 1D 浮点向量
    timestamp: int


@dataclass
class Receptor:
    """可演化感受器 — spec §8.2"""
    offset: int
    length: int
    stride: int

    @property
    def output_dim(self) -> int:
        return self.length

    def extract(self, obs: ObservationFrame) -> torch.Tensor:
        """从 observation 中提取本 Cell 视野"""
        indices = list(range(
            self.offset,
            min(self.offset + self.length * self.stride, len(obs.raw)),
            self.stride,
        ))
        return obs.raw[indices]

    def split(self) -> tuple[Receptor, Receptor]:
        """EXPAND 分裂时的感受器分割 — spec §5.6"""
        half = self.length // 2
        if self.stride > 1:
            # 情况 A: stride 减半
            s_new = max(self.stride // 2, 1)
            mother = Receptor(self.offset, half, s_new)
            child = Receptor(self.offset + half * s_new, half, s_new)
        else:
            # 情况 B: stride=1，纯缩小 length
            mother = Receptor(self.offset, half, 1)
            child = Receptor(self.offset + half, self.length - half, 1)
        return mother, child
