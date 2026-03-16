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


def allocate_receptors(
    mother: Receptor,
    error_profile: list[float],
    n_children: int,
) -> tuple[Receptor, list[Receptor]]:
    """按误差分布将母体感受野分配给 n_children 个子代 — spec §5.6

    Args:
        mother: 母体感受器
        error_profile: 感受野内各位置的平均误差
        n_children: 子代数量

    Returns:
        (new_mother_receptor, list_of_child_receptors)
    """
    start = mother.offset
    length = mother.length
    stride = mother.stride

    if n_children == 0:
        return mother, []

    # 按误差累积分布确定切割点
    total_error = sum(error_profile) if sum(error_profile) > 0 else 1.0
    cumsum = []
    acc = 0.0
    for e in error_profile:
        acc += e
        cumsum.append(acc / total_error)

    # n_children + 1 个区间（含母体），共 n_children+2 个边界
    # boundaries 存储的是区间右端点（不含），即区间 [boundaries[i], boundaries[i+1])
    boundaries = [0]  # 起始
    for i in range(1, n_children + 1):
        target = i / (n_children + 1)
        # 找到累积分布超过 target 的第一个位置，+1 使区间右端点包含该位置
        pos = len(cumsum) - 1
        for j, c in enumerate(cumsum):
            if c >= target:
                pos = j + 1  # 包含该位置（右端开区间）
                break
        boundaries.append(min(length, max(1, pos)))
    boundaries.append(length)

    # 重叠边距：防止产生 length=0 的感受器，至少保证 1
    overlap_margin = max(1, length // (n_children * 4)) if n_children > 0 else 0

    # 母体保留第一个区间
    m_length = max(1, boundaries[1])
    new_mother = Receptor(offset=start, length=m_length, stride=stride)

    # 子代各取一个区间 ± overlap_margin
    children = []
    for i in range(n_children):
        c_begin = max(0, boundaries[i + 1] - overlap_margin)
        c_end = min(length, boundaries[i + 2] + overlap_margin)
        c_length = max(1, c_end - c_begin)
        children.append(Receptor(
            offset=start + c_begin * stride,
            length=c_length,
            stride=stride,
        ))

    return new_mother, children
