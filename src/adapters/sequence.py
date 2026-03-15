"""序列适配器 — spec §8"""
import torch
from src.receptor import ObservationFrame


class SequenceAdapter:
    """将 1D 序列数据转为 ObservationFrame"""

    def to_frame(self, data: torch.Tensor,
                 timestamp: int = 0) -> ObservationFrame:
        return ObservationFrame(raw=data.flatten().float(), timestamp=timestamp)
