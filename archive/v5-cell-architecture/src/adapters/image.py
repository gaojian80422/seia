"""图像适配器 — spec §8"""
import torch
from src.receptor import ObservationFrame


class ImageAdapter:
    """将图像数据转为 ObservationFrame — spec §8.1, §8.4"""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def to_frame(self, image: torch.Tensor, label: int | None = None,
                 timestamp: int = 0) -> ObservationFrame:
        flat = image.flatten().float()
        if self.num_classes > 0:
            if label is not None:
                onehot = torch.zeros(self.num_classes)
                onehot[label] = 1.0
            else:
                onehot = torch.zeros(self.num_classes)
            flat = torch.cat([flat, onehot])
        return ObservationFrame(raw=flat, timestamp=timestamp)
