"""
1D 位移序列生成器。

循环右移的 one-hot 二进制序列，用于 Step 0 验证。
详见 testing rules: Phase 1 成功标准 Step 0。
"""
import torch


class ShiftSequenceGenerator:
    """循环右移序列：[1,0,...] → [0,1,...] → ... → 循环回起点。

    每帧是 one-hot 向量，周期 = width。
    """

    def __init__(self, width: int = 16):
        self.width = width

    def get_frame(self, t: int) -> torch.Tensor:
        """返回时间步 t 的观察帧（one-hot 向量）。

        位置 = t % width，该位置为 1.0，其余为 0.0。
        """
        frame = torch.zeros(self.width)
        position = t % self.width
        frame[position] = 1.0
        return frame
