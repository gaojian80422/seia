"""
1D 位移序列生成器。

循环右移的 one-hot 二进制序列，用于 Step 0 验证。
详见 testing rules: Phase 1 成功标准 Step 0。

支持观察帧语义区域（详见 spec §14）：
- 感知区域：one-hot 位置编码
- 语义区域（可选）：象限标签 one-hot
"""
import torch


class ShiftSequenceGenerator:
    """循环右移序列：[1,0,...] → [0,1,...] → ... → 循环回起点。

    每帧是 one-hot 向量，周期 = width。
    semantic_width > 0 时附加语义区域（象限标签），详见 spec §14。
    """

    def __init__(self, width: int = 16, semantic_width: int = 0):
        self.width = width
        self.semantic_width = semantic_width  # 0 = 纯感知，无语义区域

    @property
    def frame_width(self) -> int:
        """完整观察帧宽度 = 感知区域 + 语义区域。"""
        return self.width + self.semantic_width

    def get_frame(self, t: int) -> torch.Tensor:
        """返回时间步 t 的观察帧。

        semantic_width > 0 时附加语义区域（象限标签 one-hot）。
        位置 = t % width，该位置为 1.0，其余为 0.0。
        """
        frame = torch.zeros(self.frame_width)
        position = t % self.width
        frame[position] = 1.0
        if self.semantic_width > 0:
            # 语义区域：象限标签 one-hot（位置 0-3→Q0, 4-7→Q1, ...）
            quadrant = position // (self.width // self.semantic_width)
            frame[self.width + quadrant] = 1.0
        return frame

    def get_mask(self, training: bool = True) -> torch.Tensor:
        """掩码向量（详见 spec §14 掩码机制）。

        训练时全 1（所有区域有观察值），
        推理时语义区域置 0（需要系统预测）。
        """
        mask = torch.ones(self.frame_width)
        if not training and self.semantic_width > 0:
            mask[self.width:] = 0.0
        return mask
