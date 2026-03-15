"""
Serializer — 滑动窗口序列化器。

将任意长度的一维数据转换为固定宽度的帧序列。
用时间维度替代空间 Tile 切分，支持可变长输入。

stride 按百分比配置（解耦于 chunk_width），每次移动固定长度。
"""
import torch


class Serializer:
    """滑动窗口序列化器。

    chunk_width: 窗口宽度（固定）
    stride_pct: 步长占窗口的百分比，stride = max(1, int(chunk_width * stride_pct))
    """

    def __init__(self, chunk_width: int, stride_pct: float = 0.5):
        assert chunk_width > 0, f"chunk_width 必须 > 0, got {chunk_width}"
        assert 0 < stride_pct <= 1.0, f"stride_pct 必须在 (0, 1.0], got {stride_pct}"
        self.chunk_width = chunk_width
        self.stride_pct = stride_pct
        self.stride = max(1, int(chunk_width * stride_pct))

    def serialize(self, data: torch.Tensor) -> list[torch.Tensor]:
        """将一维数据切分为固定宽度的 chunk 列表。

        尾部不足 chunk_width 的部分零填充为完整 chunk。
        """
        assert data.dim() == 1, f"输入必须是一维, got {data.dim()}D"
        length = data.shape[0]
        if length == 0:
            return [torch.zeros(self.chunk_width)]

        chunks: list[torch.Tensor] = []
        pos = 0
        while pos + self.chunk_width <= length:
            chunks.append(data[pos : pos + self.chunk_width].clone())
            pos += self.stride

        if not chunks or pos < length:
            last = torch.zeros(self.chunk_width)
            remaining = min(length - pos, self.chunk_width)
            if remaining > 0:
                last[:remaining] = data[pos : pos + remaining]
            chunks.append(last)

        return chunks

    @property
    def num_chunks(self) -> int:
        """不含数据的理论 chunk 数（调试用）。"""
        return 0

    def count_chunks(self, data_length: int) -> int:
        """计算给定数据长度的 chunk 数。"""
        if data_length <= 0:
            return 1
        n = 0
        pos = 0
        while pos + self.chunk_width <= data_length:
            n += 1
            pos += self.stride
        if n == 0 or pos < data_length:
            n += 1
        return n
