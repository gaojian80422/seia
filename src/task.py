"""模式切换序列任务 — 验证结构适应能力的最小任务

任务：预测 y = A·x，其中 A 在 switch_at 时刻从 A1 切换到 A2。
系统必须检测到切换并适应新的映射。
"""
import torch


class PatternSwitchTask:
    """生成模式切换序列。

    前 switch_at 步使用映射 A1，之后使用 A2。
    输入 x 是标准正态随机向量。
    """

    def __init__(self, d_in: int, d_out: int, switch_at: int, seed: int = 42):
        self.d_in = d_in
        self.d_out = d_out
        self.switch_at = switch_at
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        # 两个不同的线性映射
        self.A1 = torch.randn(d_in, d_out, generator=rng)
        self.A2 = torch.randn(d_in, d_out, generator=rng)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """生成序列。返回 (x, y)，各形状 (total_steps, d)。"""
        rng = torch.Generator().manual_seed(self.seed + 1000)
        x = torch.randn(total_steps, self.d_in, generator=rng)

        y = torch.zeros(total_steps, self.d_out)
        y[:self.switch_at] = x[:self.switch_at] @ self.A1
        y[self.switch_at:] = x[self.switch_at:] @ self.A2

        return x, y
