"""任务定义 — 验证结构适应与专化能力

PatternSwitchTask: 简单模式切换（Step 40 证明过于简单）
MultiPatternTask: 多模式同时存在，需要节点专化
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


class MultiPatternTask:
    """多模式同时存在的任务 — 需要节点专化才能做好。

    K 种不同的非线性映射同时存在。每步随机选一种。
    输入 = [one-hot 模式标识(K维) | 数据(d_data维)]
    输出 = f_k(数据)，其中 f_k 是第 k 种映射

    为什么需要专化：
    - 如果所有节点统一处理所有模式 → 模式间干扰
    - 如果不同节点组专化为不同模式 → 干扰消除，精度提升
    - 动态图可以通过位置漂移形成专化子图
    """

    def __init__(self, n_patterns: int = 3, d_data: int = 4, d_out: int = 4,
                 seed: int = 42):
        self.n_patterns = n_patterns
        self.d_data = d_data
        self.d_out = d_out
        self.d_in = n_patterns + d_data  # one-hot + 数据
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        # K 种不同的映射：线性 + 不同的非线性变换
        self.weights = []
        self.biases = []
        for _ in range(n_patterns):
            W = torch.randn(d_data, d_out, generator=rng) * 0.5
            b = torch.randn(d_out, generator=rng) * 0.3
            self.weights.append(W)
            self.biases.append(b)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成多模式序列。

        返回 (x, y, pattern_ids)
        x: (T, d_in) — 含 one-hot 模式标识
        y: (T, d_out) — 目标输出
        pattern_ids: (T,) — 每步的模式 ID
        """
        rng = torch.Generator().manual_seed(self.seed + 1000)

        # 随机选模式
        pattern_ids = torch.randint(0, self.n_patterns, (total_steps,),
                                    generator=rng)
        # 随机数据
        data = torch.randn(total_steps, self.d_data, generator=rng)

        # one-hot 模式标识
        one_hot = torch.zeros(total_steps, self.n_patterns)
        one_hot.scatter_(1, pattern_ids.unsqueeze(1), 1.0)

        # 拼接输入
        x = torch.cat([one_hot, data], dim=1)

        # 计算目标：每种模式用不同的非线性变换
        y = torch.zeros(total_steps, self.d_out)
        for k in range(self.n_patterns):
            mask = pattern_ids == k
            if mask.any():
                # f_k(data) = tanh(data @ W_k + b_k) — 非线性使任务不平凡
                y[mask] = torch.tanh(data[mask] @ self.weights[k] + self.biases[k])

        return x, y, pattern_ids
