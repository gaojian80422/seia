"""任务定义 — 验证结构适应与专化能力

PatternSwitchTask: 简单模式切换（Step 40 证明过于简单）
MultiPatternTask: 多模式同时存在
ProgressiveTask: 渐进增加模式数，核心测试自生长
"""
import torch


class PatternSwitchTask:
    """生成模式切换序列。前 switch_at 步用 A1，之后用 A2。"""

    def __init__(self, d_in: int, d_out: int, switch_at: int, seed: int = 42):
        self.d_in = d_in
        self.d_out = d_out
        self.switch_at = switch_at
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        self.A1 = torch.randn(d_in, d_out, generator=rng)
        self.A2 = torch.randn(d_in, d_out, generator=rng)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = torch.Generator().manual_seed(self.seed + 1000)
        x = torch.randn(total_steps, self.d_in, generator=rng)
        y = torch.zeros(total_steps, self.d_out)
        y[:self.switch_at] = x[:self.switch_at] @ self.A1
        y[self.switch_at:] = x[self.switch_at:] @ self.A2
        return x, y


class MultiPatternTask:
    """多模式同时存在。输入 = [one-hot | data]，输出 = tanh(data @ W_k + b_k)。"""

    def __init__(self, n_patterns: int = 3, d_data: int = 4, d_out: int = 4,
                 seed: int = 42):
        self.n_patterns = n_patterns
        self.d_data = d_data
        self.d_out = d_out
        self.d_in = n_patterns + d_data
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        self.weights = []
        self.biases = []
        for _ in range(n_patterns):
            W = torch.randn(d_data, d_out, generator=rng) * 0.5
            b = torch.randn(d_out, generator=rng) * 0.3
            self.weights.append(W)
            self.biases.append(b)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = torch.Generator().manual_seed(self.seed + 1000)
        pattern_ids = torch.randint(0, self.n_patterns, (total_steps,), generator=rng)
        data = torch.randn(total_steps, self.d_data, generator=rng)
        one_hot = torch.zeros(total_steps, self.n_patterns)
        one_hot.scatter_(1, pattern_ids.unsqueeze(1), 1.0)
        x = torch.cat([one_hot, data], dim=1)

        y = torch.zeros(total_steps, self.d_out)
        for k in range(self.n_patterns):
            mask = pattern_ids == k
            if mask.any():
                y[mask] = torch.tanh(data[mask] @ self.weights[k] + self.biases[k])
        return x, y, pattern_ids


class ProgressiveTask:
    """渐进多模式任务 — 模式数随时间增加。

    每 phase_length 步增加一种新模式。
    先只有模式0，然后模式0+1，然后0+1+2...
    输入 = [max_patterns 维 one-hot | d_data 维数据]
    这迫使系统在任务复杂度增长时扩展能力。
    """

    def __init__(self, max_patterns: int = 4, d_data: int = 4, d_out: int = 4,
                 phase_length: int = 200, seed: int = 42):
        self.max_patterns = max_patterns
        self.d_data = d_data
        self.d_out = d_out
        self.d_in = max_patterns + d_data
        self.phase_length = phase_length
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        self.weights = []
        self.biases = []
        for _ in range(max_patterns):
            W = torch.randn(d_data, d_out, generator=rng) * 0.5
            b = torch.randn(d_out, generator=rng) * 0.3
            self.weights.append(W)
            self.biases.append(b)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (x, y, pattern_ids, active_patterns_per_step)"""
        rng = torch.Generator().manual_seed(self.seed + 1000)

        pattern_ids = torch.zeros(total_steps, dtype=torch.long)
        active_patterns = torch.zeros(total_steps, dtype=torch.long)

        for t in range(total_steps):
            # 当前阶段有多少种活跃模式
            phase = min(t // self.phase_length + 1, self.max_patterns)
            active_patterns[t] = phase
            # 从活跃模式中随机选一个
            pattern_ids[t] = torch.randint(0, phase, (1,), generator=rng).item()

        data = torch.randn(total_steps, self.d_data, generator=rng)
        one_hot = torch.zeros(total_steps, self.max_patterns)
        one_hot.scatter_(1, pattern_ids.unsqueeze(1), 1.0)
        x = torch.cat([one_hot, data], dim=1)

        y = torch.zeros(total_steps, self.d_out)
        for k in range(self.max_patterns):
            mask = pattern_ids == k
            if mask.any():
                y[mask] = torch.tanh(data[mask] @ self.weights[k] + self.biases[k])

        return x, y, pattern_ids, active_patterns
