"""
数据生成器。

Step 0: ShiftSequenceGenerator — 循环右移 one-hot 序列
Step 1: Rule110Generator — Rule 110 细胞自动机

详见 testing rules: Phase 1 成功标准。
支持观察帧语义区域（详见 spec §14）。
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


class Rule110Generator:
    """Rule 110 细胞自动机生成器。

    Rule 110 是图灵完备的一维细胞自动机。
    规则表（邻域 → 下一状态）：
      111→0, 110→1, 101→1, 100→0, 011→1, 010→1, 001→1, 000→0
    即十进制 110 = 二进制 01101110。

    用于 Step 1 验证横向分裂。详见 spec §15.2 阶段一 Step 1。
    """

    # Rule 110 查找表：index = 4*left + 2*center + right → 下一状态
    RULE_TABLE = [0, 1, 1, 1, 0, 1, 1, 0]

    def __init__(self, width: int = 16, boundary: str = "wrap"):
        """
        Args:
            width: 细胞数量（一行的宽度）
            boundary: 边界条件，"wrap"=周期边界，"zero"=零边界
        """
        self.width = width
        self.boundary = boundary
        self._state = self._initial_state()
        self._step = 0

    def _initial_state(self) -> torch.Tensor:
        """初始状态：中间位置为 1，其余为 0（经典单点初始条件）。"""
        state = torch.zeros(self.width)
        state[self.width // 2] = 1.0
        return state

    def reset(self, initial_state: torch.Tensor | None = None) -> None:
        """重置到初始状态。

        Args:
            initial_state: 自定义初始状态，None 则用默认单点初始。
        """
        if initial_state is not None:
            assert initial_state.shape == (self.width,)
            self._state = initial_state.clone().float()
        else:
            self._state = self._initial_state()
        self._step = 0

    def _apply_rule(self, state: torch.Tensor) -> torch.Tensor:
        """对一行应用 Rule 110，返回下一行。"""
        next_state = torch.zeros_like(state)
        n = len(state)
        for i in range(n):
            if self.boundary == "wrap":
                left = int(state[(i - 1) % n].item())
                center = int(state[i].item())
                right = int(state[(i + 1) % n].item())
            else:  # zero boundary
                left = int(state[i - 1].item()) if i > 0 else 0
                center = int(state[i].item())
                right = int(state[i + 1].item()) if i < n - 1 else 0
            index = 4 * left + 2 * center + right
            next_state[i] = float(self.RULE_TABLE[index])
        return next_state

    def get_frame(self, t: int | None = None) -> torch.Tensor:
        """返回当前帧（一行细胞状态）。

        如果指定 t，从初始状态演化到第 t 步。
        如果不指定 t，返回内部当前状态。
        """
        if t is not None:
            state = self._initial_state()
            for _ in range(t):
                state = self._apply_rule(state)
            return state
        return self._state.clone()

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """前进一步，返回 (当前帧, 下一帧)。

        用于训练：当前帧作为输入，下一帧作为预测目标。
        """
        current = self._state.clone()
        self._state = self._apply_rule(self._state)
        self._step += 1
        return current, self._state.clone()

    def generate_sequence(self, steps: int) -> torch.Tensor:
        """生成连续多步的状态序列。

        Args:
            steps: 演化步数

        Returns:
            形状 (steps+1, width) 的张量，包含初始状态和 steps 步演化
        """
        self.reset()
        sequence = [self._state.clone()]
        for _ in range(steps):
            self._state = self._apply_rule(self._state)
            sequence.append(self._state.clone())
        return torch.stack(sequence)

    def get_view(self, position: int, view_width: int) -> torch.Tensor:
        """获取指定位置节点的局部视野（详见 spec §14.6.1）。

        Args:
            position: 节点位置索引
            view_width: 视野宽度 W

        Returns:
            形状 (view_width,) 的局部观察帧
        """
        start = position * view_width
        end = start + view_width
        if self.boundary == "wrap":
            indices = [i % self.width for i in range(start, end)]
            return self._state[indices]
        else:
            # 超出范围的部分填零
            view = torch.zeros(view_width)
            for j, i in enumerate(range(start, end)):
                if 0 <= i < self.width:
                    view[j] = self._state[i]
            return view
