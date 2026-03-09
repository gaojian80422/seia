"""
数据生成器。

Step 0: ShiftSequenceGenerator — 循环右移 one-hot 序列
Step 1: Rule110Generator — Rule 110 细胞自动机
Step 2: GameOfLifeGenerator — Conway's Game of Life
Step 3: HeatDiffusionGenerator — 2D 热传导方程
Step 4: ReactionDiffusionGenerator — Gray-Scott 反应扩散方程

详见 testing rules: Phase 1/2 成功标准。
支持观察帧语义区域（详见 spec §14）。
"""
import math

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


class GameOfLifeGenerator:
    """Conway's Game of Life (B3/S23) 数据生成器。

    2D 细胞自动机，用于 Step 2 验证冻结 + 挑战循环。
    规则：
      - 活细胞有 2 或 3 个活邻居 → 存活
      - 死细胞有恰好 3 个活邻居 → 新生
      - 其他 → 死亡

    详见 spec §15.2 阶段一 Step 2。
    """

    # 预定义规则变体（spec §15.2 Step 2.1）
    RULES = {
        "B3/S23": {"birth": {3}, "survive": {2, 3}},         # Conway's Game of Life
        "B36/S23": {"birth": {3, 6}, "survive": {2, 3}},     # HighLife
        "B3/S12": {"birth": {3}, "survive": {1, 2}},         # Flock
        "B368/S245": {"birth": {3, 6, 8}, "survive": {2, 4, 5}},  # Morley
    }

    def __init__(
        self,
        height: int = 16,
        width: int = 16,
        boundary: str = "wrap",
        rule: str = "B3/S23",
    ):
        """
        Args:
            height: 网格高度
            width: 网格宽度
            boundary: 边界条件，"wrap"=环面边界，"zero"=零边界
            rule: 细胞自动机规则，如 "B3/S23"（GoL）、"B36/S23"（HighLife）
        """
        self.height = height
        self.width = width
        self.boundary = boundary
        self.rule = rule
        rule_def = self.RULES.get(rule)
        if rule_def:
            self.birth_counts = rule_def["birth"]
            self.survive_counts = rule_def["survive"]
        else:
            raise ValueError(f"未知规则: {rule}，可用: {list(self.RULES.keys())}")
        self._state = self._random_initial_state()
        self._step = 0

    def _random_initial_state(self, density: float = 0.3) -> torch.Tensor:
        """随机初始状态，约 density 比例的细胞存活。"""
        return (torch.rand(self.height, self.width) < density).float()

    def reset(
        self,
        initial_state: torch.Tensor | None = None,
        seed: int | None = None,
        density: float = 0.3,
    ) -> None:
        """重置到指定或随机初始状态。

        Args:
            initial_state: 自定义初始状态 (height, width)
            seed: 随机种子
            density: 随机初始存活密度
        """
        if initial_state is not None:
            assert initial_state.shape == (self.height, self.width)
            self._state = initial_state.clone().float()
        else:
            if seed is not None:
                torch.manual_seed(seed)
            self._state = self._random_initial_state(density)
        self._step = 0

    def _count_neighbors(self, state: torch.Tensor) -> torch.Tensor:
        """计算每个细胞的活邻居数（8 邻域）。"""
        h, w = state.shape
        counts = torch.zeros_like(state)
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                if self.boundary == "wrap":
                    shifted = state.roll(shifts=(-dr, -dc), dims=(0, 1))
                else:
                    shifted = torch.zeros_like(state)
                    # 源区域
                    sr = max(0, dr)
                    er = min(h, h + dr)
                    sc = max(0, dc)
                    ec = min(w, w + dc)
                    # 目标区域
                    tr = max(0, -dr)
                    tc = max(0, -dc)
                    shifted[tr:tr + (er - sr), tc:tc + (ec - sc)] = state[sr:er, sc:ec]
                counts += shifted
        return counts

    def set_rule(self, rule: str) -> None:
        """切换规则（模拟环境漂移，详见 spec §15.2 Step 2.1）。"""
        rule_def = self.RULES.get(rule)
        if rule_def is None:
            raise ValueError(f"未知规则: {rule}")
        self.rule = rule
        self.birth_counts = rule_def["birth"]
        self.survive_counts = rule_def["survive"]

    def _apply_rule(self, state: torch.Tensor) -> torch.Tensor:
        """应用当前规则，返回下一帧。"""
        neighbors = self._count_neighbors(state)
        # Birth: 死细胞 + 指定数量邻居
        birth_mask = state == 0
        for n in self.birth_counts:
            birth_mask = birth_mask & (neighbors == n) if n == min(self.birth_counts) else birth_mask
        # 重写为清晰逻辑
        birth = torch.zeros_like(state, dtype=torch.bool)
        for n in self.birth_counts:
            birth = birth | ((state == 0) & (neighbors == n))
        survive = torch.zeros_like(state, dtype=torch.bool)
        for n in self.survive_counts:
            survive = survive | ((state == 1) & (neighbors == n))
        return (birth | survive).float()

    def get_frame(self) -> torch.Tensor:
        """返回当前帧（2D 网格），形状 (height, width)。"""
        return self._state.clone()

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """前进一步，返回 (当前帧, 下一帧)。"""
        current = self._state.clone()
        self._state = self._apply_rule(self._state)
        self._step += 1
        return current, self._state.clone()

    def get_view_2d(
        self,
        row: int,
        col: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """获取 2D 位置 (row, col) 节点的局部视野，展平返回。

        节点视野 = [row*patch_h : (row+1)*patch_h, col*patch_w : (col+1)*patch_w]
        展平为 1D 向量作为观察帧（详见 spec §14.6.1）。

        Args:
            row: 节点行索引
            col: 节点列索引
            patch_h: 视野高度
            patch_w: 视野宽度

        Returns:
            形状 (patch_h * patch_w,) 的观察帧
        """
        r_start = row * patch_h
        c_start = col * patch_w
        patch = self._state[r_start:r_start + patch_h, c_start:c_start + patch_w]
        return patch.reshape(-1)

    def generate_sequence(self, steps: int) -> torch.Tensor:
        """生成连续多步的状态序列。

        Args:
            steps: 演化步数

        Returns:
            形状 (steps+1, height, width) 的张量
        """
        sequence = [self._state.clone()]
        for _ in range(steps):
            self._state = self._apply_rule(self._state)
            sequence.append(self._state.clone())
        return torch.stack(sequence)


class HeatDiffusionGenerator:
    """2D 热传导方程有限差分求解器。

    PDE: ∂T/∂t = α ∇²T
    离散化: T_new = T + r * (T_up + T_down + T_left + T_right - 4*T)
    其中 r = alpha * dt / dx²

    用于 Step 3 验证跨域适应（从二进制到连续值）。
    详见 spec §15.2 阶段一 Step 3。
    """

    def __init__(
        self,
        height: int = 16,
        width: int = 16,
        alpha: float = 0.25,
        dt: float = 0.5,
        dx: float = 1.0,
        boundary: str = "dirichlet",
        boundary_value: float = 0.0,
    ):
        """
        Args:
            height: 网格高度
            width: 网格宽度
            alpha: 热扩散系数
            dt: 时间步长
            dx: 空间步长
            boundary: 边界条件 "dirichlet"（固定温度）/"neumann"（零通量）/"wrap"（周期）
            boundary_value: Dirichlet 边界固定温度值
        """
        self.height = height
        self.width = width
        self.alpha = alpha
        self.dt = dt
        self.dx = dx
        self.boundary = boundary
        self.boundary_value = boundary_value
        self._validate_cfl()
        self._state = torch.rand(height, width)
        self._step = 0

    def _validate_cfl(self) -> None:
        """CFL 稳定性检查：r = alpha * dt / dx² <= 0.25。"""
        r = self.alpha * self.dt / (self.dx ** 2)
        if r > 0.25:
            raise ValueError(
                f"CFL 条件不满足: r = {r:.4f} > 0.25。"
                f"请减小 alpha*dt/dx²（当前 alpha={self.alpha}, dt={self.dt}, dx={self.dx}）"
            )

    @property
    def r(self) -> float:
        """扩散数 r = alpha * dt / dx²。"""
        return self.alpha * self.dt / (self.dx ** 2)

    def reset(
        self,
        initial_state: torch.Tensor | None = None,
        seed: int | None = None,
        initial_condition: str = "random",
    ) -> None:
        """重置到指定或生成的初始状态。

        Args:
            initial_state: 自定义初始状态 (height, width)，优先于 initial_condition
            seed: 随机种子
            initial_condition: "random"/"gaussian"/"multi_source"/"step"
        """
        if initial_state is not None:
            assert initial_state.shape == (self.height, self.width)
            self._state = initial_state.clone().float()
        else:
            if seed is not None:
                torch.manual_seed(seed)
            self._state = self._generate_initial(initial_condition)
        self._step = 0

    def _generate_initial(self, condition: str) -> torch.Tensor:
        """生成初始温度场。"""
        h, w = self.height, self.width
        if condition == "random":
            return torch.rand(h, w)
        elif condition == "gaussian":
            # 中心高斯热源
            y = torch.arange(h, dtype=torch.float32)
            x = torch.arange(w, dtype=torch.float32)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            cy, cx = h / 2.0, w / 2.0
            sigma = min(h, w) / 4.0
            field = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
            return field
        elif condition == "multi_source":
            # 多个随机高斯热源
            n_sources = torch.randint(2, 5, (1,)).item()
            field = torch.zeros(h, w)
            y = torch.arange(h, dtype=torch.float32)
            x = torch.arange(w, dtype=torch.float32)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            for _ in range(n_sources):
                cy = torch.rand(1).item() * h
                cx = torch.rand(1).item() * w
                sigma = min(h, w) / 6.0 + torch.rand(1).item() * min(h, w) / 6.0
                amp = 0.5 + torch.rand(1).item() * 0.5
                field += amp * torch.exp(
                    -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)
                )
            return field.clamp(0.0, 1.0)
        elif condition == "step":
            # 阶跃函数：左半 T=1 右半 T=0
            field = torch.zeros(h, w)
            field[:, : w // 2] = 1.0
            return field
        else:
            raise ValueError(f"未知初始条件: {condition}")

    def _apply_boundary(self, state: torch.Tensor) -> torch.Tensor:
        """应用边界条件，返回含边界的扩展状态用于差分计算。

        返回 (height+2, width+2) 的 padded 张量。
        """
        h, w = self.height, self.width
        padded = torch.zeros(h + 2, w + 2)
        padded[1:-1, 1:-1] = state

        if self.boundary == "dirichlet":
            # 固定温度边界
            padded[0, :] = self.boundary_value
            padded[-1, :] = self.boundary_value
            padded[:, 0] = self.boundary_value
            padded[:, -1] = self.boundary_value
        elif self.boundary == "neumann":
            # 零通量边界（镜像）
            padded[0, 1:-1] = state[0, :]
            padded[-1, 1:-1] = state[-1, :]
            padded[1:-1, 0] = state[:, 0]
            padded[1:-1, -1] = state[:, -1]
            # 角落
            padded[0, 0] = state[0, 0]
            padded[0, -1] = state[0, -1]
            padded[-1, 0] = state[-1, 0]
            padded[-1, -1] = state[-1, -1]
        elif self.boundary == "wrap":
            # 周期边界
            padded[0, 1:-1] = state[-1, :]
            padded[-1, 1:-1] = state[0, :]
            padded[1:-1, 0] = state[:, -1]
            padded[1:-1, -1] = state[:, 0]
            padded[0, 0] = state[-1, -1]
            padded[0, -1] = state[-1, 0]
            padded[-1, 0] = state[0, -1]
            padded[-1, -1] = state[0, 0]
        else:
            raise ValueError(f"未知边界条件: {self.boundary}")

        return padded

    def _diffuse_step(self, state: torch.Tensor) -> torch.Tensor:
        """一步有限差分扩散。"""
        padded = self._apply_boundary(state)
        center = padded[1:-1, 1:-1]
        up = padded[:-2, 1:-1]
        down = padded[2:, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]
        new_state = center + self.r * (up + down + left + right - 4 * center)
        return new_state.clamp(0.0, 1.0)

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """前进一步，返回 (当前帧, 下一帧)。"""
        current = self._state.clone()
        self._state = self._diffuse_step(self._state)
        self._step += 1
        return current, self._state.clone()

    def get_frame(self) -> torch.Tensor:
        """返回当前帧（2D 温度场），形状 (height, width)。"""
        return self._state.clone()

    def get_view_2d(
        self,
        row: int,
        col: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """获取 2D 位置 (row, col) 节点的局部视野，展平返回。

        与 GameOfLifeGenerator.get_view_2d 接口一致。

        Args:
            row: 节点行索引
            col: 节点列索引
            patch_h: 视野高度
            patch_w: 视野宽度

        Returns:
            形状 (patch_h * patch_w,) 的观察帧（连续值 [0,1]）
        """
        r_start = row * patch_h
        c_start = col * patch_w
        patch = self._state[r_start:r_start + patch_h, c_start:c_start + patch_w]
        return patch.reshape(-1)

    def generate_sequence(self, steps: int) -> torch.Tensor:
        """生成连续多步的温度场序列。

        Args:
            steps: 演化步数

        Returns:
            形状 (steps+1, height, width) 的张量
        """
        sequence = [self._state.clone()]
        for _ in range(steps):
            self._state = self._diffuse_step(self._state)
            sequence.append(self._state.clone())
        return torch.stack(sequence)

    def set_diffusion_params(
        self,
        alpha: float | None = None,
        boundary: str | None = None,
        boundary_value: float | None = None,
    ) -> None:
        """修改扩散参数（模拟环境漂移，对标 GoL 的 set_rule）。

        Args:
            alpha: 新的热扩散系数
            boundary: 新的边界条件
            boundary_value: 新的 Dirichlet 边界温度
        """
        if alpha is not None:
            self.alpha = alpha
        if boundary is not None:
            self.boundary = boundary
        if boundary_value is not None:
            self.boundary_value = boundary_value
        self._validate_cfl()


class ReactionDiffusionGenerator:
    """Gray-Scott 反应扩散方程求解器。

    PDE:
      ∂u/∂t = Du ∇²u - uv² + F(1-u)
      ∂v/∂t = Dv ∇²v + uv² - (F+k)v

    参数 (F, k) 决定斑图类型（点状、条纹、迷宫、自复制）。
    用于 Step 4 验证非线性学习 + 纵向分裂。
    详见 spec §15.2 阶段二 Step 4、phase2.md。
    """

    # 参数组合预设（产生不同斑图类型）
    PRESETS = {
        "spots": {"F": 0.04, "k": 0.06},        # 自复制斑点（持续动态）
        "maze": {"F": 0.035, "k": 0.065},        # 迷宫/条纹
        "waves": {"F": 0.025, "k": 0.05},         # 波纹
        "mitosis": {"F": 0.028, "k": 0.062},      # 细胞分裂
    }

    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        Du: float = 0.16,
        Dv: float = 0.08,
        F: float = 0.04,
        k: float = 0.06,
        dt: float = 1.0,
        dx: float = 1.0,
        substeps: int = 10,
    ):
        """
        Args:
            height: 网格高度
            width: 网格宽度
            Du: u 的扩散系数
            Dv: v 的扩散系数
            F: 供给率（feed rate）
            k: 衰减率（kill rate）
            dt: 时间步长（每个子步）
            dx: 空间步长
            substeps: 每次 step() 执行的 Euler 子步数
        """
        self.height = height
        self.width = width
        self.Du = Du
        self.Dv = Dv
        self.F = F
        self.k = k
        self.dt = dt
        self.dx = dx
        self.substeps = substeps
        self._validate_stability()

        # 初始条件：全场 u=1, v=0（均匀稳态）
        self._u = torch.ones(height, width)
        self._v = torch.zeros(height, width)
        self._step_count = 0

    def _validate_stability(self) -> None:
        """CFL 稳定性检查：max(Du, Dv) * dt / dx² < 0.25。"""
        D_max = max(self.Du, self.Dv)
        r = D_max * self.dt / (self.dx ** 2)
        if r >= 0.25:
            raise ValueError(
                f"CFL 条件不满足: r = {r:.4f} >= 0.25。"
                f"请减小 D*dt/dx²（当前 Du={self.Du}, Dv={self.Dv}, "
                f"dt={self.dt}, dx={self.dx}）"
            )

    def reset(
        self,
        seed: int | None = None,
        initial_condition: str = "center_seed",
    ) -> None:
        """重置到指定初始条件。

        Args:
            seed: 随机种子
            initial_condition: "center_seed" / "random_seeds" / "stripe"
        """
        if seed is not None:
            torch.manual_seed(seed)

        self._u = torch.ones(self.height, self.width)
        self._v = torch.zeros(self.height, self.width)

        if initial_condition == "center_seed":
            # 中心区域扰动
            ch, cw = self.height // 2, self.width // 2
            r = max(2, min(self.height, self.width) // 10)
            self._u[ch - r:ch + r, cw - r:cw + r] = 0.5
            self._v[ch - r:ch + r, cw - r:cw + r] = 0.25
            # 加少量噪声打破对称
            noise = torch.rand(2 * r, 2 * r) * 0.1
            self._u[ch - r:ch + r, cw - r:cw + r] += noise - 0.05
            self._v[ch - r:ch + r, cw - r:cw + r] += noise * 0.5

        elif initial_condition == "random_seeds":
            # 多个随机扰动点
            n_seeds = torch.randint(3, 8, (1,)).item()
            r = max(2, min(self.height, self.width) // 16)
            for _ in range(n_seeds):
                cy = torch.randint(r, self.height - r, (1,)).item()
                cx = torch.randint(r, self.width - r, (1,)).item()
                self._u[cy - r:cy + r, cx - r:cx + r] = 0.5
                self._v[cy - r:cy + r, cx - r:cx + r] = 0.25
                noise = torch.rand(2 * r, 2 * r) * 0.1
                self._u[cy - r:cy + r, cx - r:cx + r] += noise - 0.05

        elif initial_condition == "stripe":
            # 条纹初始条件
            stripe_w = max(2, self.width // 8)
            for i in range(0, self.width, stripe_w * 2):
                end = min(i + stripe_w, self.width)
                self._u[:, i:end] = 0.5
                self._v[:, i:end] = 0.25

        else:
            raise ValueError(f"未知初始条件: {initial_condition}")

        self._u = self._u.clamp(0.0, 1.0)
        self._v = self._v.clamp(0.0, 1.0)
        self._step_count = 0

    def _laplacian(self, field: torch.Tensor) -> torch.Tensor:
        """周期边界 2D 拉普拉斯算子 ∇²。"""
        up = field.roll(1, dims=0)
        down = field.roll(-1, dims=0)
        left = field.roll(1, dims=1)
        right = field.roll(-1, dims=1)
        return (up + down + left + right - 4 * field) / (self.dx ** 2)

    def _euler_step(self) -> None:
        """一步 Forward Euler 更新。"""
        lap_u = self._laplacian(self._u)
        lap_v = self._laplacian(self._v)
        uv2 = self._u * self._v ** 2

        du = self.Du * lap_u - uv2 + self.F * (1.0 - self._u)
        dv = self.Dv * lap_v + uv2 - (self.F + self.k) * self._v

        self._u = (self._u + self.dt * du).clamp(0.0, 1.0)
        self._v = (self._v + self.dt * dv).clamp(0.0, 1.0)

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """前进一步（执行 substeps 次 Euler 子步），返回 (当前 u, 下一 u)。

        预测目标是 u 场（活性物质浓度）。
        """
        current_u = self._u.clone()
        for _ in range(self.substeps):
            self._euler_step()
        self._step_count += 1
        return current_u, self._u.clone()

    def get_frame(self) -> torch.Tensor:
        """返回当前 u 场，形状 (height, width)。"""
        return self._u.clone()

    def get_v_frame(self) -> torch.Tensor:
        """返回当前 v 场，形状 (height, width)。"""
        return self._v.clone()

    def get_view_2d(
        self,
        row: int,
        col: int,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """获取 2D 位置 (row, col) 节点的局部视野，展平返回。

        与 HeatDiffusionGenerator.get_view_2d 接口一致。

        Args:
            row: 节点行索引
            col: 节点列索引
            patch_h: 视野高度
            patch_w: 视野宽度

        Returns:
            形状 (patch_h * patch_w,) 的观察帧（连续值 [0,1]）
        """
        r_start = row * patch_h
        c_start = col * patch_w
        patch = self._u[r_start:r_start + patch_h, c_start:c_start + patch_w]
        return patch.reshape(-1)

    def generate_sequence(self, steps: int) -> torch.Tensor:
        """生成连续多步的 u 场序列。

        Args:
            steps: 演化步数

        Returns:
            形状 (steps+1, height, width) 的张量
        """
        sequence = [self._u.clone()]
        for _ in range(steps):
            for _ in range(self.substeps):
                self._euler_step()
            sequence.append(self._u.clone())
            self._step_count += 1
        return torch.stack(sequence)

    def set_parameters(
        self,
        F: float | None = None,
        k: float | None = None,
        Du: float | None = None,
        Dv: float | None = None,
    ) -> None:
        """修改反应扩散参数（模拟环境漂移）。

        改变 F/k 可导致斑图类型变化（如斑点→迷宫），
        有效触发冻结节点的挑战。

        Args:
            F: 新的供给率
            k: 新的衰减率
            Du: 新的 u 扩散系数
            Dv: 新的 v 扩散系数
        """
        if F is not None:
            self.F = F
        if k is not None:
            self.k = k
        if Du is not None:
            self.Du = Du
        if Dv is not None:
            self.Dv = Dv
        self._validate_stability()
