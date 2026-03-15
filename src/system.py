# src/system.py — 完整替换
"""系统运行循环 + 结构决策 — spec §10, §5"""
from __future__ import annotations

import torch

from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, mutate_numeric
from src.receptor import Receptor, ObservationFrame
from src.evaluation import compute_fm, compute_si, compute_ap
from src.link import Link, LinkGenome


class System:
    """SEIA 系统 — 管理 Cell 集合的运行循环

    单步五阶段: 感受→推理→学习→元学习→结构决策 — spec §10.1
    推理支持 Jacobi（同步）和 Autonomous（异步）双模式 — spec §10.1.1
    """

    def __init__(self, obs_dim: int, config: SystemConfig | None = None,
                 seed_genome=None):
        import copy
        self.config = config or SystemConfig()
        self.obs_dim = obs_dim
        self.step_count = 0

        # 解析 device
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        # 解析 min_receptor_length — spec §5.1
        if self.config.min_receptor_length == 0:
            self.min_receptor_length = max(obs_dim // 16, 4)
        else:
            self.min_receptor_length = self.config.min_receptor_length

        # 种子 Cell — spec §5.2
        genome = copy.deepcopy(seed_genome or SEED_GENOME)
        receptor = Receptor(offset=0, length=obs_dim, stride=1)
        seed = Cell(genome=genome, receptor=receptor, device=self.device)
        self.cells: list[Cell] = [seed]
        self.link_endpoints: list[tuple[Link, Cell, Cell]] = []

    def step(self, obs: ObservationFrame):
        """单步五阶段 — spec §10.1"""
        # obs device 统一（local copy 避免修改传入对象）
        raw = obs.raw.to(self.device)
        obs = ObservationFrame(raw=raw, timestamp=obs.timestamp)

        # 记录推理前 mu（用于 mu_change_history）
        mu_before = {id(c): c.mu.clone() for c in self.cells}

        # Phase 2: 推理（含 Phase 1 感受）— spec §10.1.1
        if self.config.inference_mode == "jacobi":
            self._infer_jacobi(obs)
        else:
            self._infer_autonomous(obs)

        # 记录 mu 变化量 — spec §6.2 SI 稳定性计算
        for cell in self.cells:
            change = (cell.mu - mu_before[id(cell)]).norm().item()
            cell.mu_change_history.append(change)

        # Phase 3: 学习 — 所有 ACTIVE Cell + Link
        for cell in self.cells:
            if cell.state == CellState.ACTIVE:
                cell.learn()
            cell.record_error()
        for link, cell_a, cell_b in self.link_endpoints:
            link.learn(cell_a.mu, cell_b.mu, lr=cell_a.genome.lr)

        # Phase 3.5: 稳态可塑性 — 调节 gain 避免 tanh 饱和
        for cell in self.cells:
            if cell.state == CellState.ACTIVE:
                cell.update_homeostasis()

        # Phase 4: 元学习（预留）

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1

    def _infer_jacobi(self, obs: ObservationFrame):
        """Jacobi 模式推理 — spec §10.1.1 模式 A

        μ_old 快照保证顺序无关。
        """
        # Phase 1: 叶子 Cell 感受
        for cell in self.cells:
            if cell.receptor is not None:
                cell._observation = cell.receptor.extract(obs)

        for t in range(self.config.max_inference_steps):
            # 快照所有 Cell 的最高层 μ
            mu_old = {id(cell): cell.mu.clone() for cell in self.cells}

            # Phase A: 协调者更新 observation + 所有 Cell 计算 ε
            # parent/children 关系由 COORDINATE 操作设置（spec §5.5，尚未实现）
            # EXPAND 产生的是 peer 关系（通过 link_endpoints 维护）
            for cell in self.cells:
                if cell.children:
                    cell._observation = torch.cat([
                        mu_old[id(c)][:c.genome.pi_bandwidth]
                        for c in cell.children
                    ])
                cell.compute_all_epsilons()

            # Phase B: 更新所有 μ
            for cell in self.cells:
                top_down = None
                if cell.parent is not None:
                    parent = cell.parent
                    bw = cell.genome.pi_bandwidth
                    offset = parent.child_offset(cell)
                    top_down = torch.zeros(cell.genome.width, device=self.device)
                    top_down[:bw] = parent.epsilon[offset:offset + bw]
                # 恢复为快照值再更新（Jacobi 语义）
                cell.mu = mu_old[id(cell)]
                cell.update_all_mus(top_down=top_down)

            # Phase C: Peer Link 交换
            for link, cell_a, cell_b in self.link_endpoints:
                bw = link.genome.bandwidth
                mu_a_new, mu_b_new = link.exchange(
                    mu_old[id(cell_a)], mu_old[id(cell_b)])
                cell_a.mu[:bw] = mu_a_new[:bw]
                cell_b.mu[:bw] = mu_b_new[:bw]

            # 收敛判定
            max_change = max(
                (cell.mu - mu_old[id(cell)]).norm().item()
                for cell in self.cells
            )
            if max_change < self.config.convergence_threshold:
                break

    def _infer_autonomous(self, obs: ObservationFrame):
        """Autonomous 模式推理 — spec §10.1.1 模式 B

        每个 Cell 独立运行完整推理循环，无全局同步。
        """
        for cell in self.cells:
            if cell.receptor is not None:
                cell.infer(obs, steps=cell.genome.inference_steps)
            elif cell.children:
                child_obs = torch.cat([
                    c.public_mu() for c in cell.children
                ])
                cell.infer(observation=child_obs,
                           steps=cell.genome.inference_steps)

        # 推理后一次 peer 交换
        for link, cell_a, cell_b in self.link_endpoints:
            bw = link.genome.bandwidth
            mu_a_new, mu_b_new = link.exchange(cell_a.mu, cell_b.mu)
            cell_a.mu[:bw] = mu_a_new[:bw]
            cell_b.mu[:bw] = mu_b_new[:bw]

    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5, §6.4"""
        # === 淘汰（始终执行，不受 max_cells 限制）===
        self._recycle_decisions()

        # === 冻结 ===
        self._freeze_decisions()

        # === EXPAND（受 max_cells 限制）===
        if len(self.cells) >= self.config.max_cells:
            return

        new_cells = []
        for cell in self.cells:
            # FROZEN Cell 也可 EXPAND（环境变化时误差方差升高）
            # 分裂出的子代是 ACTIVE 的，母体保持原状态
            if self._check_expand_adaptive(cell):
                if cell.receptor is not None and cell.receptor.length > 1:
                    child = self._expand(cell)
                    if child:
                        new_cells.append(child)

        self.cells.extend(new_cells)

    def _freeze_decisions(self):
        """自动冻结 — FM>=0 + 误差平台期 → 冻结"""
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            if not cell._warmup_done:
                continue
            if len(cell.error_history) < 20:
                continue

            recent = list(cell.error_history)[-20:]
            variance = torch.tensor(recent).var().item()
            error_mean = sum(recent) / len(recent)

            # 平台期检测：方差 < 误差均值 × freeze_error_ratio（迁移自 freeze_ratio）
            threshold = error_mean * cell.genome.developmental.freeze_error_ratio
            if threshold > 0 and variance < threshold:
                cell._plateau_steps += 1
            else:
                cell._plateau_steps = 0

            if cell._plateau_steps < cell.genome.developmental.freeze_patience:
                continue

            # FM 检查
            param_count = sum(
                p.numel() for layer in cell.pc_layers
                for p in (layer.W.parameters() if hasattr(layer.W, 'parameters') else [])
            )
            fm = compute_fm(cell.error_history, param_count, cell.genome.inference_steps)
            if fm > 0:  # 严格正 FM：确认 Cell 确实在学习而非停滞
                cell.freeze()
                print(f"  [step={self.step_count}] FREEZE (FM={fm:.6f}, plateau={cell._plateau_steps})")

    def _recycle_decisions(self):
        """三维评价淘汰 — spec §6.4"""
        if len(self.cells) <= 1:
            return  # 保留至少 1 个 cell

        to_remove = []
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            # 计算 FM
            param_count = sum(
                p.numel() for layer in cell.pc_layers
                for p in (layer.W.parameters() if hasattr(layer.W, 'parameters') else [])
            )
            fm = compute_fm(cell.error_history, param_count, cell.genome.inference_steps)

            if fm > 0 or fm == 0.0:
                cell._negative_fm_steps = 0
                continue

            # FM < 0
            cell._negative_fm_steps += 1

            # SI/AP 保护检查
            si = compute_si(cell, self.cells)
            ap = compute_ap(cell.error_history)

            if si > self.config.si_threshold:
                continue  # KEEP_REDUNDANCY
            if ap > self.config.ap_threshold:
                continue  # KEEP_POTENTIAL
            if cell._negative_fm_steps >= self.config.recycle_patience:
                to_remove.append(cell)

        for cell in to_remove:
            self._recycle(cell)

    def _recycle(self, cell: Cell):
        """回收 Cell — spec §6.4"""
        # 1. 解除 link
        self.link_endpoints = [
            (link, a, b) for link, a, b in self.link_endpoints
            if a is not cell and b is not cell
        ]
        # 2. 子 Cell 变为 orphan
        for child in cell.children:
            child.parent = None
        # 3. 冻结 genome 归档（预留，需要 OperatorLibrary 集成）
        # 4. 移除
        self.cells.remove(cell)

    def _check_expand_adaptive(self, cell: Cell) -> bool:
        """自适应 EXPAND 阈值检查 — spec §5.1

        Warmup 期收集方差样本，建立基线后用 Z·σ 判定。
        """
        if len(cell.error_history) < 20:
            return False

        recent = list(cell.error_history)[-20:]
        variance = torch.tensor(recent).var().item()

        if not cell._warmup_done:
            cell._warmup_variances.append(variance)
            n = len(cell._warmup_variances)
            if n >= self.config.expand_warmup_min:
                cv_window = min(n, 10)  # 最多取 10 个样本
                recent_vars = cell._warmup_variances[-cv_window:]
                mean_v = sum(recent_vars) / len(recent_vars)
                if mean_v < 1e-6:
                    # Fallback: 数据极简单
                    cell._warmup_done = True
                else:
                    std_v = (sum((v - mean_v) ** 2
                                for v in recent_vars) / len(recent_vars)) ** 0.5
                    cv = std_v / mean_v if mean_v > 0 else float('inf')
                    if cv < 0.2:
                        cell._warmup_done = True
                if cell._warmup_done:
                    all_vars = cell._warmup_variances
                    cell._baseline_mean = sum(all_vars) / len(all_vars)
                    cell._baseline_std = (sum(
                        (v - cell._baseline_mean) ** 2
                        for v in all_vars) / len(all_vars)) ** 0.5
            return False

        # Warmup 完成 — 检查阈值
        threshold = (cell._baseline_mean +
                     self.config.expand_z_threshold * cell._baseline_std)
        return variance > threshold

    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6"""
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        if cell.receptor.length < 2 * self.min_receptor_length:
            return None  # 分裂后子代 receptor 太小
        mother_receptor, child_receptor = cell.receptor.split()
        cell.receptor = mother_receptor
        cell.pc_layers = cell._rebuild_pc_layers()

        child_genome = mutate_numeric(cell.genome)
        child = Cell(genome=child_genome, receptor=child_receptor, device=self.device)

        # 建立 peer Link
        bw = min(cell.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw), device=self.device)
        cell.peers.append(link)
        child.peers.append(link)
        self.link_endpoints.append((link, cell, child))

        return child

    def predict(self) -> torch.Tensor:
        """获取 root Cell 的当前预测重建"""
        root = self.cells[0]
        return root.predict()
