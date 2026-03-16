# src/system.py — 完整替换
"""系统运行循环 + 结构决策 — spec §10, §5"""
from __future__ import annotations

import random

import torch

from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, mutate_numeric, mutate_structure
from src.receptor import Receptor, ObservationFrame, allocate_receptors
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
        raw = obs.raw.to(self.device)
        obs = ObservationFrame(raw=raw, timestamp=obs.timestamp)

        # 分离 ACTIVE/非FROZEN 和 FROZEN cell
        active_cells = [c for c in self.cells if c.state != CellState.FROZEN]
        frozen_cells = [c for c in self.cells if c.state == CellState.FROZEN]

        # Phase 1+2(FROZEN): 休眠处理 — 感受 + dormant_step
        for cell in frozen_cells:
            if cell.receptor is not None:
                cell._observation = cell.receptor.extract(obs)
            elif cell.children:
                # 冻结的 parent cell 从 children 的 μ 获取 observation
                cell._observation = torch.cat([
                    c.mu[:c.genome.pi_bandwidth] for c in cell.children
                ])
            cell.dormant_step()
            cell.record_error()

        # 记录推理前 mu（仅 ACTIVE 系 cell）
        mu_before = {id(c): c.mu.clone() for c in active_cells}

        # Phase 1+2(ACTIVE): 推理 — spec §10.1.1
        if self.config.inference_mode == "jacobi":
            self._infer_jacobi(obs, active_cells)
        else:
            self._infer_autonomous(obs, active_cells)

        # 记录 mu 变化量（仅 ACTIVE 系 cell）
        for cell in active_cells:
            change = (cell.mu - mu_before[id(cell)]).norm().item()
            cell.mu_change_history.append(change)

        # Phase 2.5: 侧向抑制 — 唤醒的 FROZEN cell 也参与 — spec §10.1.2
        awake_frozen = self._get_awake_frozen(frozen_cells)
        participants = active_cells + awake_frozen
        processed = set()
        for cell in participants:
            if id(cell) in processed:
                continue
            group = self._find_competition_group_among(cell, participants)
            if len(group) > 1:
                self._apply_lateral_inhibition(group)
            for c in group:
                processed.add(id(c))

        # Phase 3: 学习 — 仅 ACTIVE Cell + Link
        for cell in active_cells:
            cell.learn()
            cell.record_error()
        for link, cell_a, cell_b in self.link_endpoints:
            link.learn(cell_a.mu, cell_b.mu, lr=cell_a.genome.lr)

        # Phase 3.5: 稳态可塑性
        for cell in active_cells:
            cell.update_homeostasis()

        # Phase 4: 元学习（预留）

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1

    def _infer_jacobi(self, obs: ObservationFrame,
                      cells: list[Cell] | None = None):
        """Jacobi 模式推理 — spec §10.1.1 模式 A

        μ_old 快照保证顺序无关。仅对指定 cells（默认所有）执行。
        """
        if cells is None:
            cells = self.cells
        cell_ids = {id(c) for c in cells}

        # Phase 1: 叶子 Cell 感受
        for cell in cells:
            if cell.receptor is not None:
                cell._observation = cell.receptor.extract(obs)

        for t in range(self.config.max_inference_steps):
            mu_old = {id(cell): cell.mu.clone() for cell in cells}

            # Phase A: parent 更新 observation + 计算 ε
            for cell in cells:
                if cell.children:
                    # parent 观察所有 children 的 μ（含 frozen）
                    child_mus = []
                    for c in cell.children:
                        mu = mu_old[id(c)] if id(c) in cell_ids else c.mu
                        child_mus.append(mu[:c.genome.pi_bandwidth])
                    if child_mus:
                        cell._observation = torch.cat(child_mus)
                cell.compute_all_epsilons()

            # Phase B: 更新所有 μ
            for cell in cells:
                top_down = None
                if cell.parent is not None and id(cell.parent) in cell_ids:
                    parent = cell.parent
                    bw = cell.genome.pi_bandwidth
                    offset = parent.child_offset(cell)
                    top_down = torch.zeros(cell.genome.width, device=self.device)
                    top_down[:bw] = parent.epsilon[offset:offset + bw]
                cell.mu = mu_old[id(cell)]
                cell.update_all_mus(top_down=top_down)

            # Phase C: Peer Link 交换（仅双端都在 cells 中的 link）
            for link, cell_a, cell_b in self.link_endpoints:
                if id(cell_a) not in cell_ids or id(cell_b) not in cell_ids:
                    continue
                bw = link.genome.bandwidth
                mu_a_new, mu_b_new = link.exchange(
                    mu_old[id(cell_a)], mu_old[id(cell_b)])
                cell_a.mu[:bw] = mu_a_new[:bw]
                cell_b.mu[:bw] = mu_b_new[:bw]

            # 收敛判定
            max_change = max(
                (cell.mu - mu_old[id(cell)]).norm().item()
                for cell in cells
            ) if cells else 0.0
            if max_change < self.config.convergence_threshold:
                break

    def _infer_autonomous(self, obs: ObservationFrame,
                          cells: list[Cell] | None = None):
        """Autonomous 模式推理 — spec §10.1.1 模式 B"""
        if cells is None:
            cells = self.cells
        cell_ids = {id(c) for c in cells}

        for cell in cells:
            if cell.receptor is not None:
                cell.infer(obs, steps=cell.genome.inference_steps)
            elif cell.children:
                active_children = [c for c in cell.children if id(c) in cell_ids]
                if active_children:
                    child_obs = torch.cat([
                        c.public_mu() for c in active_children
                    ])
                    cell.infer(observation=child_obs,
                               steps=cell.genome.inference_steps)

        # 推理后一次 peer 交换（仅双端都在 cells 中）
        for link, cell_a, cell_b in self.link_endpoints:
            if id(cell_a) not in cell_ids or id(cell_b) not in cell_ids:
                continue
            bw = link.genome.bandwidth
            mu_a_new, mu_b_new = link.exchange(cell_a.mu, cell_b.mu)
            cell_a.mu[:bw] = mu_a_new[:bw]
            cell_b.mu[:bw] = mu_b_new[:bw]

    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5, §6.4"""
        # === 淘汰（始终执行，不受 max_cells 限制）===
        self._recycle_decisions()

        # === 冻结（返回停滞 Cell 列表，由 EXPAND 处理）===
        stagnant_cells = self._freeze_decisions()

        # === EXPAND（受 max_cells 限制）===
        if len(self.cells) >= self.config.max_cells:
            # 停滞 Cell 无法扩张时降级冻结
            for cell in stagnant_cells:
                cell.freeze()
                # 冻结时断开所有 peer link — 休眠 cell 不需要 link
                self.link_endpoints = [
                    (link, a, b) for link, a, b in self.link_endpoints
                    if a is not cell and b is not cell
                ]
                cell.peers.clear()
                print(f"  [step={self.step_count}] FREEZE (stagnant, max_cells)")
            return

        # 分化压力：停滞 Cell 优先扩张 — spec §5.1
        for cell in stagnant_cells:
            if len(self.cells) >= self.config.max_cells:
                cell.freeze()
                # 冻结时断开所有 peer link — 休眠 cell 不需要 link
                self.link_endpoints = [
                    (link, a, b) for link, a, b in self.link_endpoints
                    if a is not cell and b is not cell
                ]
                cell.peers.clear()
                print(f"  [step={self.step_count}] FREEZE (stagnant, max_cells)")
                continue
            can_expand = (cell.receptor is not None
                          and cell.receptor.length > 1
                          and cell.receptor.length >= 2 * self.min_receptor_length)
            if can_expand:
                self._expand(cell)
                cell._plateau_steps = 0
                print(f"  [step={self.step_count}] EXPAND-STAGNATION "
                      f"(cells={len(self.cells)})")
            else:
                # 无法 EXPAND → 尝试 DEEPEN（纵向加深）— spec §5.7
                if (self._get_depth(cell) < self.config.max_depth
                        and len(self.cells) < self.config.max_cells):
                    self._deepen(cell)
                else:
                    cell.freeze()
                    self.link_endpoints = [
                        (link, a, b) for link, a, b in self.link_endpoints
                        if a is not cell and b is not cell
                    ]
                    cell.peers.clear()
                    print(f"  [step={self.step_count}] FREEZE (stagnant, can't expand/deepen)")

        # 快照当前 cells 列表，避免迭代时 _expand 内部 append 导致重复处理
        cells_snapshot = list(self.cells)
        for cell in cells_snapshot:
            if len(self.cells) >= self.config.max_cells:
                break
            # FROZEN Cell 也可 EXPAND（环境变化时误差方差升高）
            # 分裂出的子代是 ACTIVE 的，母体保持原状态
            if self._check_expand_adaptive(cell):
                if cell.receptor is not None and cell.receptor.length > 1:
                    # _expand 内部已直接 append 子代到 self.cells
                    self._expand(cell)

    def _freeze_decisions(self) -> list[Cell]:
        """自动冻结 — FM 足够高 + 误差平台期 → 冻结；FM 过低 → 返回停滞列表

        Returns:
            停滞 Cell 列表（平台期但 FM 不足以冻结，应由 EXPAND 处理）
        """
        stagnant: list[Cell] = []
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

            # 平台期检测：方差 < 误差均值 × freeze_error_ratio
            threshold = error_mean * cell.genome.developmental.freeze_error_ratio
            if threshold > 0 and variance < threshold:
                cell._plateau_steps += 1
            else:
                cell._plateau_steps = 0

            if cell._plateau_steps < cell.genome.developmental.freeze_patience:
                continue

            # FM 检查（冻结阶段不含复杂度惩罚，仅判断误差趋势）
            param_count = sum(
                p.numel() for layer in cell.pc_layers
                for p in (layer.W.parameters() if hasattr(layer.W, 'parameters') else [])
            )
            fm = compute_fm(cell.error_history, param_count, cell.genome.inference_steps,
                            complexity_alpha=0.0)
            if fm >= cell.genome.developmental.freeze_fm_min:
                # FM 足够高：Cell 确实学到了东西 → 冻结
                cell.freeze()
                # 冻结时断开所有 peer link — 休眠 cell 不需要 link
                self.link_endpoints = [
                    (link, a, b) for link, a, b in self.link_endpoints
                    if a is not cell and b is not cell
                ]
                cell.peers.clear()
                print(f"  [step={self.step_count}] FREEZE (FM={fm:.6f}, plateau={cell._plateau_steps})")
            elif fm >= 0:
                # FM 不足但非负 → 区分"已收敛"和"停滞"
                # 已收敛：误差已显著下降（≥20%），只是不再变化 → 冻结
                # 停滞：误差几乎没降，学不动 → 分化压力 → EXPAND — spec §5.1
                initial = cell._initial_error_mean
                if initial is not None and initial > 1e-6:
                    relative_reduction = 1.0 - error_mean / initial
                else:
                    relative_reduction = 0.0
                if relative_reduction >= 0.2:
                    # 误差已降 ≥20%：真正收敛 → 冻结
                    cell.freeze()
                    # 冻结时断开所有 peer link — 休眠 cell 不需要 link
                    self.link_endpoints = [
                        (link, a, b) for link, a, b in self.link_endpoints
                        if a is not cell and b is not cell
                    ]
                    cell.peers.clear()
                    print(f"  [step={self.step_count}] FREEZE (converged, FM={fm:.6f}, "
                          f"reduction={relative_reduction:.1%})")
                else:
                    # 误差几乎没降：停滞 → 交给 EXPAND
                    stagnant.append(cell)
            # fm < 0: 误差在恶化，不冻结也不标记停滞，让回收机制处理
        return stagnant

    def _recycle_decisions(self):
        """三阶段回收 — spec §6.4
        ACTIVE/FROZEN → MARKED → BUFFERED → RECYCLED
        """
        if len(self.cells) <= 1:
            return  # 保留至少 1 个 cell

        cells_to_remove = []
        for cell in list(self.cells):  # 遍历副本，避免在迭代中修改列表
            dev = cell.genome.developmental

            def _cell_fm(c=cell) -> float:
                """计算 Cell 的 FM（含复杂度惩罚）"""
                pc = sum(
                    p.numel() for layer in c.pc_layers
                    for p in (layer.W.parameters()
                              if hasattr(layer.W, 'parameters') else [])
                )
                return compute_fm(c.error_history, pc, c.genome.inference_steps,
                                  complexity_alpha=dev.complexity_alpha)

            # ── BUFFERED → RECYCLED ──────────────────────────────────────────
            # 缓冲期结束，加入待删列表
            if cell.state == CellState.BUFFERED:
                cells_to_remove.append(cell)
                continue

            # ── MARKED → ACTIVE（恢复）或 → BUFFERED（确认淘汰）────────────
            if cell.state == CellState.MARKED:
                fm = _cell_fm()
                if fm > dev.recycle_fm_threshold:
                    # FM 恢复正值，取消标记
                    cell.state = CellState.ACTIVE
                    cell._negative_fm_steps = 0
                elif cell._negative_fm_steps >= (self.config.recycle_patience
                                                  + dev.recycle_buffer_steps):
                    # 超过缓冲等待期，进入 BUFFERED
                    cell.state = CellState.BUFFERED
                else:
                    # 仍在等待中，步数递增
                    cell._negative_fm_steps += 1
                continue

            # ── FROZEN：容量压力时处理，此处跳过 ────────────────────────
            if cell.state == CellState.FROZEN:
                continue

            # ── ACTIVE → MARKED（FM 持续为负）───────────────────────────────
            if cell.state == CellState.ACTIVE:
                fm = _cell_fm()
                if fm < dev.recycle_fm_threshold:
                    cell._negative_fm_steps += 1
                    if cell._negative_fm_steps >= self.config.recycle_patience:
                        # SI/AP 保护：覆盖度高或仍有适应潜力则保留
                        si = compute_si(cell, self.cells)
                        ap = compute_ap(cell.error_history)
                        if (si <= self.config.si_threshold
                                and ap <= self.config.ap_threshold):
                            cell.state = CellState.MARKED
                            cell._negative_fm_steps = 0  # 重新开始计数
                else:
                    # FM 非负，重置负步数计数
                    cell._negative_fm_steps = 0

        # 竞争排名加速淘汰 — 竞争区内排名最末且 FM<0 的 Cell 额外累积负步数
        processed_groups: set[int] = set()
        for cell in list(self.cells):
            if id(cell) in processed_groups:
                continue
            group = self._find_competition_group(cell)
            if len(group) > 1:
                # 计算每个 Cell 的 FM 并按降序排名
                fms = []
                for c in group:
                    pc = sum(
                        p.numel() for layer in c.pc_layers
                        for p in (layer.W.parameters()
                                  if hasattr(layer.W, 'parameters') else [])
                    )
                    fm_val = compute_fm(c.error_history, pc,
                                       c.genome.inference_steps,
                                       complexity_alpha=c.genome.developmental.complexity_alpha)
                    fms.append((c, fm_val))
                fms.sort(key=lambda x: x[1], reverse=True)
                worst_cell, worst_fm = fms[-1]
                # 排名最末且 FM<0，额外加速累积（仍在 ACTIVE/MARKED 阶段）
                if worst_fm < 0 and worst_cell.state in (CellState.ACTIVE, CellState.MARKED):
                    worst_cell._negative_fm_steps += 1
            for c in group:
                processed_groups.add(id(c))

        # ── 容量压力回收：接近 max_cells 时回收最久未唤醒的 FROZEN cell ──
        if len(self.cells) > int(self.config.max_cells * 0.8):
            frozen_dormant = [
                c for c in self.cells
                if c.state == CellState.FROZEN
            ]
            frozen_dormant.sort(key=lambda c: c._last_awake_step)
            n_excess = len(self.cells) - int(self.config.max_cells * 0.8)
            for c in frozen_dormant[:n_excess]:
                c.state = CellState.MARKED
                c._negative_fm_steps = 0

        # 执行删除（始终保留至少 1 个 cell）
        for cell in cells_to_remove:
            if len(self.cells) > 1:
                self._recycle(cell)
        # 清理失去所有 children 的孤儿 parent
        self._cleanup_orphan_parents()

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
                    # 记录初始误差基线（分化压力判定用）
                    # 取最早 10 步的误差均值，代表 cell 学习前的原始误差水平
                    earliest = list(cell.error_history)[:min(10, len(cell.error_history))]
                    cell._initial_error_mean = sum(earliest) / len(earliest)
            return False

        # Warmup 完成 — 检查阈值
        if cell._baseline_mean is None or cell._baseline_std is None:
            return False
        threshold = (cell._baseline_mean +
                     self.config.expand_z_threshold * cell._baseline_std)
        return variance > threshold

    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6

        升级版：过度生产（多子代）+ 定向生长（按误差分布分配感受野）+
        结构变异激活（按 struct_mutation_rate 概率触发）。
        母体 rebuild 后尽可能恢复旧权重，子代继承母体权重并加小扰动。
        详见 spec §3.4 权重继承机制、spec §5.6 定向生长。
        """
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        if cell.receptor.length < 2 * self.min_receptor_length:
            return None  # 分裂后子代 receptor 太小

        # === 计算子代数量（过度生产）— spec §5.6 ===
        # expand_aggression 越高，产生的子代越多（最多 3 个）
        n_children = max(1, round(cell.genome.developmental.expand_aggression * 3))
        # 不超过剩余容量
        n_children = min(n_children, self.config.max_cells - len(self.cells))
        if n_children <= 0:
            return None

        # === 收集误差分布（定向生长）— spec §5.6 ===
        # 使用最近误差作为整体权重，近似按感受野均匀分布
        # 更精确的实现需要按位置记录误差（此处为简化代理）
        if len(cell.error_history) > 0:
            recent_error = (
                sum(list(cell.error_history)[-10:])
                / min(10, len(cell.error_history))
            )
        else:
            recent_error = 1.0
        error_profile = [recent_error] * cell.receptor.length

        # === 按误差分布分配感受野 ===
        new_mother_receptor, child_receptors = allocate_receptors(
            cell.receptor, error_profile, n_children
        )

        # 1. 保存母体旧权重（rebuild 之前）
        # 注意：非 Linear 算子（如 Conv1dWrapper）无 .weight 属性，跳过复制
        old_weights = []
        old_biases = []
        for layer in cell.pc_layers:
            if hasattr(layer.W, 'weight') and layer.W.weight is not None:
                old_weights.append(layer.W.weight.data.clone())
            else:
                old_weights.append(None)
            if hasattr(layer.W, 'bias') and layer.W.bias is not None:
                old_biases.append(layer.W.bias.data.clone())
            else:
                old_biases.append(None)

        # 2. 更新母体 receptor 并 rebuild
        cell.receptor = new_mother_receptor
        cell.pc_layers = cell._rebuild_pc_layers()

        # 3. 恢复母体权重：按重叠区域复制（仅 Linear 层有 .weight）
        for i, layer in enumerate(cell.pc_layers):
            old_w = old_weights[i]
            # 非 Linear 算子（无 .weight）跳过权重恢复
            if old_w is None or not (hasattr(layer.W, 'weight') and layer.W.weight is not None):
                continue
            new_w = layer.W.weight.data
            out_overlap = min(new_w.shape[0], old_w.shape[0])
            in_overlap = min(new_w.shape[1], old_w.shape[1])
            with torch.no_grad():
                new_w[:out_overlap, :in_overlap].copy_(
                    old_w[:out_overlap, :in_overlap]
                )
            old_b = old_biases[i]
            if old_b is not None and hasattr(layer.W, 'bias') and layer.W.bias is not None:
                b_overlap = min(layer.W.bias.data.shape[0], old_b.shape[0])
                with torch.no_grad():
                    layer.W.bias.data[:b_overlap].copy_(old_b[:b_overlap])

        # 4. 为每个子代创建 Cell（过度生产 + 结构变异激活）
        first_child = None
        for i in range(n_children):
            # 数值变异（必发生）
            child_genome = mutate_numeric(cell.genome)

            # 结构变异（按概率触发）— spec §3.4
            structure_changed = False
            if random.random() < cell.genome.developmental.struct_mutation_rate:
                child_genome = mutate_structure(child_genome, force=True)
                structure_changed = True

            child = Cell(
                genome=child_genome,
                receptor=child_receptors[i],
                device=self.device,
            )

            # 5. 子代继承母体权重 + 小扰动（仅数值变异时；结构变异时网络层数/尺寸可能不同）
            # 非 Linear 算子（如 Conv1dWrapper）无 .weight 属性，跳过权重继承
            if not structure_changed:
                for m_layer, c_layer in zip(cell.pc_layers, child.pc_layers):
                    # 检查双方都有可复制的 weight
                    if not (hasattr(m_layer.W, 'weight') and m_layer.W.weight is not None
                            and hasattr(c_layer.W, 'weight') and c_layer.W.weight is not None):
                        continue
                    m_w = m_layer.W.weight.data
                    c_w = c_layer.W.weight.data
                    out_overlap = min(c_w.shape[0], m_w.shape[0])
                    in_overlap = min(c_w.shape[1], m_w.shape[1])
                    with torch.no_grad():
                        overlap_region = m_w[:out_overlap, :in_overlap]
                        c_w[:out_overlap, :in_overlap].copy_(overlap_region)
                        # 叠加小扰动：幅度 = mutation_rate × |权重|（至少 1e-6）
                        noise = torch.randn_like(overlap_region)
                        c_w[:out_overlap, :in_overlap].add_(
                            noise * cell.genome.mutation_rate
                            * overlap_region.abs().clamp(min=1e-6)
                        )
                    # 继承 bias（若有）
                    if (hasattr(m_layer.W, 'bias') and m_layer.W.bias is not None
                            and hasattr(c_layer.W, 'bias') and c_layer.W.bias is not None):
                        m_b = m_layer.W.bias.data
                        c_b = c_layer.W.bias.data
                        b_overlap = min(c_b.shape[0], m_b.shape[0])
                        with torch.no_grad():
                            c_b[:b_overlap].copy_(m_b[:b_overlap])
                            noise_b = torch.randn_like(m_b[:b_overlap])
                            c_b[:b_overlap].add_(
                                noise_b * cell.genome.mutation_rate
                                * m_b[:b_overlap].abs().clamp(min=1e-6)
                            )

            # 6. 建立 peer Link（bandwidth ≤ 双方 width，避免维度溢出）
            bw = min(cell.genome.pi_bandwidth, child.genome.pi_bandwidth,
                     cell.genome.width, child.genome.width)
            link = Link(LinkGenome(bandwidth=bw), device=self.device)
            cell.peers.append(link)
            child.peers.append(link)
            self.link_endpoints.append((link, cell, child))

            self.cells.append(child)

            # 记录第一个子代（保持 API 兼容，返回第一个子代）
            if first_child is None:
                first_child = child

        return first_child

    def _cleanup_orphan_parents(self):
        """清理失去所有 children 的 parent cell，并修剪已移除的 children 引用"""
        cell_set = {id(c) for c in self.cells}
        # 先修剪所有 parent 的 children 列表（移除不再存在的引用）
        for cell in self.cells:
            if cell.children:
                cell.children = [c for c in cell.children if id(c) in cell_set]
        # 再清理没有 children 的 parent
        to_remove = []
        for cell in self.cells:
            if cell.receptor is None and not cell.children:
                to_remove.append(cell)
        for cell in to_remove:
            for child in cell.children:
                if child.parent is cell:
                    child.parent = None
            cell.children.clear()
            self.link_endpoints = [
                (link, a, b) for link, a, b in self.link_endpoints
                if a is not cell and b is not cell
            ]
            cell.peers.clear()
            self.cells.remove(cell)
            print(f"  [step={self.step_count}] RECYCLE-ORPHAN-PARENT (cells={len(self.cells)})")

    def _deepen(self, cell: Cell) -> Cell | None:
        """DEEPEN 纵向加深 — spec §5.7

        创建 parent cell 观察 cell 的 μ[:pi_bandwidth]，
        形成 PC 层级（parent 预测 child 的公开表征）。

        注意：代码中 parent 是"由 cell 分裂产出的"，
        但在 PC 层级中 parent 是 cell 的上层（更抽象）。
        """
        if self._get_depth(cell) >= self.config.max_depth:
            return None
        if len(self.cells) >= self.config.max_cells:
            return None

        from src.genome import build_generative_model

        # parent 基因组从 child 变异
        parent_genome = mutate_numeric(cell.genome)
        # parent 观察 child 的公开 μ
        parent_obs_dim = cell.genome.pi_bandwidth

        parent = Cell(
            genome=parent_genome,
            receptor=None,
            device=self.device,
        )
        # 重建 pc_layers 使 obs_dim 匹配 child.pi_bandwidth
        parent.pc_layers = build_generative_model(
            parent_genome, parent_obs_dim, device=self.device
        )

        # 建立 PC 层级关系
        parent.children = [cell]
        cell.parent = parent

        # 重置 child 的停滞计数
        cell._plateau_steps = 0

        self.cells.append(parent)
        print(f"  [step={self.step_count}] DEEPEN "
              f"(child→parent, depth={self._get_depth(cell)}, "
              f"cells={len(self.cells)})")
        return parent

    def _get_depth(self, cell: Cell) -> int:
        """计算 cell 的祖先深度 — DEEPEN 深度限制用"""
        depth = 0
        current = cell
        while current.parent is not None:
            depth += 1
            current = current.parent
        return depth

    def predict(self) -> torch.Tensor:
        """获取 root Cell 的当前预测重建"""
        root = self.cells[0]
        return root.predict()

    # ── 侧向抑制 + 竞争区 ─────────────────────────────────────────────────────

    def _find_competition_group(self, cell: Cell) -> list[Cell]:
        """找到与 cell 感受野重叠的 Cell 集合 — spec §6.3

        重叠度阈值 0.3：仅感受野交叉超过 30% 时才构成竞争关系。
        """
        group = [cell]
        if cell.receptor is None:
            return group
        for other in self.cells:
            if other is cell or other.receptor is None:
                continue
            overlap = self._receptor_overlap(cell.receptor, other.receptor)
            if overlap > 0.3:
                group.append(other)
        return group

    def _get_awake_frozen(self, frozen_cells: list[Cell]) -> list[Cell]:
        """返回当前步应唤醒的 FROZEN cell 列表 — spec §4.4"""
        awake = []
        for cell in frozen_cells:
            if cell.frozen_error_baseline is None or cell.frozen_error_baseline < 1e-8:
                continue
            current_err = cell.epsilon.norm().item()
            wake_ratio = (self.config.wake_ratio_override
                          if self.config.wake_ratio_override is not None
                          else cell.genome.developmental.wake_ratio)
            if current_err < cell.frozen_error_baseline * wake_ratio:
                cell._last_awake_step = self.step_count
                awake.append(cell)
        return awake

    def _find_competition_group_among(self, cell: Cell,
                                       participants: list[Cell]) -> list[Cell]:
        """在指定参与者范围内找竞争组 — spec §6.3"""
        group = [cell]
        if cell.receptor is None:
            return group
        for other in participants:
            if other is cell or other.receptor is None:
                continue
            overlap = self._receptor_overlap(cell.receptor, other.receptor)
            if overlap > 0.3:
                group.append(other)
        return group

    @staticmethod
    def _receptor_overlap(r1: "Receptor", r2: "Receptor") -> float:
        """计算两个 Receptor 的重叠度（0–1）

        以较短感受野的覆盖长度为分母，确保小感受野落在大感受野内时返回 1.0。
        """
        # 各自的实际覆盖范围（闭区间端点）
        r1_start = r1.offset
        r1_end = r1.offset + r1.length * r1.stride
        r2_start = r2.offset
        r2_end = r2.offset + r2.length * r2.stride

        overlap_start = max(r1_start, r2_start)
        overlap_end = min(r1_end, r2_end)
        overlap_length = max(0, overlap_end - overlap_start)

        # 以较短感受野为基准归一化
        min_length = min(r1_end - r1_start, r2_end - r2_start)
        if min_length <= 0:
            return 0.0
        return overlap_length / min_length

    def _apply_lateral_inhibition(self, group: list[Cell]):
        """侧向抑制（除法归一化）— spec §10.1.2

        在推理完成后执行，不干扰 PC 收敛。
        活跃度高的 Cell 保留更多 mu，活跃度低的被抑制。
        单 Cell 竞争区时直接返回（无抑制对象）。
        """
        if len(group) <= 1:
            return

        # 以各 Cell 最高层 mu 的 L2 范数作为活跃度指标
        activities = [cell.mu.norm().item() for cell in group]
        total = sum(activities) + 1e-8

        for cell, act in zip(group, activities):
            suppression = act / total  # 自身活跃度占比（越高越被保留）
            s = cell.genome.developmental.lateral_inhibition_strength
            # scale ∈ [0.3, 1.0]：s=0 时无影响（scale=1.0），s>0 时弱者被压缩
            scale = max(0.3, (1 - s) + s * suppression)
            cell.pc_layers[0].mu = cell.pc_layers[0].mu * scale
