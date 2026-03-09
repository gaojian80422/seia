"""
预测误差路由器。

基于 spec §10.1：预测误差 = 路由信号。
每个节点对输入做 forward，感知区域预测误差最低的节点 = "最理解该输入的专家"。
独立模块，不修改任何核心代码。

路由策略：
- PredictionErrorRouter：预测误差路由（spec §10.1 核心机制）
- ConfidenceRouter：语义置信度投票（Step 7 方法，对照组）
- RandomRouter：随机选择（基线）
"""
from dataclasses import dataclass, field

import torch

from src.node import SEIANode


@dataclass
class RoutingResult:
    """路由结果（spec §10.1）。"""

    selected_index: int                        # 选中的节点索引
    selected_error: float                      # 选中节点的感知区域预测误差
    all_errors: list[float]                    # 所有节点的误差
    route_cost: float                          # 能量代理成本（spec §10.3）
    semantic_prediction: torch.Tensor | None   # 选中节点的语义区域预测


class PredictionErrorRouter:
    """预测误差路由器（spec §10.1）。

    核心思路：每个冻结专家对输入图像做 forward，计算感知区域预测误差（像素自重建 MSE）。
    误差最低的节点 = "最理解这个输入的专家"，使用其语义预测作为分类结果。

    详见 spec §10.1："路由信号天然由预测误差提供"。
    """

    def __init__(
        self,
        nodes: list[SEIANode],
        perception_width: int,
        semantic_width: int = 0,
    ):
        """
        Args:
            nodes: 候选节点列表（通常是冻结专家）
            perception_width: 感知区域宽度（如 784）
            semantic_width: 语义区域宽度（如 10），0 = 无语义区域
        """
        if not nodes:
            raise ValueError("节点列表不能为空")
        self.nodes = nodes
        self.perception_width = perception_width
        self.semantic_width = semantic_width
        self._query_count = 0
        self._correct_count = 0

    def route(self, observation_frame: torch.Tensor) -> RoutingResult:
        """对单个观察帧路由，选择感知误差最低的节点。

        全程 torch.no_grad()，路由不产生梯度。

        Args:
            observation_frame: 输入帧，推理模式（语义区域=0 或随机噪声）

        Returns:
            RoutingResult：选中节点索引、误差、语义预测等
        """
        all_errors: list[float] = []
        all_preds: list[torch.Tensor] = []

        with torch.no_grad():
            for node in self.nodes:
                pred = node.forward(observation_frame)
                # 感知区域预测误差（像素自重建 MSE）
                perception_error = (
                    (pred[:self.perception_width] - observation_frame[:self.perception_width]) ** 2
                ).mean().item()
                all_errors.append(perception_error)
                all_preds.append(pred)

        # 选择误差最低的节点
        selected_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
        selected_pred = all_preds[selected_idx]

        # 语义预测
        semantic_pred = None
        if self.semantic_width > 0:
            semantic_pred = selected_pred[self.perception_width:].clone()

        # 能量代理成本：所有节点各做一次 forward（spec §10.3）
        route_cost = sum(
            n.param_count * n.activation_count for n in self.nodes
        )

        self._query_count += 1

        return RoutingResult(
            selected_index=selected_idx,
            selected_error=all_errors[selected_idx],
            all_errors=all_errors,
            route_cost=float(route_cost),
            semantic_prediction=semantic_pred,
        )

    def route_batch(self, frames: list[torch.Tensor]) -> list[RoutingResult]:
        """批量路由。

        Args:
            frames: 输入帧列表

        Returns:
            RoutingResult 列表
        """
        return [self.route(f) for f in frames]

    @property
    def route_cost_per_query(self) -> float:
        """单次路由的能量代理成本。"""
        return sum(n.param_count * n.activation_count for n in self.nodes)

    def get_routing_stats(self) -> dict:
        """返回路由统计信息。"""
        return {
            "n_nodes": len(self.nodes),
            "query_count": self._query_count,
            "route_cost_per_query": self.route_cost_per_query,
        }


class ConfidenceRouter:
    """置信度投票路由器（Step 7 方法，对照组）。

    每个节点预测自己对应类的置信度（语义输出值），取最高者。
    Step 7 中此方法仅 22% 准确率，因为不同节点输出值域不同。
    """

    def __init__(
        self,
        nodes: list[SEIANode],
        perception_width: int,
        semantic_width: int = 10,
    ):
        if not nodes:
            raise ValueError("节点列表不能为空")
        self.nodes = nodes
        self.perception_width = perception_width
        self.semantic_width = semantic_width

    def route(self, observation_frame: torch.Tensor) -> RoutingResult:
        """对单个观察帧路由，选择语义置信度最高的节点。"""
        best_idx = -1
        best_conf = float("-inf")
        all_errors: list[float] = []

        with torch.no_grad():
            for i, node in enumerate(self.nodes):
                pred = node.forward(observation_frame)
                # 每个节点取其对应类索引的语义输出作为置信度
                conf = pred[self.perception_width + i].item()
                if conf > best_conf:
                    best_conf = conf
                    best_idx = i

                # 同时计算感知误差用于记录
                perception_error = (
                    (pred[:self.perception_width] - observation_frame[:self.perception_width]) ** 2
                ).mean().item()
                all_errors.append(perception_error)

        # 语义预测
        with torch.no_grad():
            selected_pred = self.nodes[best_idx].forward(observation_frame)
        semantic_pred = selected_pred[self.perception_width:].clone()

        route_cost = sum(
            n.param_count * n.activation_count for n in self.nodes
        )

        return RoutingResult(
            selected_index=best_idx,
            selected_error=all_errors[best_idx],
            all_errors=all_errors,
            route_cost=float(route_cost),
            semantic_prediction=semantic_pred,
        )


class RandomRouter:
    """随机路由器（基线）。"""

    def __init__(
        self,
        nodes: list[SEIANode],
        perception_width: int,
        semantic_width: int = 10,
    ):
        if not nodes:
            raise ValueError("节点列表不能为空")
        self.nodes = nodes
        self.perception_width = perception_width
        self.semantic_width = semantic_width

    def route(self, observation_frame: torch.Tensor) -> RoutingResult:
        """随机选择一个节点。"""
        idx = torch.randint(0, len(self.nodes), (1,)).item()
        with torch.no_grad():
            pred = self.nodes[idx].forward(observation_frame)
            perception_error = (
                (pred[:self.perception_width] - observation_frame[:self.perception_width]) ** 2
            ).mean().item()

        semantic_pred = None
        if self.semantic_width > 0:
            semantic_pred = pred[self.perception_width:].clone()

        # 随机路由只需 1 次 forward
        route_cost = float(
            self.nodes[idx].param_count * self.nodes[idx].activation_count
        )

        return RoutingResult(
            selected_index=idx,
            selected_error=perception_error,
            all_errors=[perception_error],
            route_cost=route_cost,
            semantic_prediction=semantic_pred,
        )
