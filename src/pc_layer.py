# src/pc_layer.py
"""分层预测编码单元 — spec §4.3"""
from __future__ import annotations
import torch
import torch.nn as nn
from src.operators import OPERATOR_REGISTRY


class PCLayer:
    """单层预测编码单元 — spec §4.3

    持有: W (权重), μ (激活), ε (局部误差)
    生成方向: 高层→低层, W 从 μ 预测 mu_below

    索引约定: Cell.pc_layers[0] = 最高层 (mu = Cell.mu)，
    pc_layers[-1] = 最底层 (epsilon = 观测级误差)。
    注意这与 spec 编号相反（spec layer 1 = 最靠近观测）。
    """

    def __init__(self, W: nn.Module, activation_fn: nn.Module | None,
                 in_features: int, out_features: int, operator_name: str,
                 device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.W = W.to(self.device) if device is not None else W
        self.activation_fn = activation_fn
        self.in_features = in_features
        self.out_features = out_features
        self.operator_name = operator_name
        self.mu = torch.zeros(in_features, device=self.device)
        self.epsilon = torch.zeros(out_features, device=self.device)
        self._mu_below: torch.Tensor | None = None
        # 稳态可塑性缩放因子 — spec §4.5
        self.gain: float = 1.0

    def predict(self) -> torch.Tensor:
        """生成预测: activation(gain * W(μ)) — gain 在激活函数前应用，避免 tanh 饱和"""
        out = self.W(self.mu)
        # 应用 gain 缩放（在激活函数之前，缩小输入范围避免 tanh 饱和）
        if self.gain != 1.0:
            out = out * self.gain
        if self.activation_fn is not None:
            out = self.activation_fn(out)
        return out

    def update_gain(self, tau: float, target: float):
        """稳态可塑性 — spec §4.5
        慢时间尺度调节 gain，使预测输出活动水平趋向 target。
        监控 predict() 输出（而非 mu），确保反馈环闭合：
        输出饱和 → activity↑ → gain↓ → 输出缩小 → activity↓
        """
        with torch.no_grad():
            activity = self.predict().abs().mean().item()
        factor = 1 + (target - activity) / tau
        # 单步变化限制在 ±10% 以内，保证稳定性
        factor = max(0.9, min(1.1, factor))
        self.gain = max(0.01, min(10.0, self.gain * factor))

    def compute_epsilon(self, mu_below: torch.Tensor):
        """计算局部误差 ε = mu_below - predict()"""
        self._mu_below = mu_below
        self.epsilon = mu_below - self.predict()

    def inference_grad(self, epsilon_above: torch.Tensor | None = None) -> torch.Tensor:
        """推理梯度: Wᵀε - ε_above — spec §4.3

        前置条件: 必须先调用 compute_epsilon()
        无激活 + gain=1 + 非对抗 + 已注册算子 → 解析梯度（spec §4.2a）
        其他 → autograd fallback（spec §4.2b，含 gain 缩放）
        """
        # gain != 1.0 时不走解析路径，统一用 autograd 保证梯度与 predict() 一致
        use_analytic = (self.activation_fn is None
                        and self.gain == 1.0
                        and not getattr(self.W, 'is_adversarial', False)
                        and self.operator_name in OPERATOR_REGISTRY)
        if use_analytic:
            entry = OPERATOR_REGISTRY[self.operator_name]
            bottom_up = entry.inference_grad(self.W, self.mu, self.epsilon)
        else:
            mu_req = self.mu.detach().requires_grad_(True)
            pred = self.W(mu_req)
            # 应用 gain（与 predict() 保持一致，在激活函数之前缩放）
            if self.gain != 1.0:
                pred = pred * self.gain
            if self.activation_fn is not None:
                pred = self.activation_fn(pred)
            L = 0.5 * ((self._mu_below - pred) ** 2).sum()
            grad = torch.autograd.grad(L, mu_req)[0]
            bottom_up = -grad

        if epsilon_above is None:
            return bottom_up
        return bottom_up - epsilon_above

    def learn(self, lr: float):
        """Hebbian 权重更新: ΔW = lr · ε · μᵀ — spec §4.3"""
        if getattr(self.W, 'is_adversarial', False):
            self.W.learn(self.epsilon, self.mu, lr)
        elif isinstance(self.W, nn.Linear):
            with torch.no_grad():
                self.W.weight.data += lr * torch.outer(self.epsilon, self.mu)
        # 非 Linear 算子后续通过 OPERATOR_REGISTRY 扩展学习方法
